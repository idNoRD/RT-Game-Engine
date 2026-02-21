@group(0) @binding(0) var src_env: texture_cube<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var dst: texture_storage_2d_array<rgba16float, write>;

const PI: f32 = 3.14159265359;

fn radical_inverse_vdc(bits: u32) -> f32 {
    var b = bits;
    b = (b << 16u) | (b >> 16u);
    b = ((b & 0x55555555u) << 1u) | ((b & 0xaaaaaaaau) >> 1u);
    b = ((b & 0x33333333u) << 2u) | ((b & 0xccccccccu) >> 2u);
    b = ((b & 0x0f0f0f0fu) << 4u) | ((b & 0xf0f0f0f0u) >> 4u);
    b = ((b & 0x00ff00ffu) << 8u) | ((b & 0xff00ff00u) >> 8u);
    return f32(b) * 2.3283064365386963e-10;
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

fn cosine_sample_hemisphere(xi: vec2<f32>) -> vec3<f32> {
    let r = sqrt(xi.x);
    let theta = 2.0 * PI * xi.y;
    let x = r * cos(theta);
    let y = r * sin(theta);
    let z = sqrt(1.0 - xi.x);
    return vec3<f32>(x, y, z);
}

struct Face {
    f: vec3<f32>,
    u: vec3<f32>,
    r: vec3<f32>,
};

fn get_face(face_index: u32) -> Face {
    if (face_index == 0u) {
        return Face(
            vec3(1.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, -1.0)
            );
    } else if (face_index == 1u) {
        return Face(
            vec3(-1.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0), 
            vec3(0.0, 0.0,  1.0)
            );
    } else if (face_index == 2u) {
        return Face(
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, -1.0),
            vec3(1.0, 0.0,  0.0)
            );
    } else if (face_index == 3u) {
        return Face(
            vec3(0.0, -1.0, 0.0),
            vec3(0.0, 0.0, 1.0), 
            vec3(1.0, 0.0,  0.0)
            );
    } else if (face_index == 4u) {
        return Face(
            vec3(0.0, 0.0, 1.0),
            vec3(0.0, 1.0, 0.0),
            vec3(1.0, 0.0,  0.0)
            );
    } else {
        return Face(
            vec3(0.0, 0.0, -1.0),
            vec3(0.0, 1.0, 0.0), 
            vec3(-1.0, 0.0, 0.0)
            );
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y || gid.z >= 6u) {
        return;
    }

    let uv = vec2<f32>(
        ((f32(gid.x)+0.5) / f32(dst_size.x)) * 2.0 - 1.0,
        (1.0 - (f32(gid.y)+0.5) / f32(dst_size.y)) * 2.0 - 1.0
    );

    let face = get_face(gid.z);
    let n = normalize(face.f + face.r * uv.x + face.u * uv.y);

    var up = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(n.y) > 0.999
    );
    let tangent   = normalize(cross(up, n));
    let bitangent = cross(n, tangent);

    var acc = vec3<f32>(0.0);

    let SAMPLE_COUNT: u32 = 256u;

    for (var i: u32 = 0u; i < SAMPLE_COUNT; i = i + 1u) {
        let xi = hammersley(i, SAMPLE_COUNT);
        let h  = cosine_sample_hemisphere(xi);

        let l = normalize(
            tangent   * h.x +
            bitangent * h.y +
            n         * h.z
        );

        let c = textureSampleLevel(src_env, src_sampler, l, 0.0).rgb;
        acc += c;
    }

    let irradiance = PI * acc / f32(SAMPLE_COUNT);

    textureStore(dst, vec2<i32>(gid.xy), i32(gid.z), vec4<f32>(irradiance, 1.0));
}
