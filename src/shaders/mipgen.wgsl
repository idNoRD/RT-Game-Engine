const PI: f32 = 3.1415926535;

struct Meta {
    src: u32,
    roughness: f32,
    _pad1: f32,
    _pad2: f32,
}

@group(0) @binding(0) var src: texture_cube<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var dst: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(3) var<uniform> meta_data: Meta;

struct Face {
    f: vec3<f32>,
    u: vec3<f32>,
    r: vec3<f32>,
};

fn get_face(face_index: u32) -> Face {
    if (face_index == 0u) {
        return Face(vec3(1.0, 0.0, 0.0),  vec3(0.0, 1.0, 0.0),  vec3(0.0, 0.0, -1.0));
    } else if (face_index == 1u) {
        return Face(vec3(-1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0),  vec3(0.0, 0.0,  1.0));
    } else if (face_index == 2u) {
        return Face(vec3(0.0, 1.0, 0.0),  vec3(0.0, 0.0, -1.0), vec3(1.0, 0.0,  0.0));
    } else if (face_index == 3u) {
        return Face(vec3(0.0, -1.0, 0.0), vec3(0.0, 0.0, 1.0),  vec3(1.0, 0.0,  0.0));
    } else if (face_index == 4u) {
        return Face(vec3(0.0, 0.0, 1.0),  vec3(0.0, 1.0, 0.0),  vec3(1.0, 0.0,  0.0));
    } else {
        return Face(vec3(0.0, 0.0, -1.0), vec3(0.0, 1.0, 0.0),  vec3(-1.0, 0.0, 0.0));
    }
}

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

fn inportance_sample(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness*roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a*a - 1.0) * xi.y));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));

    let h_tangent = vec3<f32>(
        cos(phi) * sin_theta,
        sin(phi) * sin_theta,
        cos_theta
    );

    var up = select(
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(1.0, 0.0, 0.0),
        abs(n.y) > 0.999
    );
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);

    let out = normalize(
        (tangent * h_tangent.x) +
        (bitangent * h_tangent.y) +
        (n * h_tangent.z)
    );

    return out;
}

@compute @workgroup_size(16, 16, 1)
fn create_mipmap(@builtin(global_invocation_id) grid: vec3<u32>) {
    let dst_size = textureDimensions(dst);
    if (grid.x >= dst_size.x || grid.y >= dst_size.y || grid.z >= 6u) {
        return;
    }

    let uv = vec2<f32>(
        f32(grid.x) / f32(dst_size.x) * 2.0 - 1.0,
        (1.0 - f32(grid.y) / f32(dst_size.y)) * 2.0 - 1.0
    );

    let face = get_face(grid.z);
    let n = normalize(face.f + (uv.x * face.r) + (uv.y * face.u));

    let roughness = meta_data.roughness;
    let n_samples: u32 = 1024u;
    var prefilt = vec3<f32>(0.0);
    var total_w = 0.0;
    for (var i: u32 = 0u; i < n_samples; i += 1u) {
        let xi = hammersley(i,n_samples);
        let h = inportance_sample(xi, n, roughness);
        let l = normalize(2.0 * dot(n, h) * h - n);

        let n_dot_l = max(dot(n, l), 0.0);
        if (n_dot_l > 0.0) {
            let sample_colour = textureSampleLevel(src, src_sampler, l, 0.0).rgb;
            prefilt += sample_colour * n_dot_l;
            total_w += n_dot_l;
        }
    }

    prefilt = prefilt / max(total_w, 1e-5);

    textureStore(dst, vec2<i32>(grid.xy), i32(grid.z), vec4<f32>(prefilt, 1.0));
}