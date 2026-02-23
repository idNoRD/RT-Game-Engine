const PI: f32 = 3.1415927;
struct Face {
    f: vec3<f32>,
    u: vec3<f32>,
    r: vec3<f32>,
}
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(16,16,1)
fn compute_equirect_to_cubemap(@builtin(global_invocation_id) gid: vec3<u32>,) {
    let dst_dims = textureDimensions(dst);
    if gid.x >= dst_dims.x || gid.y >= dst_dims.y || gid.z >= 6u {
        return;
    }
    var Faces: array<Face,6> = array(
        //  +X
        Face(
            vec3(1.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, -1.0),
        ),
        // -X
        Face(
            vec3(-1.0, 0.0, 0.0),
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, 1.0),
        ),
        // +Y
        Face(
            vec3(0.0, 1.0, 0.0),
            vec3(0.0, 0.0, -1.0),
            vec3(1.0, 0.0, 0.0),
        ),
        // -Y
        Face(
            vec3(0.0, -1.0, 0.0),
            vec3(0.0, 0.0, 1.0),
            vec3(1.0, 0.0, 0.0),
        ),
        // +Z
        Face(
            vec3(0.0, 0.0, 1.0),
            vec3(0.0, 1.0, 0.0),
            vec3(1.0, 0.0, 0.0),
        ),
        // -Z
        Face(
            vec3(0.0, 0.0, -1.0),
            vec3(0.0, 1.0, 0.0),
            vec3(-1.0, 0.0, 0.0),
        ),
    );
    let dimensions = vec2<f32>(dst_dims.xy);
    let uv = vec2<f32>(
        (f32(gid.x) + 0.5) / dimensions.x * 2.0 - 1.0,
        (1.0 - (f32(gid.y) + 0.5) / dimensions.y) * 2.0 - 1.0
    );

    let face = Faces[gid.z];
    let sphere = normalize(face.f+face.r*uv.x+face.u*uv.y);

    let theta = atan2(sphere.z, sphere.x);
    let phi = acos(sphere.y);
    let src_dims_u = textureDimensions(src);
    let src_dims = vec2<f32>(src_dims_u);
    var eq_uv = vec2<f32>(
        (theta + PI) / (2.0 * PI),
        phi / PI,
    );
    eq_uv.x = fract(eq_uv.x);
    eq_uv.y = clamp(eq_uv.y, 0.0, 1.0);

    var eq_pixel = vec2<i32>(eq_uv * src_dims);
    eq_pixel.x = eq_pixel.x % i32(src_dims_u.x);
    eq_pixel.y = clamp(eq_pixel.y, 0, i32(src_dims_u.y) - 1);
    var sample = textureLoad(src, eq_pixel, 0);

    textureStore(dst, vec2<i32>(gid.xy), i32(gid.z), sample); //vec4(face.f,1.0)
}
