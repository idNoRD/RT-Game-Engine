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
    if gid.x >= u32(textureDimensions(dst).x) {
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
    let dimensions = vec2<f32>(textureDimensions(dst));
    let uv = vec2<f32>(
        f32(gid.x) / dimensions.x * 2.0 - 1.0,
        (1.0 - f32(gid.y) / dimensions.y) * 2.0 - 1.0
    );

    let face = Faces[gid.z];
    let sphere = normalize(face.f+face.r*uv.x+face.u*uv.y);

    let theta = atan2(sphere.z, sphere.x);
    let src_dims = vec2<f32>(textureDimensions(src));
    let aspect = src_dims.x / src_dims.y;
    let phi = acos(sphere.y);
    let eq_uv = vec2<f32>(
        (theta + PI) / (2.0 * PI * aspect / 2.0),
        phi / PI
    );
    let eq_pixel = vec2<i32>(eq_uv * vec2<f32>(textureDimensions(src)));
    var sample = textureLoad(src, eq_pixel, 0);

    textureStore(dst, vec2<i32>(gid.xy), i32(gid.z), sample); //vec4(face.f,1.0)
}