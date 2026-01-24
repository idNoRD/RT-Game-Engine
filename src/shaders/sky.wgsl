struct Camera {
    view_pos: vec4<f32>,
    view: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
}
@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var env_map: texture_cube<f32>;
@group(1) @binding(1) var env_sampler: sampler;

struct VertexPayload {
    @builtin(position) frag: vec4<f32>,
    @location(0) position: vec4<f32>,
}
@vertex
fn vs_main(@builtin(vertex_index) id: u32) -> VertexPayload {
    var out: VertexPayload;
    let uv = vec2<f32>(vec2<u32>(
        id & 1u,
        (id >> 1u) & 1u,
    ));
    out.position = vec4(uv * 4.0 - 1.0, 1.0, 1.0);
    out.frag = out.position;
    return out;
}

@fragment
fn fs_main(in: VertexPayload) -> @location(0) vec4<f32> {
    let view_pos_homogeneous = camera.inv_proj * in.position;
    let view_ray_direction = view_pos_homogeneous.xyz / view_pos_homogeneous.w;
    var ray_direction = normalize((camera.inv_view * vec4(view_ray_direction, 0.0)).xyz);

    return textureSampleLevel(env_map, env_sampler, ray_direction, 0.0);
}
