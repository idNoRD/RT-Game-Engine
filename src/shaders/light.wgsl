struct Camera {
    view_proj: mat4x4<f32>,
    view_pos: vec3<f32>,
}
@group(0) @binding(0)
var<uniform> camera: Camera;

struct Light {
    @location(5) position: vec3<f32>,
    @location(6) color: vec3<f32>,
    @location(7) transparency: f32,
}

struct VertexInput {
    @location(0) position: vec3<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec3<f32>,
    @location(1) transparency: f32,
};
@vertex
fn vs_main(model: VertexInput, light: Light) -> VertexOutput {
    let scale = 0.1;
    var out: VertexOutput;
    out.clip_position = camera.view_proj*vec4<f32>(model.position*scale+light.position,1.0);
    out.color = light.color;
    out.transparency = light.transparency;
    return out;
}
@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return vec4<f32>(in.color*5.0,in.transparency);
}