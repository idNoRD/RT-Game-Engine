@group(0) @binding(0) var shadow_tex: texture_2d<f32>;
@group(0) @binding(1) var shadow_sampler: sampler;

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VSOut {
    var positions = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(-0.5, -1.0),
        vec2<f32>(-1.0, -0.5),
        vec2<f32>(-1.0, -0.5),
        vec2<f32>(-0.5, -1.0),
        vec2<f32>(-0.5, -0.5),
    );
    var uvs = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    var out: VSOut;
    out.pos = vec4<f32>(positions[idx], 0.0, 1.0);
    out.uv = uvs[idx];
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let color = textureSample(shadow_tex, shadow_sampler, in.uv).rgb;
    return vec4<f32>(color,1.0);
}