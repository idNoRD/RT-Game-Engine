struct Meta {
    src: u32,
    roughness: f32,
    max_samples: u32,
    min_samples: u32,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var dst_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> meta_data: Meta;

@compute @workgroup_size(8, 8, 1)
fn create_mipmap(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_size = textureDimensions(dst_tex);
    if (gid.x >= dst_size.x || gid.y >= dst_size.y) { return; }

    let src_level = f32(meta_data.src);
    let src_size = vec2<f32>(textureDimensions(src_tex, i32(meta_data.src)));
    let texel = 1.0 / src_size;

    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dst_size);
    let x = texel.x;
    let y = texel.y;

    // Sample 13 points in a "Karis" pattern
    // This takes 5 groups of samples with specific weights
    
    // Center 4 samples
    let a = textureSampleLevel(src_tex, src_sampler, uv + vec2(-2.*x,  2.*y), src_level).rgb;
    let b = textureSampleLevel(src_tex, src_sampler, uv + vec2( 0.,    2.*y), src_level).rgb;
    let c = textureSampleLevel(src_tex, src_sampler, uv + vec2( 2.*x,  2.*y), src_level).rgb;

    let d = textureSampleLevel(src_tex, src_sampler, uv + vec2(-2.*x,  0.),   src_level).rgb;
    let e = textureSampleLevel(src_tex, src_sampler, uv + vec2( 0.,    0.),   src_level).rgb;
    let f = textureSampleLevel(src_tex, src_sampler, uv + vec2( 2.*x,  0.),   src_level).rgb;

    let g = textureSampleLevel(src_tex, src_sampler, uv + vec2(-2.*x, -2.*y), src_level).rgb;
    let h = textureSampleLevel(src_tex, src_sampler, uv + vec2( 0.,   -2.*y), src_level).rgb;
    let i = textureSampleLevel(src_tex, src_sampler, uv + vec2( 2.*x, -2.*y), src_level).rgb;

    let j = textureSampleLevel(src_tex, src_sampler, uv + vec2(-x,  y), src_level).rgb;
    let k = textureSampleLevel(src_tex, src_sampler, uv + vec2( x,  y), src_level).rgb;
    let l = textureSampleLevel(src_tex, src_sampler, uv + vec2(-x, -y), src_level).rgb;
    let m = textureSampleLevel(src_tex, src_sampler, uv + vec2( x, -y), src_level).rgb;

    // Calculate weighted average
    // Weights: Center 4 (0.5), outer 9 (0.125 / 4 each group)
    var color = (a+b+d+e) * 0.03125;
    color += (b+c+e+f) * 0.03125;
    color += (d+e+g+h) * 0.03125;
    color += (e+f+h+i) * 0.03125;
    color += (j+k+l+m) * 0.125;

    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(color, 1.0));
}