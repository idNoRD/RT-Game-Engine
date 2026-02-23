struct Graphics {
    shadows: u32,
    reflections: u32,
    upscale: u32,
    pad0: u32,
}
struct Meta {
    half_res: vec2<u32>,
    full_res: vec2<u32>,
    quality: Graphics,
}
@group(0) @binding(0) var low_res: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> meta_data: Meta;

@group(1) @binding(0) var depth: texture_depth_2d;

@group(2) @binding(0) var high_res: texture_storage_2d<rgba16float, write>;

fn guassian(x: f32, sigma: f32) -> f32 {
    return exp(-0.5 * (x*x)/(sigma));
}

@compute @workgroup_size(8,8)
fn upscale(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= meta_data.full_res.x || id.y >= meta_data.full_res.y) {
        return;
    }

    let int_id = vec2<i32>(i32(id.x), i32(id.y));
    let full_res_f32 = vec2<f32>(
        f32(meta_data.full_res.x),
        f32(meta_data.full_res.y),
    );
    let half_res_f32 = vec2<f32>(
        f32(meta_data.half_res.x),
        f32(meta_data.half_res.y),
    );

    let half_max = vec2<i32>(i32(meta_data.half_res.x) - 1, i32(meta_data.half_res.y) - 1);
    let full_max = vec2<i32>(i32(meta_data.full_res.x) - 1, i32(meta_data.full_res.y) - 1);

    let half_coord = clamp(
        vec2<i32>(
            i32((f32(id.x) + 0.5) * half_res_f32.x / full_res_f32.x),
            i32((f32(id.y) + 0.5) * half_res_f32.y / full_res_f32.y),
        ),
        vec2<i32>(0, 0),
        half_max,
    );

    let pixel = textureLoad(low_res, half_coord, 0);

    let S = pow(3.0, 2.0);
    let R = pow(0.05, 2.0);

    let r: i32 = 2*i32(meta_data.quality.upscale);

    let pixel_depth = textureLoad(depth, int_id, 0);


    var total = 0.0;
    var weight_total = 0.0;
    for (var y = -r; y<=r; y++) {
        for (var x = -r; x<=r; x++) {
            let offset = vec2<i32>(x, y);
            let sample_loc = clamp(half_coord + offset, vec2<i32>(0,0), half_max);

            let half_sample = textureLoad(low_res, sample_loc, 0).a;

            let screen_dist = length(vec2<f32>(f32(x), f32(y)));

            let weight = guassian(screen_dist, S);

            let uv = (vec2<f32>(sample_loc) + vec2<f32>(0.5, 0.5)) / half_res_f32;
            let full  = clamp(vec2<i32>(uv * full_res_f32), vec2<i32>(0,0), full_max);

            let sample_depth = textureLoad(depth, full, 0);
            let diff = abs(sample_depth - pixel_depth);

            let depth_weight = guassian(diff, R);
            let final_weight = weight * depth_weight;

            total += half_sample * final_weight;
            weight_total += final_weight;
        }
    }

    var out = total / max(weight_total, 1e-5);
    out = clamp(out, 0.0, 1.0);

    textureStore(high_res, int_id, vec4<f32>(pixel.rgb, out));
    return;
}
