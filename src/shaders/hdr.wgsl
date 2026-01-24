struct ColourGrading {
    contrast: f32,
    exposure: f32,
    saturation: f32,

    tint: f32,
    temp: f32,

    viginette: f32,

    _pad0: f32,
    _pad1: f32,
}

fn access_tone_map(hdr: vec3<f32>, e: f32) -> vec3<f32> {
    let x = hdr * e;
        let m1 = mat3x3(
        0.59719, 0.07600, 0.02840,
        0.35458, 0.90834, 0.13383,
        0.04823, 0.01566, 0.83777,
    );
    let m2 = mat3x3(
        1.60475, -0.10208, -0.00327,
        -0.53108,  1.10813, -0.07276,
        -0.07367, -0.00605,  1.07602,
    );
    let v = m1 * x;
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return clamp(m2 * (a / b), vec3(0.0), vec3(1.0));
}
fn contrast(x: vec3<f32>, c: f32) -> vec3<f32> {
    let p = 0.5;
    return (x - p) * c + p;
}
fn adjust_saturation(c: vec3<f32>, s: f32) -> vec3<f32> {
    let luma = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return mix(vec3(luma), c, s);
}
fn w_balance(c: vec3<f32>, temp: f32, tint: f32) -> vec3<f32> {
    let t = temp * 0.1;
    let g = tint * 0.1;
    return vec3<f32>(
        c.r + t,
        c.g + g,
        c.b - t
    );
}
fn vignette(col: vec3<f32>, uv: vec2<f32>, amount: f32) -> vec3<f32> {
    let d = distance(uv * 2.0 - 1.0, vec2<f32>(0.0));
    let v = smoothstep(0.8, 1.4 - amount, d);
    return col * (1.0 - v * amount);
}


struct VertexPayload {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexPayload {
    var out: VertexPayload;
    out.uv = vec2<f32>(
        f32((vi << 1u) & 2u),
        f32(vi & 2u),
    );
    out.position = vec4<f32>(out.uv * 2.0 - 1.0, 0.0, 1.0);
    out.uv.y = 1.0-out.uv.y;
    return out;
}
@group(0) @binding(0) var hdr_img: texture_2d<f32>;
@group(0) @binding(1) var hdr_sampler: sampler;
@group(0) @binding(2) var<uniform> postFX: ColourGrading;

@fragment
fn fs_main(in: VertexPayload) -> @location(0) vec4<f32> {
    let CONTRAST = postFX.contrast;
    let EXPOSURE = postFX.exposure;
    let SATURATION = postFX.saturation;
    let TINT = postFX.tint;
    let TEMP = postFX.temp;
    let VIGINETTE = postFX.viginette;
    
    let hdr = textureSample(hdr_img,hdr_sampler,in.uv)*EXPOSURE;
    let a = w_balance(hdr.rgb, TEMP, TINT);
    let b = access_tone_map(a, EXPOSURE);
    let c = contrast(b, CONTRAST);
    let d = adjust_saturation(c, SATURATION);
    let e = vignette(d, in.uv, VIGINETTE);

    return vec4(e, hdr.a);
}