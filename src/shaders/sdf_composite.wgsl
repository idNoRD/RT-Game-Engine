struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos:  vec4<f32>,
    view:      mat4x4<f32>,
    inv_proj:  mat4x4<f32>,
    inv_view:  mat4x4<f32>,
}

struct SdfPrimitive {
    center:   vec3<f32>,
    kind:     u32,
    half_ext: vec3<f32>,
    roughness: f32,
    color:    vec3<f32>,
    metallic: f32,
}

struct Light {
    position:     vec3<f32>,
    strength:     f32,
    colour:       vec3<f32>,
    transparency: f32,
}

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<storage, read> sdf_primitives: array<SdfPrimitive>;
@group(0) @binding(2) var<storage, read> lights: array<Light>;
struct TimeMeta {
    time:      f32,
    max_steps: u32,
}
@group(0) @binding(3) var<uniform> u_time: TimeMeta;
// 5 snakes × 12 segments: (cx, cy, 0, 0) in primitive-local space, computed each frame on CPU
@group(0) @binding(4) var<storage, read> snake_segs: array<vec4<f32>>;
@group(1) @binding(0) var depth_texture: texture_depth_2d;
@group(2) @binding(0) var hdr_out: texture_storage_2d<rgba16float, write>;
@group(3) @binding(0) var sky: texture_cube<f32>;
@group(3) @binding(1) var sky_sampler: sampler;

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    if len2 > 1e-10 { return v * inverseSqrt(len2); }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn sdf_sphere(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    return length(p - prim.center) - prim.half_ext.x;
}

fn sdf_box(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    let q = abs(p - prim.center) - prim.half_ext;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// kind 2: center = plane normal, half_ext.x = offset d (plane eqn: dot(p,n) = d)
fn sdf_plane(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    return dot(p, safe_normalize(prim.center)) - prim.half_ext.x;
}

fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn sdf_capsule_pts(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, r: f32) -> f32 {
    let ab = b - a;
    let ap = p - a;
    let t = clamp(dot(ap, ab) / dot(ab, ab), 0.0, 1.0);
    return length(ap - ab * t) - r;
}

// Bounding sphere for a 12-segment snake: spans ±8.25r in X, ±1.5r in Y → radius ≈ 10r.
// Only return the bound when b > r so the value is always >> the 0.001 hit threshold.
// When b ≤ r we run the full loop: the snake is guaranteed ≥ 0.75r from the sphere
// surface, so it can never cause a false hit near b = 0.
fn snake_bound(lp: vec3<f32>, r: f32) -> f32 {
    return length(lp) - r * 10.0;
}

fn snake_bound_early(b: f32, r: f32) -> bool {
    return b > r;
}

// base index in snake_segs for a given kind: kind 10→0, 11→12, 12→24, 13→36, 14→48
fn snake_base(kind: u32) -> u32 { return (kind - 10u) * 12u; }

// kind 10 — Step 1: 12 spheres at fixed positions, smin between them
fn sdf_snake_s1(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    let lp = p - prim.center;
    let r = prim.half_ext.x;
    let b = snake_bound(lp, r);
    if snake_bound_early(b, r) { return b; }
    let k = r * 0.6;
    let base = snake_base(prim.kind);
    var d = 1e9;
    for (var i = 0u; i < 12u; i++) {
        let c = snake_segs[base + i].xy;
        d = smin(d, length(lp - vec3<f32>(c.x, c.y, 0.0)) - r, k);
    }
    return d;
}

// kind 11 — Step 2: wiggle
fn sdf_snake_s2(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    let lp = p - prim.center;
    let r = prim.half_ext.x;
    let b = snake_bound(lp, r);
    if snake_bound_early(b, r) { return b; }
    let k = r * 0.6;
    let base = snake_base(prim.kind);
    var d = 1e9;
    for (var i = 0u; i < 12u; i++) {
        let c = snake_segs[base + i].xy;
        d = smin(d, length(lp - vec3<f32>(c.x, c.y, 0.0)) - r, k);
    }
    return d;
}

// kind 12 — Step 3: head capsule oriented toward velocity (derivative of position)
fn sdf_snake_s3(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    let lp = p - prim.center;
    let r = prim.half_ext.x;
    let b = snake_bound(lp, r);
    if snake_bound_early(b, r) { return b; }
    let k = r * 0.6;
    let base = snake_base(prim.kind);
    var d = 1e9;
    for (var i = 0u; i < 11u; i++) {
        let c = snake_segs[base + i].xy;
        d = smin(d, length(lp - vec3<f32>(c.x, c.y, 0.0)) - r, k);
    }
    let c10 = snake_segs[base + 10u].xy;
    let c11 = snake_segs[base + 11u].xy;
    let p10 = vec3<f32>(c10.x, c10.y, 0.0);
    let p11 = vec3<f32>(c11.x, c11.y, 0.0);
    let vel = safe_normalize(p11 - p10);
    d = smin(d, sdf_capsule_pts(lp, p11, p11 + vel * r * 1.4, r * 0.85), k);
    return d;
}

// kind 13 — Step 4: capsule SDF between every consecutive pair
fn sdf_snake_s4(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    let lp = p - prim.center;
    let r = prim.half_ext.x;
    let b = snake_bound(lp, r);
    if snake_bound_early(b, r) { return b; }
    let k = r * 0.4;
    let base = snake_base(prim.kind);
    var d = 1e9;
    var ca = snake_segs[base].xy;
    for (var i = 1u; i < 12u; i++) {
        let cb = snake_segs[base + i].xy;
        d = smin(d, sdf_capsule_pts(lp, vec3<f32>(ca.x, ca.y, 0.0), vec3<f32>(cb.x, cb.y, 0.0), r), k);
        ca = cb;
    }
    return d;
}

// Solid sphere with radially-growing hair strands that droop under gravity.
// lp  = point in primitive-local space
// center = head center in lp space
// sphere_r = sphere radius
// Returns: union of solid sphere core and thin hair cylinders clipped to a shell.
// droop_amount: base gravity strength (2.0 at rest); caller scales it with head velocity
// so hair visibly reacts when the snake head accelerates up or down.
fn sdf_hairy_sphere(lp: vec3<f32>, center: vec3<f32>, sphere_r: f32, droop_amount: f32) -> f32 {
    let p = lp - center;
    let dist = length(p);
    let sphere = dist - sphere_r;

    let hair_len = sphere_r * 0.45;
    let shell = abs(dist - sphere_r - hair_len * 0.5) - hair_len * 0.5;

    // Gravity droop: add to p.y so the angular lookup shifts upward,
    // which pulls the physical strand position downward (correct gravity direction).
    let height = max(dist - sphere_r, 0.0);
    let drooped_p = vec3<f32>(p.x, p.y + height * height * droop_amount, p.z);
    let drooped_dist = max(length(drooped_p), 1e-5);

    let theta = atan2(drooped_p.z, drooped_p.x);
    let phi   = acos(clamp(drooped_p.y / drooped_dist, -1.0, 1.0));

    // Wider cells → fewer, more visible strands
    let cell: f32 = 0.20;
    let ct = fract(theta / cell) * cell - cell * 0.5;
    let cp = fract(phi   / cell) * cell - cell * 0.5;

    let strand = (length(vec2<f32>(ct, cp)) - 0.025) * drooped_dist;

    let hair = max(strand, shell);
    let safe_hair = select(hair, min(hair, cell * drooped_dist * 0.4), shell < 0.0);

    return min(sphere, safe_hair);
}

// kind 14 — Step 5: phase-delayed secondary motion + hairy head on last segment
fn sdf_snake_s5(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    let lp = p - prim.center;
    let r = prim.half_ext.x;
    let b = snake_bound(lp, r);
    if snake_bound_early(b, r) { return b; }
    let k = r * 0.4;
    let base = snake_base(prim.kind);
    var d = 1e9;
    var ca = snake_segs[base].xy;
    for (var i = 1u; i < 12u; i++) {
        let cb = snake_segs[base + i].xy;
        d = smin(d, sdf_capsule_pts(lp, vec3<f32>(ca.x, ca.y, 0.0), vec3<f32>(cb.x, cb.y, 0.0), r), k);
        ca = cb;
    }
    // Hairy head: droop reacts to head y-velocity (stored in segs.z by CPU each frame)
    // head moving up (vy > 0) → inertia pulls hair down → more droop
    // head moving down (vy < 0) → inertia partially lifts hair → less droop
    let head_seg = snake_segs[base + 11u];
    let head_vy = head_seg.z;
    let droop = max(0.4, 2.0 + head_vy * 0.25);
    d = smin(d, sdf_hairy_sphere(lp, vec3<f32>(head_seg.x, head_seg.y, 0.0), r * 1.2, droop), k);
    return d;
}

// --- Spherical Harmonics (real, cartesian, L2-normalized over S²) ---
fn Y11 (d: vec3<f32>) -> f32 { return 0.48860 * d.x; }
fn Y1n1(d: vec3<f32>) -> f32 { return 0.48860 * d.y; }
fn Y10 (d: vec3<f32>) -> f32 { return 0.48860 * d.z; }
fn Y22 (d: vec3<f32>) -> f32 { return 0.54627 * (d.x*d.x - d.y*d.y); }
fn Y2n2(d: vec3<f32>) -> f32 { return 1.09255 * d.x * d.y; }
fn Y20 (d: vec3<f32>) -> f32 { return 0.31539 * (2.0*d.z*d.z - d.x*d.x - d.y*d.y); }
fn Y21 (d: vec3<f32>) -> f32 { return 1.09255 * d.x * d.z; }
fn Y2n1(d: vec3<f32>) -> f32 { return 1.09255 * d.y * d.z; }
fn Y33 (d: vec3<f32>) -> f32 { return 0.59004 * d.x * (d.x*d.x - 3.0*d.y*d.y); }
fn Y3n3(d: vec3<f32>) -> f32 { return 0.59004 * d.y * (3.0*d.x*d.x - d.y*d.y); }
fn Y31 (d: vec3<f32>) -> f32 { return 0.45740 * d.x * (4.0*d.z*d.z - d.x*d.x - d.y*d.y); }
fn Y3n1(d: vec3<f32>) -> f32 { return 0.45740 * d.y * (4.0*d.z*d.z - d.x*d.x - d.y*d.y); }
fn Y30 (d: vec3<f32>) -> f32 { return 0.37318 * d.z * (2.0*d.z*d.z - 3.0*(d.x*d.x + d.y*d.y)); }
fn Y32 (d: vec3<f32>) -> f32 { return 1.44530 * d.z * (d.x*d.x - d.y*d.y); }
fn Y3n2(d: vec3<f32>) -> f32 { return 2.89061 * d.x * d.y * d.z; }

// LOD: how many SH orders to evaluate based on camera-to-segment distance in units of r
fn sh_lod_order(cam_dist_over_r: f32) -> u32 {
    if cam_dist_over_r > 40.0 { return 0u; }
    if cam_dist_over_r > 20.0 { return 1u; }
    if cam_dist_over_r > 10.0 { return 2u; }
    return 3u;
}

// Animated SH radial displacement as a fraction of r (sums active orders)
fn sh_deform_frac(dir: vec3<f32>, order: u32, t: f32, ph: f32) -> f32 {
    var v = 0.0;
    if order < 1u { return v; }
    // l=1: dominant orientation + primary wiggle
    v += sin(t * 0.80 + ph)        * Y10 (dir) * 0.50;
    v += sin(t * 1.00 + ph + 1.1)  * Y1n1(dir) * 0.38;
    v += sin(t * 0.70 + ph + 2.3)  * Y11 (dir) * 0.28;
    if order < 2u { return v; }
    // l=2: secondary shape bumps
    v += sin(t * 1.50 + ph)        * Y20 (dir) * 0.24;
    v += sin(t * 1.80 + ph + 0.7)  * Y22 (dir) * 0.20;
    v += sin(t * 1.60 + ph + 1.5)  * Y2n2(dir) * 0.18;
    v += sin(t * 2.00 + ph + 2.2)  * Y21 (dir) * 0.17;
    v += sin(t * 1.70 + ph + 2.9)  * Y2n1(dir) * 0.15;
    if order < 3u { return v; }
    // l=3: fine surface detail
    v += sin(t * 2.40 + ph)        * Y30 (dir) * 0.13;
    v += sin(t * 2.70 + ph + 0.4)  * Y33 (dir) * 0.12;
    v += sin(t * 2.50 + ph + 0.9)  * Y3n3(dir) * 0.12;
    v += sin(t * 2.90 + ph + 1.4)  * Y31 (dir) * 0.11;
    v += sin(t * 2.60 + ph + 1.9)  * Y3n1(dir) * 0.11;
    v += sin(t * 2.80 + ph + 2.5)  * Y32 (dir) * 0.10;
    v += sin(t * 3.00 + ph + 3.1)  * Y3n2(dir) * 0.09;
    return v;
}

// Thin spike capsule rooted at the segment sphere surface, pointing outward
fn sh_spike(lp: vec3<f32>, seg: vec3<f32>, r: f32, axis: vec3<f32>, spike_len: f32) -> f32 {
    return sdf_capsule_pts(lp, seg + axis * r, seg + axis * (r + spike_len), r * 0.06);
}

// SH vector spikes: one per active basis direction, length ∝ |animated coefficient|
// Orders unlock more spike directions as the camera closes in.
fn sdf_sh_vectors(lp: vec3<f32>, seg: vec3<f32>, r: f32, order: u32, t: f32, ph: f32) -> f32 {
    var d = 1e9;
    if order < 1u { return d; }
    let s = r * 0.60;  // max spike length

    // l=1 — 3 cardinal spikes
    d = min(d, sh_spike(lp, seg, r, vec3<f32>(0.0,  0.0,  1.0), abs(sin(t*0.80+ph))       * 0.50 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>(0.0,  1.0,  0.0), abs(sin(t*1.00+ph+1.1))   * 0.38 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>(1.0,  0.0,  0.0), abs(sin(t*0.70+ph+2.3))   * 0.28 * s));
    if order < 2u { return d; }

    // l=2 — 5 diagonal spikes (q = 1/√2)
    let q = 0.70711;
    d = min(d, sh_spike(lp, seg, r, vec3<f32>(0.0,  q,    q  ), abs(sin(t*1.50+ph))       * 0.24 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>( q,   q,    0.0), abs(sin(t*1.80+ph+0.7))   * 0.20 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>( q,  -q,    0.0), abs(sin(t*1.60+ph+1.5))   * 0.18 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>( q,   0.0,  q  ), abs(sin(t*2.00+ph+2.2))   * 0.17 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>(0.0, -q,    q  ), abs(sin(t*1.70+ph+2.9))   * 0.15 * s));
    if order < 3u { return d; }

    // l=3 — 7 cube-corner spikes (c = 1/√3)
    let c = 0.57735;
    d = min(d, sh_spike(lp, seg, r, vec3<f32>( c,   c,   c  ), abs(sin(t*2.40+ph))        * 0.13 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>( c,  -c,   c  ), abs(sin(t*2.70+ph+0.4))    * 0.12 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>(-c,   c,   c  ), abs(sin(t*2.50+ph+0.9))    * 0.12 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>(-c,  -c,   c  ), abs(sin(t*2.90+ph+1.4))    * 0.11 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>( c,   c,  -c  ), abs(sin(t*2.60+ph+1.9))    * 0.11 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>(-c,   c,  -c  ), abs(sin(t*2.80+ph+2.5))    * 0.10 * s));
    d = min(d, sh_spike(lp, seg, r, vec3<f32>( c,  -c,  -c  ), abs(sin(t*3.00+ph+3.1))    * 0.09 * s));

    return d;
}

// kind 15 — SDF path returns ONLY spike capsules (exact SDF, no Lipschitz penalty).
// The smooth SH sphere body is handled by direct 1D ray intersection below; the marcher
// only needs to find the discrete spikes, which are true capsule SDFs.
fn sdf_snake_sh(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    let lp = p - prim.center;
    let r  = prim.half_ext.x;
    let t  = u_time.time;

    let b = snake_bound(lp, r);
    if snake_bound_early(b, r) { return b; }

    let base = snake_base(prim.kind);
    var d    = 1e9;

    for (var i = 0u; i < 12u; i++) {
        let c         = snake_segs[base + i].xy;
        let seg       = vec3<f32>(c.x, c.y, 0.0);
        let ph        = f32(i) * 0.52;
        let seg_world = prim.center + seg;
        let cam_d     = length(camera.view_pos.xyz - seg_world);
        let order     = sh_lod_order(cam_d / max(r, 0.001));
        if order >= 1u {
            d = min(d, sdf_sh_vectors(lp, seg, r, order, t, ph));
        }
    }
    return d;
}

// ---- Direct SH sphere-body intersection (no marching) ----

// Surface equation at point p for one SH segment.
// f < 0: inside, f > 0: outside, f = 0: on surface.
fn sh_f_at(p: vec3<f32>, ctr: vec3<f32>, r: f32, order: u32, t_time: f32, ph: f32) -> f32 {
    let rel  = p - ctr;
    let dist = length(rel);
    if dist < 1e-6 { return -r; }
    let deform = sh_deform_frac(rel / dist, order, t_time, ph);
    return dist - r * max(1.0 + deform, 0.15);
}

// 1D root-finding along the ray for one SH segment.
// Returns t of first surface crossing, or -1.0 if the ray misses.
fn sh_intersect_seg(
    ro: vec3<f32>, rd: vec3<f32>,
    ctr: vec3<f32>, r: f32,
    order: u32, t_time: f32, ph: f32,
    t_max: f32,
) -> f32 {
    // Analytic bounding sphere (radius 2.5r covers max SH extent)
    let oc    = ro - ctr;
    let b_c   = dot(oc, rd);
    let c_c   = dot(oc, oc) - (r * 2.5) * (r * 2.5);
    let disc  = b_c * b_c - c_c;
    if disc < 0.0 { return -1.0; }
    let sq     = sqrt(disc);
    let t_near = max(-b_c - sq, 0.01);
    let t_far  = min(-b_c + sq, t_max);
    if t_near >= t_far { return -1.0; }

    // Scan 16 uniform steps to bracket a sign change, then bisect 8× to converge
    let N  = 16u;
    let dt = (t_far - t_near) / f32(N);
    var ta = t_near;
    var fa = sh_f_at(ro + rd * ta, ctr, r, order, t_time, ph);

    for (var i = 1u; i <= N; i++) {
        let tb = t_near + f32(i) * dt;
        let fb = sh_f_at(ro + rd * tb, ctr, r, order, t_time, ph);
        if fa * fb <= 0.0 {
            var lo = ta; var flo = fa;
            var hi = tb;
            for (var j = 0u; j < 8u; j++) {
                let mid = (lo + hi) * 0.5;
                let fm  = sh_f_at(ro + rd * mid, ctr, r, order, t_time, ph);
                if flo * fm <= 0.0 { hi = mid; }
                else               { lo = mid; flo = fm; }
            }
            return (lo + hi) * 0.5;
        }
        ta = tb; fa = fb;
    }
    return -1.0;
}

// Surface normal at a SH sphere hit point (numerical gradient of sh_f_at).
fn sh_seg_normal(hit: vec3<f32>, ctr: vec3<f32>, r: f32, order: u32, t_time: f32, ph: f32) -> vec3<f32> {
    let e = 0.003;
    return safe_normalize(vec3<f32>(
        sh_f_at(hit + vec3<f32>(e,   0.0, 0.0), ctr, r, order, t_time, ph) - sh_f_at(hit - vec3<f32>(e,   0.0, 0.0), ctr, r, order, t_time, ph),
        sh_f_at(hit + vec3<f32>(0.0, e,   0.0), ctr, r, order, t_time, ph) - sh_f_at(hit - vec3<f32>(0.0, e,   0.0), ctr, r, order, t_time, ph),
        sh_f_at(hit + vec3<f32>(0.0, 0.0, e  ), ctr, r, order, t_time, ph) - sh_f_at(hit - vec3<f32>(0.0, 0.0, e  ), ctr, r, order, t_time, ph),
    ));
}

fn sdf_eval(p: vec3<f32>, prim: SdfPrimitive) -> f32 {
    if prim.kind == 0u  { return sdf_sphere(p, prim); }
    if prim.kind == 2u  { return sdf_plane(p, prim); }
    if prim.kind == 10u { return sdf_snake_s1(p, prim); }
    if prim.kind == 11u { return sdf_snake_s2(p, prim); }
    if prim.kind == 12u { return sdf_snake_s3(p, prim); }
    if prim.kind == 13u { return sdf_snake_s4(p, prim); }
    if prim.kind == 14u { return sdf_snake_s5(p, prim); }
    if prim.kind == 15u { return sdf_snake_sh(p, prim); }
    return sdf_box(p, prim);
}

fn scene_sdf(p: vec3<f32>) -> f32 {
    var d = 1e9;
    for (var i = 0u; i < arrayLength(&sdf_primitives); i++) {
        d = min(d, sdf_eval(p, sdf_primitives[i]));
    }
    return d;
}

// Returns (closest_idx, closest_d) in one pass to avoid a redundant loop at hit time.
fn scene_closest(p: vec3<f32>) -> vec2<f32> {
    var best_idx = 0u;
    var best_d = 1e9;
    for (var i = 0u; i < arrayLength(&sdf_primitives); i++) {
        let d = sdf_eval(p, sdf_primitives[i]);
        if d < best_d { best_d = d; best_idx = i; }
    }
    return vec2<f32>(f32(best_idx), best_d);
}

// Uses only the closest primitive — reduces 6×N_prims evaluations to 6×1.
// Correct because primitives don't overlap; at the hit point only one dominates.
fn sdf_normal(p: vec3<f32>, prim: SdfPrimitive) -> vec3<f32> {
    let e = 0.002;
    return safe_normalize(vec3<f32>(
        sdf_eval(p + vec3<f32>(e, 0.0, 0.0), prim) - sdf_eval(p - vec3<f32>(e, 0.0, 0.0), prim),
        sdf_eval(p + vec3<f32>(0.0, e, 0.0), prim) - sdf_eval(p - vec3<f32>(0.0, e, 0.0), prim),
        sdf_eval(p + vec3<f32>(0.0, 0.0, e), prim) - sdf_eval(p - vec3<f32>(0.0, 0.0, e), prim),
    ));
}

fn fresnel_schlick(cosTheta: f32, F0: vec3<f32>) -> vec3<f32> {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn distribution_ggx(NdotH: f32, roughness: f32) -> f32 {
    let PI = 3.14159265;
    let a2 = roughness * roughness * roughness * roughness;
    let d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}

fn geometry_schlick_ggx(NdotV: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = r * r / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-6);
}

fn shade_sdf(pos: vec3<f32>, normal: vec3<f32>, prim: SdfPrimitive) -> vec3<f32> {
    let PI = 3.14159265;
    let view_dir = safe_normalize(camera.view_pos.xyz - pos);
    let F0 = mix(vec3<f32>(0.04), prim.color, prim.metallic);
    var total = vec3<f32>(0.0);

    for (var i = 0u; i < arrayLength(&lights); i++) {
        let light = lights[i];
        let light_vec = light.position - pos;
        let dist = length(light_vec);
        let light_dir = safe_normalize(light_vec);
        let H = safe_normalize(view_dir + light_dir);

        var attenuation: f32;
        if light.strength == -1.0 {
            attenuation = 1.0;
        } else if light.strength == 0.0 {
            attenuation = 0.0;
        } else {
            let kl = 0.18 / max(light.strength, 0.001);
            let kq = 0.064 / max(light.strength, 0.001);
            attenuation = 1.0 / (1.0 + kl * dist + kq * dist * dist);
        }
        if attenuation < 0.001 { continue; }

        let NdotL = max(dot(normal, light_dir), 0.0);
        if NdotL <= 0.0 { continue; }

        let NdotV = max(dot(normal, view_dir), 0.0);
        let NdotH = max(dot(normal, H), 0.0);

        let D = distribution_ggx(NdotH, prim.roughness);
        let G = geometry_schlick_ggx(NdotV, prim.roughness) * geometry_schlick_ggx(NdotL, prim.roughness);
        let F = fresnel_schlick(max(dot(H, view_dir), 0.0), F0);

        let specular = D * G * F / max(4.0 * NdotV * NdotL, 1e-6);
        let kD = (1.0 - prim.metallic) * (vec3<f32>(1.0) - F);
        let diffuse = kD * prim.color / PI;

        total += (diffuse + specular) * light.colour * attenuation * NdotL;
    }

    let ambient = prim.color * 0.03;

    let world_reflect = reflect(-view_dir, normal);
    let num_mips = i32(textureNumLevels(sky));
    let sky_mip = prim.roughness * f32(max(num_mips - 1, 0));
    let reflection = textureSampleLevel(sky, sky_sampler, world_reflect, sky_mip).rgb;
    let F_ibl = fresnel_schlick(max(dot(normal, view_dir), 0.0), F0);
    let ibl = reflection * F_ibl;

    return total + ambient + ibl;
}

@compute @workgroup_size(8, 8)
fn sdf_composite(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(hdr_out);
    if id.x >= dims.x || id.y >= dims.y { return; }

    let pixel = vec2<i32>(i32(id.x), i32(id.y));

    let ndc_x = (f32(id.x) + 0.5) / f32(dims.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (f32(id.y) + 0.5) / f32(dims.y) * 2.0;

    // Reconstruct world-space ray (same as shadows.wgsl)
    let clip_near = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    let clip_far  = vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    let pos_near  = camera.inv_view * (camera.inv_proj * clip_near);
    let pos_far   = camera.inv_view * (camera.inv_proj * clip_far);

    let eps = 1e-5;
    if abs(pos_near.w) < eps || abs(pos_far.w) < eps { return; }

    let world_near = pos_near.xyz / pos_near.w;
    let world_far  = pos_far.xyz  / pos_far.w;
    let ray_dir    = safe_normalize(world_far - world_near);
    let ray_origin = camera.view_pos.xyz;

    // Compute t_max from the rasterized depth buffer so SDF can't overdraw raster geometry
    let depth = textureLoad(depth_texture, pixel, 0);
    var t_max = 500.0;
    if depth < (1.0 - 1e-5) {
        let clip_d  = vec4<f32>(ndc_x, ndc_y, depth, 1.0);
        let pos_d   = camera.inv_view * (camera.inv_proj * clip_d);
        let world_d = pos_d.xyz / max(abs(pos_d.w), eps);
        t_max = length(world_d - ray_origin) - 0.02;
    }

    if t_max <= 0.0 { return; }

    // --- Direct SH sphere-body intersection (kind=15): 1D bisection per segment.
    // No Lipschitz penalty, no blind march steps — just bracket + converge on the ray.
    var t_sh      = t_max;
    var sh_hit    = false;
    var sh_prim_i = 0u;
    var sh_seg_w  = vec3<f32>(0.0);
    var sh_order  = 0u;
    var sh_ph     = 0.0;
    for (var pi = 0u; pi < arrayLength(&sdf_primitives); pi++) {
        let pri = sdf_primitives[pi];
        if pri.kind != 15u { continue; }
        let r    = pri.half_ext.x;
        let base = snake_base(pri.kind);
        for (var j = 0u; j < 12u; j++) {
            let c   = snake_segs[base + j].xy;
            let sw  = pri.center + vec3<f32>(c.x, c.y, 0.0);
            let ph  = f32(j) * 0.52;
            let ord = sh_lod_order(length(camera.view_pos.xyz - sw) / max(r, 0.001));
            let t_hit = sh_intersect_seg(ray_origin, ray_dir, sw, r, ord, u_time.time, ph, t_sh);
            if t_hit > 0.0 {
                t_sh      = t_hit;
                sh_hit    = true;
                sh_prim_i = pi;
                sh_seg_w  = sw;
                sh_order  = ord;
                sh_ph     = ph;
            }
        }
    }

    // Sphere march for all other geometry (spikes use exact capsule SDF, so no Lipschitz issue).
    // Early-exit bound: no need to march past a confirmed SH sphere-body hit.
    var t = 0.01;
    var march_hit = false;
    var hit_pos   = vec3<f32>(0.0);
    let t_march_max = min(t_max, t_sh);
    for (var step = 0u; step < u_time.max_steps; step++) {
        if t >= t_march_max { break; }
        let p = ray_origin + ray_dir * t;
        let d = scene_sdf(p);
        if d < 0.001 {
            march_hit = true;
            hit_pos   = p;
            break;
        }
        t += max(d, 0.001);
    }

    if !march_hit && !sh_hit { return; }

    // Shade closest hit
    var final_pos      = vec3<f32>(0.0);
    var final_norm     = vec3<f32>(0.0, 1.0, 0.0);
    var final_prim_idx = 0u;

    if march_hit && (!sh_hit || t < t_sh) {
        final_pos      = hit_pos;
        let cl         = scene_closest(hit_pos);
        final_prim_idx = u32(cl.x);
        final_norm     = sdf_normal(hit_pos, sdf_primitives[final_prim_idx]);
    } else {
        final_pos      = ray_origin + ray_dir * t_sh;
        final_prim_idx = sh_prim_i;
        final_norm     = sh_seg_normal(final_pos, sh_seg_w,
                             sdf_primitives[sh_prim_i].half_ext.x,
                             sh_order, u_time.time, sh_ph);
    }

    let color = shade_sdf(final_pos, final_norm, sdf_primitives[final_prim_idx]);
    textureStore(hdr_out, pixel, vec4<f32>(color, 1.0));
}
