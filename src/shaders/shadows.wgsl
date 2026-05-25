struct Ray {
    origin: vec3<f32>,
    direction: vec3<f32>,
}
struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec4<f32>,
    view: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
}
struct Tri {
    v0: vec3<f32>,
    uc0: f32,
    v1: vec3<f32>,
    vc0: f32,
    v2: vec3<f32>,
    meta_data: u32,

    uvc1: vec2<f32>,
    uvc2: vec2<f32>,
}

struct AABB {
    position: vec3<f32>,
    _padding0: f32,
    min: vec3<f32>,
    _padding1: f32,
    max: vec3<f32>,
    _padding2: f32,
    root_bvh: u32,
    bvh_offset: u32,
    tri_offset: u32,
    _padding3: u32,
}
struct Inst {
    aabb: AABB,
    transform: mat4x4<f32>,
    rotate: mat4x4<f32>,
}
struct BvhNode {
    min: vec3<f32>,
    _padding0: f32,
    max: vec3<f32>,
    _padding1: f32,
    is_leaf: u32,
    _padding2: u32,
    base_children: vec2<u32>,
}
struct Chunk {
    coord: vec2<f32>,
    min: vec2<f32>,
    max: vec2<f32>,
    instances_start: u32,
    instances_count: u32,
    valid: u32,
    _padding1: u32,
    _padding2: u32,
    _padding3: u32
}
struct Light {
    position: vec3<f32>,
    strength: f32,
    colour: vec3<f32>,
    transparency: f32,
}
struct SdfPrimitive {
    center:   vec3<f32>,
    kind:     u32,
    half_ext: vec3<f32>,
    roughness: f32,
    color:    vec3<f32>,
    metallic: f32,
}
struct Graphics {
    shadows: u32,
    reflections: u32,
    upscale: u32,
    pad0: u32,
}
struct Meta {
    resolution: vec2<u32>,
    _padding: vec2<u32>,
    settings: Graphics,
}

const PRIMARY_RAY_MIN_T: f32 = 1e-4;
const SHADOW_RAY_MIN_T: f32 = 1e-3; 

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;

@group(1) @binding(0) var<storage, read> chunks: array<Chunk, 25>;
@group(1) @binding(1) var<storage, read> chunk_instances: array<u32>;

@group(2) @binding(0) var depth_texture: texture_depth_2d;
@group(2) @binding(1) var shadow_output: texture_storage_2d<rgba16float, write>;
@group(2) @binding(2) var<storage, read_write> meta_data: Meta;
@group(2) @binding(3) var<storage, read> global_inst: array<Inst>;

@group(3) @binding(0) var<storage, read> bvh_nodes: array<BvhNode>;
@group(3) @binding(1) var<storage, read> lights: array<Light>;
@group(3) @binding(2) var<storage, read> sdf_primitives: array<SdfPrimitive>;

@group(4) @binding(0) var sky: texture_cube<f32>;
@group(4) @binding(1) var sky_sampler: sampler;
@group(4) @binding(2) var textures: binding_array<texture_2d<f32>>;
@group(4) @binding(3) var normals: binding_array<texture_2d<f32>>;
@group(4) @binding(4) var samplers: sampler;

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let len2 = dot(v, v);
    if (len2 > 1e-10) {
        let inv_len = inverseSqrt(len2);
        return v * inv_len;
    }
    return vec3<f32>(0.0, 0.0, 0.0);
}

fn aabb_intersect(ray: Ray, min_pos: vec3<f32>, max_pos: vec3<f32>) -> f32 {
    var dir = ray.direction;
    let eps = 1e-5;

    if (abs(dir.x) < eps) {
        dir.x = select(-eps, eps, dir.x >= 0.0);
    }
    if (abs(dir.y) < eps) {
        dir.y = select(-eps, eps, dir.y >= 0.0);
    }
    if (abs(dir.z) < eps) {
        dir.z = select(-eps, eps, dir.z >= 0.0);
    }

    let inv_dir = 1.0 / dir;
    let t0 = (min_pos - ray.origin) * inv_dir;
    let t1 = (max_pos - ray.origin) * inv_dir;

    let tmin = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z));
    let tmax = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));

    if (tmax < 0.0 || tmin > tmax) {
        return -1.0;
    }
    return max(tmin, 0.0);
}

fn check_intersection(ray: Ray, tri: Tri, minT: f32, maxT: f32) -> vec4<f32> {
    let v0 = tri.v0;
    let v1 = tri.v1;
    let v2 = tri.v2;
    let e1 = v1 - v0;
    let e2 = v2 - v0;

    let pvec = cross(ray.direction, e2);
    let det = dot(e1, pvec);
    let EPS: f32 = 1e-6;

    if (abs(det) < EPS) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }

    let invDet = 1.0 / det;
    let tvec = ray.origin - v0;

    let u = dot(tvec, pvec) * invDet;
    if (u < 0.0 || u > 1.0) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }

    let qvec = cross(tvec, e1);
    let v = dot(ray.direction, qvec) * invDet;
    if (v < 0.0 || (u + v) > 1.0) {
        return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
    }

    let t = dot(e2, qvec) * invDet;
    if (t >= minT && t <= maxT) {
        return vec4<f32>(t, u, v, 1.0);
    }

    return vec4<f32>(-1.0, 0.0, 0.0, 0.0);
}

struct HitInfo {
    info: vec4<f32>,
    tri: Tri,
}


fn traverse_bvh(ray: Ray, inst: Inst, h_min: f32, h_max: f32, _id: vec3<u32>) -> HitInfo {
    var stack: array<u32, 64>;
    var stack_top: u32 = 0u;
    var closest_hit_local = h_max;
    var closest_hit_world = h_max;
    let dummy_tri = Tri(
        vec3<f32>(0.0, 0.0, 0.0),
        0.0,
        vec3<f32>(0.0, 0.0, 0.0),
        0.0,
        vec3<f32>(0.0, 0.0, 0.0),
        0u,
        vec2<f32>(0.0, 0.0),
        vec2<f32>(0.0, 0.0),
    );
    var hit_info = HitInfo(vec4<f32>(-1.0, 0.0, 0.0, 0.0), dummy_tri);

    let root_index = inst.aabb.root_bvh + inst.aabb.bvh_offset;
    stack[stack_top] = root_index;
    stack_top+=1u;

    let translation = vec3<f32>(inst.transform[3].x, inst.transform[3].y, inst.transform[3].z);
    let rot3 = mat3x3<f32>(
        inst.rotate[0].xyz,
        inst.rotate[1].xyz,
        inst.rotate[2].xyz,
    );
    let inv_rot = transpose(rot3);
    let local_origin = inv_rot * (ray.origin - translation);
    let local_dir = safe_normalize(inv_rot * ray.direction);
    let local_ray = Ray(local_origin, local_dir);

    var iter = 0u;
    while(stack_top>0u) {
        iter+=1u;
        stack_top-=1u;
        let node_i = stack[stack_top];
        if (node_i == 0u) {
            continue;
        }

        let node = bvh_nodes[node_i];

        let t = aabb_intersect(local_ray, node.min, node.max);
        if (t<0.0 || t> closest_hit_local) {
            continue;
        }

        if (node.is_leaf==1u) {
            let offset = inst.aabb.tri_offset;
            let start = node.base_children[0]+offset;
            let end = node.base_children[1]+offset;

            for (var i = start; i<end; i++) {
                let intersect = check_intersection(local_ray, tris[i], h_min, closest_hit_local);
                if (intersect.x>=0.0) {
                    let local_hit = local_ray.origin + local_ray.direction * intersect.x;
                    let world_hit = translation + (rot3 * local_hit);
                    let world_t = length(world_hit - ray.origin);
                    if (world_t < closest_hit_world) {
                        closest_hit_world = world_t;
                        closest_hit_local = intersect.x;
                        hit_info = HitInfo(vec4<f32>(world_t, intersect.y, intersect.z, 1.0), tris[i]);
                    }
                }
            }
        } else {
            let offset = inst.aabb.bvh_offset;
            let c0 = node.base_children[0]+offset;
            let c1 = node.base_children[1]+offset;
            
            if (stack_top < 64u) {
                stack[stack_top] = c0;
                stack_top += 1u;
            }
            if (stack_top < 64u) {
                stack[stack_top] = c1;
                stack_top += 1u;
            }

        }
    }
    return hit_info;
}

fn ray_sdf_sphere(ray: Ray, prim: SdfPrimitive, max_t: f32) -> f32 {
    let oc = ray.origin - prim.center;
    let r = prim.half_ext.x;
    let b = dot(oc, ray.direction);
    let c = dot(oc, oc) - r * r;
    let h = b * b - c;
    if h < 0.0 { return -1.0; }
    let t = -b - sqrt(h);
    if t > SHADOW_RAY_MIN_T && t < max_t { return t; }
    return -1.0;
}

fn ray_sdf_box(ray: Ray, prim: SdfPrimitive, max_t: f32) -> f32 {
    let t = aabb_intersect(ray, prim.center - prim.half_ext, prim.center + prim.half_ext);
    if t > SHADOW_RAY_MIN_T && t < max_t { return t; }
    return -1.0;
}

fn ray_sdf_plane(ray: Ray, prim: SdfPrimitive, max_t: f32) -> f32 {
    let n = safe_normalize(prim.center);
    let denom = dot(ray.direction, n);
    if abs(denom) < 1e-6 { return -1.0; }
    let t = (prim.half_ext.x - dot(ray.origin, n)) / denom;
    if t > SHADOW_RAY_MIN_T && t < max_t { return t; }
    return -1.0;
}

fn is_light_blocked(ray: Ray, light_pos: vec3<f32>, max: f32) -> vec2<f32> {

    for (var i = 0u; i < arrayLength(&global_inst); i++) {
        let intr = traverse_bvh(ray, global_inst[i], SHADOW_RAY_MIN_T, max, vec3<u32>(0u));
        if (intr.info.x <= max && intr.info.x >= 0.0) {
            return vec2<f32>(0.2, 0.0);
        }
    }

    for (var i = 0u; i < arrayLength(&sdf_primitives); i++) {
        let prim = sdf_primitives[i];
        var t = -1.0;
        if prim.kind == 0u {
            t = ray_sdf_sphere(ray, prim, max);
        } else if prim.kind == 2u {
            t = ray_sdf_plane(ray, prim, max);
        } else {
            t = ray_sdf_box(ray, prim, max);
        }
        if t >= 0.0 {
            return vec2<f32>(0.2, 0.0);
        }
    }

    return vec2<f32>(1.0, 0.0);
}

fn fresnel_schlick(c: f32, x: vec3<f32>) -> vec3<f32> {
    return x + (1.0 - x) * pow(1.0 - c, 5.0);
}

fn distribution_ggx(N: vec3<f32>, H: vec3<f32>, roughness: f32, PI: f32) -> f32 {
    let a  = roughness * roughness;
    let a2 = a * a;
    let NdotH = max(dot(N, H), 0.0);
    let NdotH2 = NdotH * NdotH;

    let denom = (NdotH2 * (a2 - 1.0) + 1.0);
    return a2 / max(PI * denom * denom, 1e-6);
}

fn geometry_schlick_ggx(NdotV: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return NdotV / (NdotV * (1.0 - k) + k);
}

fn geometry_smith(N: vec3<f32>, V: vec3<f32>, L: vec3<f32>, roughness: f32) -> f32 {
    let NdotV = max(dot(N, V), 0.0);
    let NdotL = max(dot(N, L), 0.0);
    let ggx1 = geometry_schlick_ggx(NdotV, roughness);
    let ggx2 = geometry_schlick_ggx(NdotL, roughness);
    return ggx1 * ggx2;
}

fn pbr_shade(object_colour: vec3<f32>, roughness: f32, metallic: f32, world_normal: vec3<f32>, view_dir: vec3<f32>, pos: vec3<f32>) -> vec3<f32> {
    let PI: f32 = 3.1415926;

    var numLights: u32 = arrayLength(&lights);

    var max_attenuation = 0.0;
    let a_strength = 0.1;

    let F0 = mix(vec3<f32>(0.04), object_colour, metallic);
    var total = vec3<f32>(0.0);

    for (var i: u32 = 0u; i<numLights; i+=1u) {
        let current_light = lights[i];
        let light_vector = current_light.position - pos;
        let distance = length(light_vector);
        
        var attenuation = 0.0;
        if current_light.strength==-1.0 {
            attenuation = 1.0;
        } else {
            let k_linear = 0.18 / max(current_light.strength, 0.001);
            let k_quadratic = 0.064 / max(current_light.strength, 0.001);
            attenuation = 1.0 / (1.0 + k_linear * distance + k_quadratic * distance * distance);
        }
        max_attenuation = attenuation;
        if (attenuation>0.0) {

            let light_dir = normalize(light_vector);
            let H = normalize(view_dir + light_dir);

            let ndot = max(dot(world_normal, light_dir), 0.0);

            if (ndot <= 0.0) { continue; }
            // cook torrance style brdf

            let emission = current_light.colour * attenuation;

            let D = distribution_ggx(world_normal, H, roughness, PI);
            let G = geometry_smith(world_normal, view_dir, light_dir, roughness);
            let F = fresnel_schlick(max(dot(H, view_dir), 0.0), F0);

            let n = D*G*F;
            let d = max(4.0*max(dot(world_normal, view_dir), 0.0)*ndot, 1e-6);
            let specular = n/d;

            let kD = (1.0-metallic);

            let diff = kD * (object_colour/PI);

            total += (diff + specular) * emission * ndot;

        }
    }

    let sky_mip = roughness * (max(f32(textureNumLevels(sky)-1),0.0));
    
    let world_reflect: vec3<f32> = reflect(-view_dir, world_normal);
    var reflection: vec3<f32> = textureSampleLevel(sky, sky_sampler, world_reflect, sky_mip).rgb;
    
    let F = fresnel_schlick(max(dot(world_normal, view_dir), 0.0), F0);

    let shaded = total + (reflection * F);
    return shaded;
}

@compute @workgroup_size(8,8)
fn ray_trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let resolution = meta_data.resolution;
    let writePixel = vec2<i32>(i32(id.x), i32(id.y));
    if (resolution.x == 0u || resolution.y == 0u) {
        textureStore(shadow_output, writePixel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    if (id.x >= resolution.x || id.y >= resolution.y) {
        return;
    }

    let pixel = vec2<u32>(id.x,id.y);
    let ndc_x = (f32(pixel.x) + 0.5) / f32(resolution.x) * 2.0 - 1.0;
    let ndc_y = 1.0 - (f32(pixel.y) + 0.5) / f32(resolution.y) * 2.0;



    let depth = textureLoad(depth_texture, writePixel, 0);
    if (depth >= 1.0-1e-5) {
        textureStore(shadow_output, writePixel, vec4<f32>(1.0, 1.0, 1.0, 1.0));
        return;
    }

    let clip_near = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    let clip_far  = vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);

    let pos_near = camera.inv_view * (camera.inv_proj * clip_near);
    let pos_far  = camera.inv_view * (camera.inv_proj * clip_far);

    let eps = 1e-5;
    if (abs(pos_near.w) < eps || abs(pos_far.w) < eps) {
        textureStore(shadow_output, writePixel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let world_near = pos_near.xyz / pos_near.w;
    let world_far  = pos_far.xyz / pos_far.w;

    let dir = safe_normalize(world_far - world_near);
    let ray = Ray(camera.view_pos.xyz, dir);

    var chunks_hit: array<vec2<f32>, 25>;
    var hit_count = 0u;
    for (var i = 0u; i<25u; i++) {
        let chunk = chunks[i];
        if (chunk.valid==0) {
            continue;
        }
        let chunk_min = vec3<f32>(chunk.min.x, -1000.0, chunk.min.y);
        let chunk_max = vec3<f32>(chunk.max.x, 1000.0, chunk.max.y);
        let intr = aabb_intersect(ray, chunk_min, chunk_max);
        if (intr>=0.0) {
            chunks_hit[hit_count] = vec2<f32>(intr, f32(i));
            hit_count+=1u;
        }
    }
    var hit = false;
    var closest_hit = 500.0;
    var hit_pos = vec3<f32>(0.0,0.0,0.0);
    var inst_hit: Inst;
    var tri_hit: Tri;
    var tri_1bary = vec2<f32>(0.0, 0.0);

    for (var c = 0u; c<hit_count; c++) {
        let chunk = chunks[u32(chunks_hit[c].y)];
        let start = chunk.instances_start;
        let end = start+chunk.instances_count;
        for (var i = start; i<end; i++) {
            let idx = chunk_instances[i];
            let inst = global_inst[idx];
            
            let ab = aabb_intersect(ray, inst.aabb.min, inst.aabb.max);
            if (ab>0.0) {
                let intersect = traverse_bvh(ray, inst, PRIMARY_RAY_MIN_T, closest_hit, id);
                if (intersect.info.x>=0.0) {
                    closest_hit = intersect.info.x;
                    hit = true;
                    hit_pos = ray.origin+ray.direction*intersect.info.x;
                    inst_hit = inst;
                    tri_hit = intersect.tri;
                    tri_1bary = intersect.info.yz;
                }
            }
        }
    }
    var lit = 1.0;
    var dist = 0.0;
    var lights_hit = 0u;
    if (hit) {
        lit = 0.1;
        let hit_dist = abs(length(camera.view_pos.xyz - hit_pos));
        for (var i = 0u; i<arrayLength(&lights); i++) {
            let light = lights[i];
            let to_light = light.position-hit_pos;
            let dist_to_light = length(to_light);
            
            let k_linear = 0.18 / max(light.strength, 0.0001);
            let k_quadratic = 0.064 / max(light.strength, 0.0001);
            var attenuation = 1.0 / (1.0 + k_linear * dist_to_light + k_quadratic * dist_to_light * dist_to_light);
            if (light.strength==-1.0) {
                attenuation = 1.0;
                lit+=0.2;
            } else {
                if (light.strength==0.0) {
                    attenuation = 0.0;
                }
            }
            if (attenuation>0.001) {
                let light_ray = Ray(hit_pos, safe_normalize(to_light));
                let shadow = is_light_blocked(light_ray, light.position, dist_to_light);
                lit+=shadow.x*attenuation;
                dist+=shadow.y;
                lights_hit+=1u;
            }
        }
        if (lights_hit == 0u) {
            lights_hit = 1u;
        }
        lit = min(lit/f32(lights_hit), 1.0);
        dist = dist/f32(lights_hit);

    }
    var reflection_colour: vec3<f32> = vec3<f32>(0.0);
    if (hit && meta_data.settings.reflections == 3u) {
        let e1 = tri_hit.v1 - tri_hit.v0;
        let e2 = tri_hit.v2 - tri_hit.v0;
        let local_n = safe_normalize(cross(e1, e2));

        let model = inst_hit.transform * inst_hit.rotate;
        var world_n = safe_normalize((model * vec4f(local_n, 0.0)).xyz);

        let tex_id = tri_hit.meta_data & 0xFFu;
        let rough_u = (tri_hit.meta_data >> 8u) & 0xFFu;

        let roughness = f32(rough_u) / 255.0;

        let u = tri_1bary.x;
        let v = tri_1bary.y;
        let w = 1.0 - u - v;

        let uv0 = vec2<f32>(tri_hit.uc0, 1.0-tri_hit.vc0);
        let uv1 = vec2<f32>(tri_hit.uvc1.x, 1.0-tri_hit.uvc1.y);
        let uv2 = vec2<f32>(tri_hit.uvc2.x, 1.0-tri_hit.uvc2.y);;
        let uv = w * uv0 + u * uv1 + v * uv2;

        let normal = textureSampleLevel(normals[tex_id], samplers, uv, 0.0).rgb;
        var tangent_normal = normal * 2.0 - 1.0;
        tangent_normal = safe_normalize(mix(vec3f(0.0, 0.0, 1.0), tangent_normal, 0.25));

        let duv1 = uv1 - uv0;
        let duv2 = uv2 - uv0;

        let f = 1.0 / (duv1.x * duv2.y - duv2.x * duv1.y);

        var T = (model*vec4<f32>(
            f * (duv2.y * e1.x - duv1.y * e2.x),
            f * (duv2.y * e1.y - duv1.y * e2.y),
            f * (duv2.y * e1.z - duv1.y * e2.z),
            0.0,
        )).xyz;

        let N = world_n;
        T = normalize(T - N * dot(T, N));
        let B = cross(N, T);
        let tbn = mat3x3f(T, B, N);

        let world_normal = normalize(tbn * tangent_normal);
        
        let view_dir = normalize(camera.view_pos.xyz - hit_pos);
        let reflect_dir = normalize(reflect(-view_dir, world_normal));

        if (roughness<=0.4) {
            var closest_reflect = 500.0;
            var tri_bary = vec2<f32>(0.0, 0.0);
            var tri_hit = Tri(
                vec3<f32>(0.0, 0.0, 0.0),
                0.0,
                vec3<f32>(0.0, 0.0, 0.0),
                0.0,
                vec3<f32>(0.0, 0.0, 0.0),
                0u,
                vec2<f32>(0.0, 0.0),
                vec2<f32>(0.0, 0.0),
            );
            var inst: Inst;
            var reflected_pos: vec3<f32>;

            for (var i = 0u; i < arrayLength(&global_inst); i++) {
                let reflect_ray = Ray(hit_pos + world_n * 0.001, reflect_dir);
                let intr = traverse_bvh(reflect_ray, global_inst[i], 0.0001, closest_reflect, id);
                if (intr.info.x >= 0.0 && intr.info.x < closest_reflect) {
                    closest_reflect = intr.info.x;
                    tri_bary = vec2<f32>(intr.info.y, intr.info.z);
                    tri_hit = intr.tri;
                    inst = global_inst[i];
                    reflected_pos = reflect_ray.origin + reflect_ray.direction * intr.info.x;
                }
            }
            if closest_reflect < 500.0 {
                let e1 = tri_hit.v1 - tri_hit.v0;
                let e2 = tri_hit.v2 - tri_hit.v0;
                let local_n = safe_normalize(cross(e1, e2));

                let model = inst.transform * inst.rotate;
                var world_n = safe_normalize((model * vec4f(local_n, 0.0)).xyz);
                let view_dir = safe_normalize(hit_pos - reflected_pos);

                let u = tri_bary.x;
                let v = tri_bary.y;
                let w = 1.0 - u - v;

                let uv0 = vec2<f32>(tri_hit.uc0, 1.0-tri_hit.vc0);
                let uv1 = vec2<f32>(tri_hit.uvc1.x, 1.0-tri_hit.uvc1.y);
                let uv2 = vec2<f32>(tri_hit.uvc2.x, 1.0-tri_hit.uvc2.y);

                let uv = w * uv0 + u * uv1 + v * uv2;

                let tex_id = tri_hit.meta_data & 0xFFu;

                let rough_u = (tri_hit.meta_data >> 8u) & 0xFFu;
                let metallic_u = (tri_hit.meta_data >> 16u) & 0xFFu;

                let metallic = f32(metallic_u) / 255.0;
                //let sim_roughness = f32(rough_u) / 255.0;
                
                let limit = f32(textureNumLevels(textures[tex_id])-1);
                let reflection_mip = min(roughness *limit, limit);
                let object_colour = textureSampleLevel(textures[tex_id], samplers, uv, reflection_mip).rgb;
                reflection_colour = pbr_shade(object_colour, roughness, metallic, world_n, view_dir, reflected_pos);

            } else {
                let mip = roughness * (max(f32(textureNumLevels(sky)-1),0.0));
                reflection_colour = textureSampleLevel(sky, sky_sampler, reflect_dir, mip).rgb;
            }
        } else {
            let mip = roughness * (max(f32(textureNumLevels(sky)-1),0.0));
            reflection_colour = textureSampleLevel(sky, sky_sampler, reflect_dir, mip).rgb;
        }
    }

    textureStore(shadow_output, writePixel, vec4<f32>(reflection_colour, lit));
}
