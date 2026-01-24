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
    _padding0: f32,
    v1: vec3<f32>,
    _padding1: f32,
    v2: vec3<f32>,
    _padding2: f32,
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
    color: vec3<f32>,
    transparency: f32,
}
struct Meta {
    resolution: vec2<u32>,
    _padding: vec2<u32>,
}

const PRIMARY_RAY_MIN_T: f32 = 1e-3;
const SHADOW_RAY_MIN_T: f32 = 5e-3; 

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<storage, read> tris: array<Tri>;

@group(1) @binding(0) var<storage, read> chunks: array<Chunk, 25>;
@group(1) @binding(1) var<storage, read> chunk_instances: array<u32>;

@group(2) @binding(0) var shadow_output: texture_storage_2d<rgba16float, write>;
@group(2) @binding(1) var<storage, read_write> meta_data: Meta;
@group(2) @binding(2) var<storage, read> global_inst: array<Inst>;

@group(3) @binding(0) var<storage, read> bvh_nodes: array<BvhNode>;
@group(3) @binding(1) var<storage, read> lights: array<Light>;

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
    if (tmin >= 0.0) {
        return tmin;
    } else {
        return tmax;
    }; 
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


fn traverse_bvh(ray: Ray, inst: Inst, h_min: f32, h_max: f32, id: vec3<u32>) -> vec4<f32> {
    var stack: array<u32, 128>;
    var stack_top: u32 = 0u;
    var closest_hit_local = h_max;
    var closest_hit_world = h_max;
    var hit_info = vec4<f32>(-1.0,0.0,0.0,0.0);

    let nodes_len = arrayLength(&bvh_nodes);
    let tris_len = arrayLength(&tris);

    let root_index = inst.aabb.root_bvh + inst.aabb.bvh_offset;

    if (root_index == 0u || root_index >= nodes_len) {
        return hit_info;
    }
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

            if (start >= tris_len || end > tris_len) {
                continue;
            }

            for (var i = start; i<end; i++) {
                let intersect = check_intersection(local_ray, tris[i], h_min, closest_hit_local);
                if (intersect.x>=0.0) {
                    let local_hit = local_ray.origin + local_ray.direction * intersect.x;
                    let world_hit = translation + (rot3 * local_hit);
                    let world_t = length(world_hit - ray.origin);
                    if (world_t < closest_hit_world) {
                        closest_hit_world = world_t;
                        closest_hit_local = intersect.x;
                        hit_info = vec4<f32>(world_t, intersect.y, intersect.z, 1.0);
                    }
                }
            }
        } else {
            let offset = inst.aabb.bvh_offset;
            let c0 = node.base_children[0]+offset;
            let c1 = node.base_children[1]+offset;
            
            if (c0 < nodes_len && stack_top < 128u) {
                stack[stack_top] = c0;
                stack_top += 1u;
            }
            if (c1 < nodes_len && stack_top < 128u) {
                stack[stack_top] = c1;
                stack_top += 1u;
            }

        }
    }
    return hit_info;
}

fn is_light_blocked(ray: Ray, light_pos: vec3<f32>, max: f32) -> vec2<f32> { 
    var min_d = max; 
    let to_light = light_pos-ray.origin; 
    let dist = length(to_light); 
    let bias = SHADOW_RAY_MIN_T; 
    let light_dir = safe_normalize(to_light); 
    let light_ray = Ray(ray.origin + light_dir * bias, light_dir); 

    for (var i = 0u; i<arrayLength(&global_inst); i++) {
        let intr = traverse_bvh(light_ray, global_inst[i], SHADOW_RAY_MIN_T, max, vec3<u32>(0u)); 
        if (intr.x>0.0) { 
            min_d = min(min_d, intr.x); 
        } 
    } 
    if (min_d >= max) { 
        return vec2<f32>(1.0, 0.0); 
    }
    let max_light_dist = min(max, 50.0);
    let t = clamp(min_d / max_light_dist, 0.0, 1.0); 
    let min_vis = 0.1; // darkest shadow
    let max_vis = 0.5; // brightest shadow
    let visibility = mix(min_vis, max_vis, t); 
    return vec2<f32>(visibility, t);
}

@compute @workgroup_size(8,8)
fn ray_trace(@builtin(global_invocation_id) id: vec3<u32>) {
    let resolution = meta_data.resolution;
    if (resolution.x == 0u || resolution.y == 0u) {
        let writePixel = vec2<i32>(i32(id.x), i32(id.y));
        textureStore(shadow_output, writePixel, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    if (id.x >= resolution.x || id.y >= resolution.y) {
        return;
    }
    let pixel = vec2<u32>(id.x,id.y);
    let ndc_x = f32(pixel.x) / f32(resolution.x) * 2.0 - 1.0;
    let ndc_y = f32(pixel.y) / f32(resolution.y) * 2.0 - 1.0;

    let clip_near = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    let clip_far  = vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);

    let pos_near = camera.inv_view * (camera.inv_proj * clip_near);
    let pos_far  = camera.inv_view * (camera.inv_proj * clip_far);

    let eps = 1e-5;
    if (abs(pos_near.w) < eps || abs(pos_far.w) < eps) {
        let writePixel = vec2<i32>(i32(id.x), i32(id.y));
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
    //sort by the dist
    if (hit_count>1u) {
        for (var i =0u; i<hit_count; i++) {
            for (var x = 0u; x<hit_count-1u; x++) {
                if (chunks_hit[x].x>chunks_hit[x+1u].x) {
                    let swap = chunks_hit[x];
                    chunks_hit[x] = chunks_hit[x+1u];
                    chunks_hit[x+1u]=swap;
                }
            }
        }
    }
    var hit = false;
    var closest_hit = 500.0;
    var hit_pos = vec3<f32>(0.0,0.0,0.0);
    var inst_hit: Inst;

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
                if (intersect.x>=0.0) {
                    closest_hit = intersect.x;
                    hit = true;
                    hit_pos = ray.origin+ray.direction*intersect.x;
                    inst_hit = inst;
                }
            }
        }
    }
    var lit = 0.1;
    var dist = 0.0;
    var lights_hit = 0u;
    if (hit) {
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
    let writePixel = vec2<i32>(i32(id.x),i32(id.y));
    textureStore(shadow_output, writePixel, vec4<f32>(lit, dist, 0.0, 1.0));
}
