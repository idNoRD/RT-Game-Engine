struct PBR {
    roughness: f32,
    metallic: f32,
    alpha: f32,
    _padding: f32,
}

@group(0) @binding(0) var texture: texture_2d<f32>;
@group(0) @binding(1) var texture_sampler: sampler;
@group(0) @binding(2) var norm_texture: texture_2d<f32>;
@group(0) @binding(3) var norm_sampler: sampler;
@group(0) @binding(4) var<uniform> pbr: PBR;

struct Light {
    position: vec3<f32>,
    strength: f32,
    colour: vec3<f32>,
    transparency: f32,
}
struct LightStorage {
    lights: array<Light>,
}
@group(1) @binding(0)
var<storage, read> light_static_storage: LightStorage;

@group(2) @binding(0) var shadow_map: texture_2d<f32>;
@group(2) @binding(1) var shadow_sampler: sampler;

struct CameraUniform {
    view_proj: mat4x4<f32>,
    view_pos: vec4<f32>,
    view: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    inv_view: mat4x4<f32>,
};
struct Graphics {
    shadows: u32,
    reflections: u32,
    upscale: u32,
    reflection_pass: u32,
};
@group(3) @binding(0) var env: texture_cube<f32>;
@group(3) @binding(1) var irradiance: texture_cube<f32>;
@group(3) @binding(2) var sky: texture_cube<f32>;
@group(3) @binding(3) var env_sampler: sampler;
@group(3) @binding(4) var<uniform> camera: CameraUniform;
@group(3) @binding(5) var<uniform> graphics: Graphics;


struct Vertex {
    @location(0) position: vec3<f32>,
    @location(1) txt_coords: vec2<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tangent: vec3<f32>,
    @location(4) bitangent: vec3<f32>,
}

struct VertexPayload{
    @builtin(position) position: vec4<f32>,
    @location(0) texCoord: vec2<f32>,    
    @location(1) world_position: vec3<f32>,
    @location(2) world_view_position: vec3<f32>,
    @location(3) world_light_position: vec3<f32>,
    @location(4) world_normal: vec3<f32>,
    @location(5) world_tangent: vec3<f32>,
    @location(6) world_bitangent: vec3<f32>,
    @location(7) tangent_matrix_col0: vec3<f32>,
    @location(8) tangent_matrix_col1: vec3<f32>,
    @location(9) tangent_matrix_col2: vec3<f32>,
};
struct InstanceInput {
    @location(5) model_matrix_0: vec4<f32>,
    @location(6) model_matrix_1: vec4<f32>,
    @location(7) model_matrix_2: vec4<f32>,
    @location(8) model_matrix_3: vec4<f32>,

    @location(9) norm_0: vec3<f32>,
    @location(10) norm_1: vec3<f32>,
    @location(11) norm_2: vec3<f32>,
}

@vertex
fn vs_main(vertex: Vertex, instance: InstanceInput) -> VertexPayload {
    var out: VertexPayload;
    let model_matrix = mat4x4<f32>(
        instance.model_matrix_0,
        instance.model_matrix_1,
        instance.model_matrix_2,
        instance.model_matrix_3,
    );
    let normal_matrix = mat3x3<f32>(
        instance.norm_0,
        instance.norm_1,
        instance.norm_2,
    );
    let N = normalise(normal_matrix * vertex.normal);
    let T = normalise(normal_matrix * vertex.tangent);
    let B = normalise(normal_matrix * vertex.bitangent);
    let tangent_matrix = mat3x3<f32>(T,B,N);

    let world_position = model_matrix * vec4<f32>(vertex.position, 1.0);
    out.position = camera.view_proj * world_position;
    out.texCoord = vec2<f32>(vertex.txt_coords.x, 1.0 - vertex.txt_coords.y);

    out.world_normal = N;
    out.world_tangent = T;
    out.world_bitangent = B;
    out.world_position = world_position.xyz;
    out.world_view_position = camera.view_pos.xyz;
    out.tangent_matrix_col0 = tangent_matrix[0];
    out.tangent_matrix_col1 = tangent_matrix[1];
    out.tangent_matrix_col2 = tangent_matrix[2];
    return out;
}

fn normalise(v: vec3<f32>) -> vec3<f32> {
    let l = length(v);
    if (l > 1e-6) {
        return v / l;
    } else {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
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

@fragment
fn fs_main(in: VertexPayload) -> @location(0) vec4<f32> {
    let PI: f32 = 3.1415926;
    let roughness = clamp(pbr.roughness, 0.0, 1.0);
    let metallic = clamp(pbr.metallic, 0.0, 1.0);
    let TBN = mat3x3<f32>(
        in.tangent_matrix_col0,
        in.tangent_matrix_col1,
        in.tangent_matrix_col2,
    );
    let object_colour: vec3<f32> = textureSampleLevel(texture, texture_sampler, in.texCoord,0.0).rgb;

    let normal_dist = abs(length(in.world_view_position-in.world_position));

    let object_normal: vec3<f32> = textureSampleLevel(norm_texture, norm_sampler, in.texCoord, 0.0).xyz;
    var tangent_normal = normalise(object_normal * 2.0 - 1.0);
    tangent_normal = normalize(mix(vec3f(0.0, 0.0, 1.0), tangent_normal, 0.75));

    let world_normal = normalise(TBN * tangent_normal);

    let view_dir = normalise(in.world_view_position - in.world_position);

    var numLights: u32 = arrayLength(&light_static_storage.lights);

    var max_attenuation = 0.0;

    var shadow_sample = 1.0;
    var rt_col = vec3<f32>(0.0);
    
    if (graphics.shadows!=0u) {
        let proj_coords = camera.view_proj*vec4<f32>(in.world_position,1.0);
        let ndc = proj_coords.xy / proj_coords.w;
        let sm_coords = vec2<f32>(ndc.x * 0.5 + 0.5, -ndc.y * 0.5 + 0.5);
        let sampled_pixel = textureSample(shadow_map, shadow_sampler, sm_coords);
        shadow_sample = clamp(sampled_pixel.a, 0.0, 1.0);
        if (graphics.reflections==3u) {
            rt_col = clamp(sampled_pixel.rgb, vec3<f32>(0.0), vec3<f32>(64.0));
        }
    }
    
    let a_strength = 0.1;

    let F0 = mix(vec3<f32>(0.04), object_colour, metallic);
    var total = vec3<f32>(0.0);

    for (var i: u32 = 0u; i<numLights; i+=1u) {
        let current_light = light_static_storage.lights[i];
        let light_vector = current_light.position - in.world_position;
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
    let env_mip = roughness * (max(f32(textureNumLevels(env)-1),0.0));
    
    let world_reflect: vec3<f32> = reflect(-view_dir, world_normal);
    let probe_reflect: vec3<f32> = vec3<f32>(world_reflect.x, -world_reflect.y, world_reflect.z);
    var reflection: vec3<f32>; 
    if (graphics.reflections==0u) || (graphics.reflection_pass==1u) {
        reflection = textureSampleLevel(sky, env_sampler, world_reflect, sky_mip).rgb;
    } else {
        if (graphics.reflections==3u) {
            reflection = rt_col;
        } else {
            reflection = textureSampleLevel(env, env_sampler, probe_reflect, env_mip).rgb;
        }
    }
    
    let F = fresnel_schlick(max(dot(world_normal, view_dir), 0.0), F0);
    
    let probe_normal = vec3<f32>(world_normal.x, -world_normal.y, world_normal.z);
    let irrad_lookup = select(world_normal, probe_normal, graphics.reflections != 0u);
    let irrad = select(
        vec3<f32>(0.0),
        textureSample(irradiance, env_sampler, irrad_lookup).rgb,
        graphics.reflection_pass == 0u
    );
    let diffuse_ibl = irrad *1.5 * object_colour / PI;

    let diffuse_term = diffuse_ibl * (1.0 - metallic);

    let shaded = (total + (reflection * F) + diffuse_term)*shadow_sample;
    return vec4<f32>(shaded, pbr.alpha);
}
