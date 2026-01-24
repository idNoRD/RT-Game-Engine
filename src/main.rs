use bytemuck::{self, cast_slice};
use glfw::{fail_on_errors, Action, Context, Key, Window, WindowEvent};
use rand::{rng, Rng};
use rapier3d::{na::Vector3 as RapVec3, prelude::RigidBodyHandle};
use rayon::prelude::*;
use base::{
    bind_group_layout,
    material::{Depth, HdrLoader},
    pipeline::{self, Pipeline},
};
use shaders::{
    light::{Light, LightInstance},
    ray_trace::{self, BvhNode, GpuInstance, GpuMeta},
    sky::{self, Env},
};
use std::{
    collections::{HashMap, HashSet},
    thread,
    time::{Duration, Instant},
};
use tokio::{self};
use wgpu::{self, util::DeviceExt};
mod model;
mod base;
use cgmath::{Deg, EuclideanSpace, InnerSpace, Point3, Quaternion, Rad, Rotation3, Vector3, Zero};
use model::{
    models::{self, Vertex, VertexModel},
    object::{self, Object, ObjectInstance},
};
mod player;
use anyhow;
mod shaders;
use bimap::BiHashMap;
use player::{
    camera::{Camera, CameraController, CameraUniform, Jump, Proj},
    chunks::{Chunk, ChunkSystem},
    physics::Physics,
};

use crate::{
    base::pipeline::ColourGrading,
    shaders::{mipgen::Irradiance, upscale::Upscaler},
};

pub enum ColliderType {
    ConvexHull,
    TriMesh,
    Cuboid,
}
pub enum Layout {
    Desert,
    OpenArea,
    Dark,
    Room,
}
#[derive(Debug)]
pub struct Sun {
    pub key: Option<String>,
    pub direction: Vector3<f32>,
    pub color: Vector3<f32>,
    pub distance: f32,
}
pub struct ObjMeta {
    name: String,
    instances_per_row: u32,
    spacing: f32,
    auto_rotate: bool,
    position: Vec<Vector3<f32>>,
    rotation: Quaternion<f32>,
    collider_type: ColliderType,
    dynamic: bool,
    friction: f32,
    mass: f32,
}
pub struct LightMeta {
    name: String,
    instances_per_row: u32,
    spacing: f32,
    position: Vec<Vector3<f32>>,
    color: Vec<Vector3<f32>>,
    strength: f32,
    transparency: f32,
}

struct RenderOrder {
    objects: Vec<String>,
    lights: Vec<String>,
    transparent_objects: Vec<String>,
    transparent_lights: Vec<String>,
}
struct RayTracing {
    shadow_pipeline: Option<wgpu::ComputePipeline>,
    is_on: bool,
    is_on_flag: wgpu::Buffer,
    shadow: wgpu::Texture,
    shadow_view: wgpu::TextureView,
    shadow_map_binding: Option<wgpu::BindGroup>,
    shadow_map_binding_layout: wgpu::BindGroupLayout,
    shadow_map_sampler: wgpu::Sampler,
    chunking_system: ChunkSystem,

    binding0: Option<wgpu::BindGroup>,
    binding1: Option<wgpu::BindGroup>,
    binding2: Option<wgpu::BindGroup>,
    binding3: Option<wgpu::BindGroup>,

    layouts: Option<[wgpu::BindGroupLayout; 4]>,

    meta: GpuMeta,
    meta_buffer: wgpu::Buffer,

    upscaler: Upscaler,
}

struct World {
    camera: Camera,
    camera_uniform: CameraUniform,
    camera_buffer: wgpu::Buffer,
    camera_proj: Proj,
    camera_bind_group: wgpu::BindGroup,
    camera_controls: CameraController,
    objects: HashMap<String, Object>,
    object_register: BiHashMap<String, u32>,
    lights: HashMap<String, Light>,
    light_binding: Option<wgpu::BindGroup>,
    light_buf: wgpu::Buffer,
    global_light_instances: Vec<LightInstance>,
    sky_binding: wgpu::BindGroup,
    physics_world: Physics,
    camera_handle: RigidBodyHandle,
    speed_multiplier: f32,
    sun: Sun,
}

struct State<'a> {
    instance: wgpu::Instance,
    surface: wgpu::Surface<'a>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    size: (i32, i32),
    window: &'a mut Window,
    render_pipeline: wgpu::RenderPipeline,
    material_binding_layout: wgpu::BindGroupLayout,
    depth_texture: Depth,
    light_pipeline: wgpu::RenderPipeline,
    hdr: pipeline::HdrPipeline,
    sky_pipeline: wgpu::RenderPipeline,
    world: World,
    render_order: RenderOrder,
    env: Env,
    debug_bindings: Option<wgpu::BindGroup>,
    debug_pipeline: Option<wgpu::RenderPipeline>,
    ray_tracing: RayTracing,
    irradiance: Irradiance,
}

impl<'a> State<'a> {
    async fn new(window: &'a mut Window, free_fly: bool) -> Self {
        let size = window.get_framebuffer_size();
        let instance_descriptor = wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::VALIDATION,
            ..Default::default()
        };
        let instance = wgpu::Instance::new(&instance_descriptor);
        let target = unsafe { wgpu::SurfaceTargetUnsafe::from_window(&window) }.unwrap();
        let surface = unsafe { instance.create_surface_unsafe(target) }.unwrap();
        let adapter_descripter = wgpu::RequestAdapterOptionsBase {
            power_preference: wgpu::PowerPreference::default(),
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        };
        let adapter = instance.request_adapter(&adapter_descripter).await.unwrap();

        let mut mem_limit = wgpu::Limits::default();
        mem_limit.max_buffer_size = adapter.limits().max_buffer_size;
        let device_desciptor = wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
            required_limits: mem_limit,
            label: Some("Device"),
            memory_hints: wgpu::MemoryHints::Performance,
        };
        let (device, queue) = adapter
            .request_device(&device_desciptor, None)
            .await
            .unwrap();
        let surface_compatibilities = surface.get_capabilities(&adapter);
        let surface_format = surface_compatibilities
            .formats
            .iter()
            .copied()
            .filter(|f| f.is_srgb())
            .next()
            .unwrap_or(surface_compatibilities.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.0 as u32,
            height: size.1 as u32,
            present_mode: surface_compatibilities.present_modes[0],
            alpha_mode: surface_compatibilities.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        println!("Creating Sky");

        let loader = HdrLoader::new(&device);

        let fx = ColourGrading {
            exposure: 1.1,
            contrast: 1.0,
            saturation: 1.1,
            tint: 0.0,
            temp: 0.4,
            viginette: 0.1,
            _pad0: 0.0,
            _pad1: 1.0,
        };
        let sky_file = "sunset.hdr";

        let sky = tokio::task::spawn_blocking({
            let device = device.clone();
            let queue = queue.clone();
            move || loader.from_equirectangular_img(&device, &queue, sky_file, "sky", 4096, Some("Sky"))
        });
        let material_binding_layout: wgpu::BindGroupLayout;
        {
            let mut builder = bind_group_layout::Builder::new(&device);
            builder.add_material();
            material_binding_layout = builder.build("Material bind group layout");
        }
        let jump = Jump {
            is_requested: false,
            jump_buffer: 0,
            jump_buffer_limit: 5,
            cayote_time: 0,
            cayote_time_limit: 5,
        };
        let camera = Camera {
            position: Point3::new(0.0, 2.0, 0.0),
            pitch: Rad(0.0),
            yaw: Rad(0.0),
            velocity: Vector3::zero(),
            jump,
            free_fly,
        };
        let projection = Proj::new(config.width, config.height, 90.0, 0.01, 1000.0);
        let camera_controller = CameraController::new(&window, 10.0, 0.0035);
        let mut camera_uniform = CameraUniform::new();
        camera_uniform.update_view_proj(&camera, projection);
        let camera_buff = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Camera Buffer"),
            contents: bytemuck::cast_slice(&[camera_uniform]),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let camera_binding_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Camera_Bind_Group_Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX
                        | wgpu::ShaderStages::FRAGMENT
                        | wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });
        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &camera_binding_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buff.as_entire_binding(),
            }],
            label: Some("Camera_Bind_Group"),
        });
        let shadow_map_binding_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Shadow Map Binding"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let shadow_map_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shadow Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let depth_texture = Depth::make_depth_texture(&device, &config, "depth_texture");
        let objects: HashMap<String, Object> = HashMap::new();
        let object_register: BiHashMap<String, u32> = BiHashMap::new();
        let lights: HashMap<String, Light> = HashMap::new();
        let light_instance: Vec<LightInstance> = Vec::new();
        let light_buf = LightInstance::create_instance_buffer(&device, &light_instance);
        let light_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX
                    | wgpu::ShaderStages::FRAGMENT
                    | wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let sky_tuple: (
            base::material::CubeTexture,
            Vector3<f32>,
            [f32; 3],
            Irradiance,
        ) = sky.await.unwrap().unwrap();
        let sky = sky_tuple.0;
        let sun = Sun {
            key: None,
            direction: sky_tuple.1,
            color: Vector3::from(sky_tuple.2),
            distance: 1500.0,
        };
        let irradiance = sky_tuple.3;
        println!("Sun: {:?}", &sun);
        let sky_binding_layout = sky::create_sky_layout(&device);
        let sky_binding = sky::create_binding(&device, &sky_binding_layout, &sky);
        let env = Env {
            view: sky.view,
            sampler: sky.sampler,
        };
        let sky_pipeline: wgpu::RenderPipeline;
        {
            let mut builder = Pipeline::new(&device);
            builder.set_pixel_format(wgpu::TextureFormat::Rgba16Float);
            builder.add_bind_group_layout(&camera_binding_layout);
            builder.add_bind_group_layout(&sky_binding_layout);
            builder.set_shader_module("sky.wgsl", "vs_main", "fs_main");
            builder.set_depth_testing(false);
            builder.set_blending(wgpu::BlendState::REPLACE);
            sky_pipeline = builder.build_pipeline("Sky Render Pipeline");
        }
        let light_pipeline: wgpu::RenderPipeline;
        {
            let mut builder = Pipeline::new(&device);
            builder.add_vertex_buffer_layout(VertexModel::desc());
            builder.add_vertex_buffer_layout(LightInstance::desc());
            builder.set_shader_module("light.wgsl", "vs_main", "fs_main");
            builder.set_pixel_format(wgpu::TextureFormat::Rgba16Float);
            builder.add_bind_group_layout(&camera_binding_layout);
            builder.set_depth_testing(true);
            builder.set_blending(wgpu::BlendState::ALPHA_BLENDING);
            light_pipeline = builder.build_pipeline("Light Render Pipeline");
        }
        let render_pipeline: wgpu::RenderPipeline;
        {
            let mut builder = Pipeline::new(&device);
            builder.add_vertex_buffer_layout(<VertexModel as Vertex>::desc());
            builder.add_vertex_buffer_layout(object::RawInstance::desc());
            builder.set_shader_module("shader.wgsl", "vs_main", "fs_main");
            builder.set_pixel_format(wgpu::TextureFormat::Rgba16Float);
            builder.add_bind_group_layout(&material_binding_layout);
            builder.add_bind_group_layout(&camera_binding_layout);
            builder.add_bind_group_layout(&light_layout);
            builder.add_bind_group_layout(&shadow_map_binding_layout);
            builder.set_depth_testing(true);
            builder.set_blending(wgpu::BlendState::ALPHA_BLENDING);
            render_pipeline = builder.build_pipeline("Object Render Pipeline");
        }
        let hdr = pipeline::HdrPipeline::new(&device, &config, fx);
        let global_light_instances: Vec<LightInstance> = Vec::new();
        let mut physics_world = Physics::new();
        let chunking_system = ChunkSystem::new(500.0);
        let camera_handle = physics_world.create_dynamic_camera(
            RapVec3::new(camera.position.x, camera.position.y, camera.position.z),
            free_fly,
        );
        let render_order = RenderOrder {
            objects: Vec::<String>::new(),
            lights: Vec::<String>::new(),
            transparent_objects: Vec::<String>::new(),
            transparent_lights: Vec::<String>::new(),
        };
        let is_on = true;
        let is_on_flag: wgpu::Buffer;
        match is_on {
            true => {
                is_on_flag = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Ray Tracing Flag Buffer"),
                    contents: bytemuck::cast_slice(&[1]),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            }
            false => {
                is_on_flag = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Ray Tracing Flag Buffer"),
                    contents: bytemuck::cast_slice(&[0]),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                });
            }
        };
        let meta = GpuMeta {
            half_res: [2056, 1329],
            full_res: [4112, 2658],
        };
        let shadow = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Shadow Map"),
            size: wgpu::Extent3d {
                width: meta.half_res[0],
                height: meta.half_res[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let shadow_view = shadow.create_view(&wgpu::TextureViewDescriptor {
            ..Default::default()
        });
        let meta_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Metadata buffer"),
            contents: bytemuck::cast_slice(&[meta]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let upscaler = Upscaler::new(&device, meta);

        let ray_tracing = RayTracing {
            shadow_pipeline: None,
            is_on,
            is_on_flag,
            shadow,
            shadow_view,
            shadow_map_binding: None,
            shadow_map_binding_layout,
            shadow_map_sampler,
            chunking_system,
            binding0: None,
            binding1: None,
            binding2: None,
            binding3: None,
            layouts: None,
            meta,
            meta_buffer,
            upscaler,
        };
        let world = World {
            camera,
            camera_uniform,
            camera_buffer: camera_buff,
            camera_proj: projection,
            camera_bind_group,
            camera_controls: camera_controller,
            objects,
            object_register,
            lights,
            light_binding: None,
            light_buf,
            global_light_instances,
            sky_binding,
            physics_world,
            camera_handle: camera_handle.0,
            speed_multiplier: 1.0,
            sun,
        };
        Self {
            instance,
            surface,
            device,
            queue,
            config,
            size,
            window,
            render_pipeline,
            material_binding_layout,
            depth_texture,
            light_pipeline,
            hdr,
            sky_pipeline,
            world,
            render_order,
            env,
            debug_bindings: None,
            debug_pipeline: None,
            ray_tracing,
            irradiance,
        }
    }
    fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        let camera_pos = self.world.camera.position;
        let camera_pos = Vector3::new(camera_pos.x, camera_pos.y, camera_pos.z);
        let mut ordered_objects: Vec<(String, f32)> = self
            .world
            .objects
            .iter()
            .map(|(name, obj)| {
                let max_dist = obj
                    .instances
                    .iter()
                    .map(|inst| (inst.position - camera_pos).magnitude2())
                    .fold(0.0, f32::max);
                (name.clone(), max_dist)
            })
            .collect();
        ordered_objects.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        self.render_order.objects = ordered_objects.into_iter().map(|(name, _)| name).collect();
        self.render_order.transparent_objects = Vec::new();

        let mut ordered_lights: Vec<(String, f32)> = self
            .world
            .lights
            .iter()
            .map(|(name, light)| {
                let max_dist = light
                    .instances
                    .iter()
                    .map(|inst| (Vector3::from(inst.position) - camera_pos).magnitude2())
                    .fold(0.0, f32::max);
                (name.clone(), max_dist)
            })
            .collect();
        ordered_lights.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        self.render_order.lights = ordered_lights.into_iter().map(|(name, _)| name).collect();
        self.render_order.transparent_lights = Vec::new();

        //Shadow Compute

        if self.ray_tracing.is_on {
            let shadow_width: u32 = self.ray_tracing.meta.half_res[0];
            let shadow_height: u32 = self.ray_tracing.meta.half_res[1];
            let mut shadow_encoder =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Shadow compute"),
                    });
            {
                let mut compute_pass =
                    shadow_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("Shadow Compute"),
                        timestamp_writes: None,
                    });
                compute_pass.set_pipeline(&self.ray_tracing.shadow_pipeline.as_ref().unwrap());
                compute_pass.set_bind_group(0, &self.ray_tracing.binding0, &[]);
                compute_pass.set_bind_group(1, &self.ray_tracing.binding1, &[]);
                compute_pass.set_bind_group(2, &self.ray_tracing.binding2, &[]);
                compute_pass.set_bind_group(3, &self.ray_tracing.binding3, &[]);
                compute_pass.dispatch_workgroups(
                    (shadow_width + 7) / 8,
                    (shadow_height + 7) / 8,
                    1,
                );
            }
            self.device.poll(wgpu::Maintain::WaitForSubmissionIndex(
                self.queue.submit(Some(shadow_encoder.finish())),
            ));
        }

        //Upscale shadow map

        self.ray_tracing.upscaler.create_bindings(
            &self.device,
            &self.ray_tracing.shadow_view,
            &self.ray_tracing.shadow_map_sampler,
            &self.depth_texture.view,
            &self.depth_texture._sampler,
            &self.ray_tracing.meta_buffer,
        );
        self.ray_tracing
            .upscaler
            .dispatch(&self.device, &self.queue);

        //Render

        self.device.poll(wgpu::Maintain::WaitForSubmissionIndex(
            self.queue.submit([]),
        ));
        let drawable = self.surface.get_current_texture()?;
        let image_view_descriptor = wgpu::TextureViewDescriptor::default();
        let image_view = drawable.texture.create_view(&image_view_descriptor);
        let command_encoder_descriptor = wgpu::CommandEncoderDescriptor {
            label: Some("Command Encoder"),
        };
        let mut command_encoder = self
            .device
            .create_command_encoder(&command_encoder_descriptor);
        let colour_attachment = wgpu::RenderPassColorAttachment {
            view: &self.hdr.view_hdr(),
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color {
                    r: 1.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                }),
                store: wgpu::StoreOp::Store,
            },
        };
        let render_pass_descriptor = wgpu::RenderPassDescriptor {
            label: Some("Render Pass"),
            color_attachments: &[Some(colour_attachment)],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_texture.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
        };
        //render_pass

        {
            let mut render_pass = command_encoder.begin_render_pass(&render_pass_descriptor);
            render_pass.set_pipeline(&self.sky_pipeline);
            render_pass.set_bind_group(0, &self.world.camera_bind_group, &[]);
            render_pass.set_bind_group(1, &self.world.sky_binding, &[]);
            render_pass.draw(0..4, 0..1);
            use models::DrawModel;
            render_pass.set_pipeline(&self.render_pipeline);
            for i in &self.render_order.objects {
                let obj = match self.world.objects.get(i) {
                    Some(obj) => obj,
                    None => {
                        eprintln!("Object '{}' does not exist or cannot be found.", i);
                        return Err(wgpu::SurfaceError::Lost);
                    }
                };
                render_pass.draw_instances(
                    &obj,
                    0..obj.instances.len() as u32,
                    &self.world.camera_bind_group,
                    &self.world.light_binding.as_ref().unwrap(),
                    &self.ray_tracing.shadow_map_binding.as_ref().unwrap(),
                );
            }
            use models::DrawLight;
            render_pass.set_pipeline(&self.light_pipeline);
            for i in &self.render_order.lights {
                let light = match self.world.lights.get(i) {
                    Some(light) => light,
                    None => {
                        eprintln!("Light Object '{}' does not exist or cannot be found.", i);
                        return Err(wgpu::SurfaceError::Lost);
                    }
                };
                render_pass.draw_light_instances(
                    &light,
                    0..light.instances.len() as u32,
                    &self.world.camera_bind_group,
                );
            }
            //transparent
            //
            //
            for i in &self.render_order.transparent_lights {
                let light = match self.world.lights.get(i) {
                    Some(light) => light,
                    None => {
                        eprintln!("Light Object '{}' does not exist or cannot be found.", i);
                        return Err(wgpu::SurfaceError::Lost);
                    }
                };
                render_pass.draw_light_instances(
                    &light,
                    0..light.instances.len() as u32,
                    &self.world.camera_bind_group,
                );
            }
            render_pass.set_pipeline(&self.render_pipeline);
            for i in &self.render_order.transparent_objects {
                let obj = match self.world.objects.get(i) {
                    Some(obj) => obj,
                    None => {
                        eprintln!("Object '{}' does not exist or cannot be found.", i);
                        return Err(wgpu::SurfaceError::Lost);
                    }
                };
                render_pass.draw_instances(
                    &obj,
                    0..obj.instances.len() as u32,
                    &self.world.camera_bind_group,
                    &self.world.light_binding.as_ref().unwrap(),
                    &self.ray_tracing.shadow_map_binding.as_ref().unwrap(),
                );
            }
            if !self.ray_tracing.is_on {
                render_pass.set_pipeline(&self.debug_pipeline.as_ref().unwrap());
                render_pass.set_bind_group(0, self.debug_bindings.as_ref().unwrap(), &[]);
                render_pass.draw(0..6, 0..1);
            }
        }
        self.hdr.process_hdr(&mut command_encoder, &image_view);
        self.queue.submit(std::iter::once(command_encoder.finish()));
        drawable.present();
        Ok(())
    }
    fn resize(&mut self, new_size: (i32, i32)) {
        println!("{:#?}",new_size);
        if new_size.0 > 0 && new_size.1 > 0 {
            self.size = new_size;
            self.config.width = new_size.0 as u32;
            self.config.height = new_size.1 as u32;
            self.surface.configure(&self.device, &self.config);
            self.depth_texture =
                Depth::make_depth_texture(&self.device, &self.config, "depth_texture");
            self.world
                .camera_proj
                .resize(new_size.0 as u32, new_size.1 as u32);
            self.hdr
                .resize_hdr(&self.device, new_size.0 as u32, new_size.1 as u32);

            let fact = self.ray_tracing.upscaler.factor as i32;
            self.ray_tracing.meta.half_res =
                [(new_size.0 / fact) as u32, (new_size.1 / fact) as u32];
            self.ray_tracing.meta.full_res = [(new_size.0) as u32, (new_size.1) as u32];
            let shadow = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("Shadow Map"),
                size: wgpu::Extent3d {
                    width: self.ray_tracing.meta.half_res[0],
                    height: self.ray_tracing.meta.half_res[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let shadow_view = shadow.create_view(&wgpu::TextureViewDescriptor {
                ..Default::default()
            });
            let meta_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Metadata buffer"),
                    contents: bytemuck::cast_slice(&[self.ray_tracing.meta]),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });

            self.ray_tracing
                .upscaler
                .create_upscaled_texture(&self.device, self.ray_tracing.meta);

            self.ray_tracing.shadow = shadow;
            self.ray_tracing.shadow_view = shadow_view;
            self.ray_tracing.meta_buffer = meta_buffer;

            self.ray_tracing.shadow_map_binding = Some(ray_trace::create_shadow_map_binding(
                &self.device,
                &self.ray_tracing.shadow_map_binding_layout,
                &self.ray_tracing.upscaler.out_texture,
                &self.ray_tracing.upscaler.sampler,
                &self.ray_tracing.is_on_flag,
            ));
        }
    }

    fn update_surface(&mut self) {
        let target = unsafe { wgpu::SurfaceTargetUnsafe::from_window(&self.window) }.unwrap();
        self.surface = unsafe { self.instance.create_surface_unsafe(target) }.unwrap();
    }
    fn update(&mut self, counter: &mut FPS) {
        self.world
            .camera_controls
            .process_camera_events(&mut self.window);
        self.world
            .camera_controls
            .update_camera(&mut self.world.camera);
        //Physics:
        self.world.physics_world.update_physics(
            self.world.camera_handle,
            self.world.camera.velocity,
            counter.delta,
            &mut self.world.camera,
        );
        //println!("Test: {:?}", self.world.camera.position);
        //
        self.world
            .camera_uniform
            .update_view_proj(&self.world.camera, self.world.camera_proj);
        self.queue.write_buffer(
            &self.world.camera_buffer,
            0,
            bytemuck::cast_slice(&[self.world.camera_uniform]),
        );
        //light:
        let the_sun = &self.world.sun;
        let mut old_pos: [f32; 3] = [0.0, 0.0, 0.0];
        let sun_pos = self.world.camera.position.to_vec() + the_sun.direction * the_sun.distance;
        for i in 0..self.world.lights.get("sun_0").unwrap().instances.len() {
            old_pos = self.world.lights.get("sun_0").unwrap().instances[i].position;
            self.world.lights.get_mut("sun_0").unwrap().instances[i].position = sun_pos.into();
            //println!("LightPosition: {:?}", self.lights[1].instances[i].position);
        }
        for light in &mut self.world.global_light_instances {
            if light.position == old_pos {
                light.position = sun_pos.into();
            }
        }
        let instance_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Instance Buffer"),
                contents: cast_slice(&self.world.lights.get("sun_0").unwrap().instances),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            });
        self.world.lights.get_mut("sun_0").unwrap().instance_buffer = instance_buffer;
        //Dynamic Lights:
        if !self.world.global_light_instances.is_empty() {
            let light_buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Dynamic Light Instance Buffer"),
                    contents: cast_slice(&self.world.global_light_instances),
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
                });
            let binding = LightInstance::create_binding(&self.device, &light_buffer);
            self.world.light_binding = Some(binding.1);
        }
        //Update Object Movement:
        //Vec<((key), position, rotation)>
        let assign_chunks: Vec<(u32, u32, Vector3<f32>, Quaternion<f32>, bool)> = self
            .world
            .objects
            .par_iter_mut()
            .flat_map(|(key, obj)| {
                let mut gathered_inst: Vec<(u32, u32, Vector3<f32>, Quaternion<f32>, bool)> =
                    Vec::new();
                let mut obj_found = true;
                let obj_id = if let Some(name_id) = self.world.object_register.get_by_left(key) {
                    *name_id
                } else {
                    obj_found = false;
                    0
                };

                for (id, inst) in obj.instances.iter_mut().enumerate() {
                    if let Some(body) = self.world.physics_world.rigid_bodies.get(inst.body_handle)
                    {
                        let pos = body.translation();
                        let q = body.rotation().quaternion();
                        let new_rot = Quaternion::new(q.w, q.i, q.j, q.k);
                        let new_pos = Vector3::new(pos.x, pos.y, pos.z);

                        let moved = (new_pos - inst.last_position).magnitude() > 1e-6;
                        let rot_diff = 1.0 - inst.last_rotation.dot(new_rot).abs();
                        let rotated = rot_diff > 1e-6;

                        inst.position = new_pos;
                        inst.rotation = new_rot;

                        if moved || rotated {
                            inst.last_position = new_pos;
                            inst.last_rotation = new_rot;
                            if obj_found {
                                gathered_inst.push((obj_id, id as u32, new_pos, new_rot, rotated));
                            }
                        }
                    }
                }
                gathered_inst
            })
            .collect();
        let mut rebuild_bvh: HashSet<u32> = HashSet::new();
        for (obj_id, inst_idx, position, rotation, rotated) in &assign_chunks {
            let key = (*obj_id, *inst_idx);
            if let Some(obj_name) = self.world.object_register.get_by_right(obj_id) {
                if let Some(obj) = self.world.objects.get(obj_name) {
                    self.ray_tracing
                        .chunking_system
                        .update_instance(obj, *position, *rotation, &key);
                    if *rotated {
                        rebuild_bvh.insert(*obj_id);
                    }
                }
            }
        }
        for obj_id in rebuild_bvh {
            if let Some(obj_name) = self.world.object_register.get_by_right(&obj_id) {
                if let Some(obj) = self.world.objects.get(obj_name) {
                    let _ = BvhNode::build_bvh_for_obj(
                        &mut self.ray_tracing.chunking_system,
                        obj_id,
                        obj,
                    );
                }
            }
        }

        for (_name, obj) in self.world.objects.iter_mut() {
            let instance_data: Vec<object::RawInstance> = obj
                .instances
                .iter()
                .map(object::ObjectInstance::raw)
                .collect();
            self.queue
                .write_buffer(&obj.instance_buffer, 0, cast_slice(&instance_data));
        }

        //f32 coord check
        let camera_pos = self.world.camera.position.to_vec();
        let removable: Vec<String> = self
            .world
            .objects
            .iter()
            .filter_map(|(key, object)| {
                if object
                    .instances
                    .iter()
                    .any(|inst| (inst.position - camera_pos).magnitude() > 2500.0)
                {
                    Some(key.clone())
                } else {
                    None
                }
            })
            .collect();
        for key in removable {
            if let Some(obj) = self.world.objects.get(&key) {
                for inst in obj.instances.iter() {
                    self.world.physics_world.rigid_bodies.remove(
                        inst.body_handle,
                        &mut self.world.physics_world.islands,
                        &mut self.world.physics_world.colliders,
                        &mut self.world.physics_world.impulse_joints,
                        &mut self.world.physics_world.multi_joints,
                        true,
                    );
                }
            }
            self.world.objects.remove(&key);
        }

        //FPS:
        if Instant::now().duration_since(counter.last) >= Duration::from_secs(1) {
            counter.fps = counter.frames;
            if counter.fps <= 29 && self.ray_tracing.upscaler.factor != 2 {
                self.ray_tracing.upscaler.factor = 2;
                self.resize(self.window.get_size());
                println!("\nShadow map factor set to 50%\n")
            }/* else {
                if counter.fps >= 20 && self.ray_tracing.upscaler.factor != 1 {
                    self.ray_tracing.upscaler.factor = 1;
                    self.resize(self.window.get_size());
                    println!("\nShadow map factor set to 100%\n")
                }
            }*/
            println!(
                "FPS: {}, delta: {}, delay time: {}",
                counter.fps,
                counter.delta,
                counter.delay.as_secs_f32()
            );
            counter.frames = 0;
            counter.last = Instant::now();
        }

        //ray tracing
        let (_chunks_used, instance_register, mut instances_used) = {
            self.ray_tracing.chunking_system.construct_chunk_instances(
                &self.world.camera.position.to_vec(),
                &self.world.camera_proj.calc_matrix(),
            )
        };

        let chunks: Vec<Chunk> = {
            self.ray_tracing
                .chunking_system
                .chunks
                .iter()
                .map(|(chunk, _inst)| *chunk)
                .collect()
        };
        let chunks: [Chunk; 25] = chunks
            .to_owned()
            .try_into()
            .expect("Chunks have been flooded");

        let (bvh_nodes, tris) = self
            .ray_tracing
            .chunking_system
            .collect_bvh(&mut instances_used);

        for (key, inst_vec) in instances_used.iter_mut() {
            if let Some(inst_src) = self.ray_tracing.chunking_system.instances.get(key) {
                inst_vec.aabb.bvh_offset = inst_src.aabb.bvh_offset;
                inst_vec.aabb.tri_offset = inst_src.aabb.tri_offset;
                inst_vec.aabb.root_bvh = inst_src.aabb.root_bvh;
            }
        }

        let instances: Vec<GpuInstance> = instances_used.iter().map(|(_, inst)| *inst).collect();

        let buffers: [wgpu::Buffer; 5] = ray_trace::update_buffers(
            &self.device,
            &tris,
            &chunks,
            &instance_register,
            &instances,
            &bvh_nodes,
        );

        let shadow_bindings = ray_trace::create_shadow_bindings(
            &self
                .ray_tracing
                .layouts
                .as_ref()
                .expect("Shadow map layouts have not been found"),
            &self.device,
            &self.world.camera_buffer,
            &buffers[0],
            &buffers[1],
            &buffers[2],
            &self.ray_tracing.shadow_view,
            &self.ray_tracing.meta_buffer,
            &buffers[3],
            &self.world.light_buf,
            &buffers[4],
        );

        self.ray_tracing.binding0 = Some(shadow_bindings[0].to_owned());
        self.ray_tracing.binding1 = Some(shadow_bindings[1].to_owned());
        self.ray_tracing.binding2 = Some(shadow_bindings[2].to_owned());
        self.ray_tracing.binding3 = Some(shadow_bindings[3].to_owned());
        let debug_binding = ray_trace::create_display_binding(
            &self.device,
            &self.ray_tracing.shadow,
            &self.ray_tracing.shadow_map_sampler,
        );
        self.debug_bindings = Some(debug_binding.1);
    }

    fn add_obj(&mut self, obj_file: &str, folder: &str, obj_meta: ObjMeta) {
        let model = models::Model::load_model(
            obj_file,
            folder,
            &self.device,
            &self.queue,
            &self.material_binding_layout,
            false,
            &self.env,
            &self.irradiance,
        )
        .map_err(|e| anyhow::anyhow!("Failed to load model: {}", e))
        .unwrap();
        let meta = &model._meta.clone();
        let mut instances = Vec::new();
        if obj_meta.position.len() == 1 {
            let position = obj_meta.position[0];
            let displacement: Vector3<f32> = Vector3::new(
                obj_meta.instances_per_row as f32 * obj_meta.spacing * 0.5,
                0.0,
                obj_meta.instances_per_row as f32 * obj_meta.spacing * 0.5,
            );
            let physics_world = &mut self.world.physics_world;
            if obj_meta.instances_per_row != 1 {
                instances = Vec::new();
                for z in 0..obj_meta.instances_per_row {
                    for x in 0..obj_meta.instances_per_row {
                        let instance_position = Vector3 {
                            x: (position.x + x as f32) * obj_meta.spacing,
                            y: position.y,
                            z: (position.z + z as f32) * obj_meta.spacing,
                        } - displacement;
                        let mut instance_rotation = obj_meta.rotation;
                        if obj_meta.auto_rotate {
                            let mut rng = rng();
                            let choices = [Deg(90.0), Deg(180.0), Deg(-90.0)];
                            let angle = choices[rng.random_range(0..choices.len())];
                            instance_rotation =
                                Quaternion::from_axis_angle(Vector3::unit_y(), angle);
                        }
                        let (body_handle, _) = physics_world.create_object(
                            RapVec3::new(
                                instance_position.x,
                                instance_position.y,
                                instance_position.z,
                            ),
                            instance_rotation,
                            meta,
                            &obj_meta.collider_type,
                            obj_meta.dynamic,
                            obj_meta.friction,
                            obj_meta.mass,
                        );
                        instances.push(ObjectInstance {
                            position: instance_position,
                            rotation: instance_rotation,
                            body_handle,
                            last_position: instance_position,
                            last_rotation: instance_rotation,
                        });
                    }
                }
            } else {
                let (body_handle, _) = self.world.physics_world.create_object(
                    RapVec3::new(position.x, position.y, position.z),
                    obj_meta.rotation,
                    meta,
                    &obj_meta.collider_type,
                    obj_meta.dynamic,
                    obj_meta.friction,
                    obj_meta.mass,
                );
                instances.push(ObjectInstance {
                    position,
                    rotation: obj_meta.rotation,
                    body_handle,
                    last_position: position,
                    last_rotation: obj_meta.rotation,
                });
            }
        } else {
            for i in obj_meta.position {
                let (body_handle, _) = self.world.physics_world.create_object(
                    RapVec3::new(i.x, i.y, i.z),
                    obj_meta.rotation,
                    meta,
                    &obj_meta.collider_type,
                    obj_meta.dynamic,
                    obj_meta.friction,
                    obj_meta.mass,
                );
                instances.push(ObjectInstance {
                    position: i,
                    rotation: obj_meta.rotation,
                    body_handle,
                    last_position: i,
                    last_rotation: obj_meta.rotation,
                });
            }
        }
        let instance_data = instances
            .iter()
            .map(ObjectInstance::raw)
            .collect::<Vec<_>>();
        let instance_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Instance Buffer"),
                contents: cast_slice(&instance_data),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            });
        let obj = object::Object {
            model,
            instances,
            instance_buffer,
        };
        let obj_len = self.world.objects.len();
        let id = format!("{}_{}", obj_meta.name, obj_len);
        println!("Object '{}' has been created!", id);
        self.world
            .object_register
            .insert(id.clone(), obj_len as u32);
        //chunking
        self.ray_tracing
            .chunking_system
            .add_obj(&obj, (self.world.objects.len()) as u32);

        self.world.objects.insert(id.clone(), obj);

        let err_str = format!("Object '{}' not added properly", id);
        let obj = self.world.objects.get(&id).expect(&err_str);
        let obj_id = (self.world.objects.len() as u32) - 1;
        let _ = BvhNode::build_bvh_for_obj(&mut self.ray_tracing.chunking_system, obj_id, obj);
    }
    fn add_light(&mut self, obj_file: &str, folder: &str, light_meta: LightMeta) {
        let model = &models::Model::load_model(
            obj_file,
            folder,
            &self.device,
            &self.queue,
            &self.material_binding_layout,
            true,
            &self.env,
            &self.irradiance,
        )
        .map_err(|e| anyhow::anyhow!("Failed to load model {:?}: {}", obj_file, e))
        .unwrap()
        .meshes[0];
        let mut instances: Vec<LightInstance> = Vec::new();
        if light_meta.position.len() == 1 {
            let position = light_meta.position[0];
            if light_meta.instances_per_row != 1 {
                let displacement: Vector3<f32> = Vector3::new(
                    light_meta.instances_per_row as f32 * light_meta.spacing * 0.5,
                    0.0,
                    light_meta.instances_per_row as f32 * light_meta.spacing * 0.5,
                );
                instances = (0..light_meta.instances_per_row)
                    .flat_map(|z| {
                        (0..light_meta.instances_per_row).map({
                            let value = light_meta.color.clone();
                            move |x| {
                                let instance_position = Vector3 {
                                    x: (position.x + x as f32) * light_meta.spacing,
                                    y: position.y,
                                    z: (position.z + z as f32) * light_meta.spacing,
                                } - displacement;
                                LightInstance {
                                    position: instance_position.into(),
                                    transparency: light_meta.transparency,
                                    color: value[0].into(),
                                    strength: light_meta.strength,
                                }
                            }
                        })
                    })
                    .collect::<Vec<_>>();
            } else {
                instances.push(LightInstance {
                    position: position.into(),
                    transparency: light_meta.transparency,
                    color: light_meta.color[0].into(),
                    strength: light_meta.strength,
                });
            }
        } else {
            let mut i_color = light_meta.color[0];
            let mut color_count = 0;
            for i in light_meta.position {
                if (color_count + 1) <= light_meta.color.len() {
                    i_color = light_meta.color[color_count];
                }
                instances.push(LightInstance {
                    position: i.into(),
                    transparency: light_meta.transparency,
                    color: i_color.into(),
                    strength: light_meta.strength,
                });
                color_count += 1;
            }
        }
        let instance_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Instance Buffer"),
                contents: cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            });
        let light = Light {
            _name: folder.to_string(),
            vertex_buffer: model.vertex_buffer.to_owned(),
            index_buffer: model.index_buffer.to_owned(),
            instances,
            instance_buffer,
            elements_count: model.elements_count,
        };
        self.world.global_light_instances.extend(&light.instances);
        let light_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Instance Buffer"),
                contents: cast_slice(&self.world.global_light_instances),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            });
        self.world.light_buf = light_buffer.clone();
        let binding = LightInstance::create_binding(&self.device, &light_buffer);
        self.world.light_binding = Some(binding.1);
        let id = format!("{}_{}", light_meta.name, self.world.lights.len());
        println!("Light object '{}' has been created!", id);
        self.world.lights.insert(id, light);
    }

    fn create_dummy_light(&mut self, obj_file: &str, folder: &str) {
        let model = &models::Model::load_model(
            obj_file,
            folder,
            &self.device,
            &self.queue,
            &self.material_binding_layout,
            true,
            &self.env,
            &self.irradiance,
        )
        .map_err(|e| anyhow::anyhow!("Failed to load model {:?}: {}", obj_file, e))
        .unwrap()
        .meshes[0];
        let mut instances: Vec<LightInstance> = Vec::new();
        instances.push(LightInstance {
            position: [0.0, 0.0, 0.0],
            transparency: 0.0,
            color: [0.0, 0.0, 0.0],
            strength: 0.0,
        });
        let instance_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Instance Buffer"),
                contents: cast_slice(&instances),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            });
        let light = Light {
            _name: folder.to_string(),
            vertex_buffer: model.vertex_buffer.to_owned(),
            index_buffer: model.index_buffer.to_owned(),
            instances,
            instance_buffer,
            elements_count: model.elements_count,
        };
        self.world.global_light_instances.extend(&light.instances);
        let light_buffer = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Instance Buffer"),
                contents: cast_slice(&self.world.global_light_instances),
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::STORAGE,
            });
        self.world.light_buf = light_buffer.clone();
        let binding = LightInstance::create_binding(&self.device, &light_buffer);
        self.world.light_binding = Some(binding.1);
    }
    pub fn load_world(&mut self) {
        let the_sun = &self.world.sun;
        let sun_pos = self.world.camera.position.to_vec() + the_sun.direction * the_sun.distance;

        self.add_light(
            "cube.glb",
            "cube",
            LightMeta {
                name: "sun".to_string(),
                instances_per_row: 1,
                spacing: 0.0,
                position: vec![sun_pos],
                color: vec![the_sun.color],
                strength: -1.0,
                transparency: 0.0,
            },
        );
        self.add_obj(
            "floor.glb",
            "floor",
            ObjMeta {
                name: "floor".to_string(),
                instances_per_row: 1,
                spacing: 0.0,
                auto_rotate: false,
                position: vec![Vector3::new(0.0, 0.0, 0.0)],
                rotation: Quaternion::new(1.0, 0.0, 0.0, 0.0),
                collider_type: ColliderType::ConvexHull,
                dynamic: false,
                friction: 0.2,
                mass: 0.0,
            },
        );


        self.add_obj(
    "500k.glb",
        "models",
            ObjMeta {
                name: "500k".to_string(),
                instances_per_row: 1,
                spacing: 2.5,
                auto_rotate: false,
                position: vec![Vector3::new(2.0, 3.0, 5.0)],
                rotation: Quaternion::new(1.0, 0.0, 0.0, 0.0),
                collider_type: ColliderType::Cuboid,
                dynamic: false,
                friction: 0.2,
                mass: 0.0,
            },
        );

        if self.world.light_binding.is_none() {
            self.create_dummy_light("cube.glb", "cube");
        }

        //Compute Pipeline
        let shadow_layouts = ray_trace::create_shadow_layouts(&self.device);
        let pipeline_layouts: [&wgpu::BindGroupLayout; 4] = [
            &shadow_layouts[0],
            &shadow_layouts[1],
            &shadow_layouts[2],
            &shadow_layouts[3],
        ];

        let shadow_pipeline =
            ray_trace::create_compute_shadow_pipeline(&self.device, &pipeline_layouts);
        self.ray_tracing.shadow_pipeline = Some(shadow_pipeline);

        let (_chunks_used, instance_register, mut instances_used) = {
            self.ray_tracing.chunking_system.construct_chunk_instances(
                &self.world.camera.position.to_vec(),
                &self.world.camera_proj.calc_matrix(),
            )
        };

        let instances_used = &mut instances_used;

        let instances: Vec<GpuInstance> = instances_used.iter().map(|(_, inst)| *inst).collect();

        let chunks: Vec<Chunk> = {
            self.ray_tracing
                .chunking_system
                .chunks
                .iter()
                .map(|(chunk, _inst)| *chunk)
                .collect()
        };
        let chunks: [Chunk; 25] = chunks
            .to_owned()
            .try_into()
            .expect("Chunks have been flooded");

        let (bvh_nodes, tris) = self.ray_tracing.chunking_system.collect_bvh(instances_used);

        let buffers: [wgpu::Buffer; 5] = ray_trace::update_buffers(
            &self.device,
            &tris,
            &chunks,
            &instance_register,
            &instances,
            &bvh_nodes,
        );

        let shadow_bindings = ray_trace::create_shadow_bindings(
            &shadow_layouts,
            &self.device,
            &self.world.camera_buffer,
            &buffers[0],
            &buffers[1],
            &buffers[2],
            &self.ray_tracing.shadow_view,
            &self.ray_tracing.meta_buffer,
            &buffers[3],
            &self.world.light_buf,
            &buffers[4],
        );

        self.ray_tracing.binding0 = Some(shadow_bindings[0].to_owned());
        self.ray_tracing.binding1 = Some(shadow_bindings[1].to_owned());
        self.ray_tracing.binding2 = Some(shadow_bindings[2].to_owned());
        self.ray_tracing.binding3 = Some(shadow_bindings[3].to_owned());

        self.ray_tracing.layouts = Some(shadow_layouts.to_owned());

        //Debug
        let (debug_layout, debug_binding) = ray_trace::create_display_binding(
            &self.device,
            &self.ray_tracing.shadow,
            &self.ray_tracing.shadow_map_sampler,
        );
        let debug_pipeline = ray_trace::create_debug_pipeline(&self.device, &debug_layout);
        self.debug_bindings = Some(debug_binding);
        self.debug_pipeline = Some(debug_pipeline);
        self.ray_tracing.shadow_map_binding = Some(ray_trace::create_shadow_map_binding(
            &self.device,
            &self.ray_tracing.shadow_map_binding_layout,
            &self.ray_tracing.shadow,
            &self.ray_tracing.shadow_map_sampler,
            &self.ray_tracing.is_on_flag,
        ));
    }
}
fn print_key_binds() {
    println!("");
    println!("Key Binds:");
    println!("Tab: Change cursor visibility");
    println!("WASD: Movement");
    println!("");
    println!("1: Create cube below camera");
    println!("2: Create light at camera");
    println!("");
    println!("8: Lower FOV");
    println!("9: Increase FOV");
    println!("0: Reset FOV");
    println!("");
    println!("-: Slow down game time");
    println!("=: Quicken game time");
    println!("");
    println!("Escape: Quit");
    println!("f: Toggle Free-Fly");
    println!("r: Toggle Ray Tracing");
    println!("");
}
#[derive(Clone, Copy)]
struct FPS {
    frames: u32,
    last: Instant,
    fps: u32,
    delta: f32,
    delay: Duration,
    desired_delay: Duration,
}
#[tokio::main]
async fn main() {
    let target_fps: u32 = 60;

    const FREE_FLY: bool = true;

    let mut glfw = glfw::init(fail_on_errors!()).unwrap();
    let (mut window, events) = glfw
        .create_window(4112, 2658, "Ray Tracing", glfw::WindowMode::Windowed)
        .unwrap();
    window.set_key_polling(true);
    window.set_framebuffer_size_polling(true);
    print_key_binds();
    let mut state = State::new(&mut window, FREE_FLY).await;

    let mut final_pos: String = String::new();
    let mut final_lights = String::new();
    state.window.set_cursor_mode(glfw::CursorMode::Disabled);
    state.load_world();
    let mut count = FPS {
        frames: 0,
        last: Instant::now(),
        fps: 0,
        delta: 1000.0 / (target_fps as f32),
        delay: Duration::from_secs_f32(1.0 / (target_fps as f32)),
        desired_delay: Duration::from_secs_f32(1.0 / (target_fps as f32)),
    };
    let mut last_option_click = Instant::now();

    state.resize(state.window.get_size());

    state.window.make_current();

    while !state.window.should_close() {
        let now = Instant::now();
        glfw.poll_events();
        for (_, event) in glfw::flush_messages(&events) {
            match event {
                WindowEvent::Key(Key::Tab, _, Action::Press, _) => {
                    match state.window.get_cursor_mode() {
                        glfw::CursorMode::Normal => {
                            state.window.set_cursor_mode(glfw::CursorMode::Disabled)
                        }
                        _ => state.window.set_cursor_mode(glfw::CursorMode::Normal),
                    }
                }
                WindowEvent::Key(key, _, _, _) => match key {
                    Key::Num8 => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(400)
                        {
                            state.world.camera_proj.fov -= 5.0;
                            if state.world.camera_proj.fov <= 0.0 {
                                state.world.camera_proj.fov += 5.0;
                            }
                            println!("Current FOV: {}", state.world.camera_proj.fov);
                            last_option_click = Instant::now();
                        }
                    }
                    Key::Num9 => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(400)
                        {
                            state.world.camera_proj.fov += 5.0;
                            if state.world.camera_proj.fov >= 180.0 {
                                state.world.camera_proj.fov -= 5.0;
                            }
                            println!("Current FOV: {}", state.world.camera_proj.fov);
                            last_option_click = Instant::now();
                        }
                    }
                    Key::Num0 => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(400)
                        {
                            state.world.camera_proj.fov = 90.0;
                            last_option_click = Instant::now();
                        }
                    }
                    Key::Num1 => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(400)
                        {
                            state.add_obj(
                                "cube.glb",
                                "cube",
                                ObjMeta {
                                    name: "extra_cube".to_string(),
                                    instances_per_row: 1,
                                    spacing: 0.0,
                                    auto_rotate: false,
                                    position: vec![Vector3::new(
                                        state.world.camera.position.x,
                                        state.world.camera.position.y - 2.0,
                                        state.world.camera.position.z,
                                    )],
                                    rotation: Quaternion::new(1.0, 0.0, 0.0, 0.0),
                                    collider_type: ColliderType::ConvexHull,
                                    dynamic: false,
                                    friction: 0.5,
                                    mass: 80.0,
                                },
                            );
                            let position = format!(
                                "Vector3::new(
                                    {},
                                    {},
                                    {},
                                ),",
                                state.world.camera.position.x,
                                state.world.camera.position.y - 5.0,
                                state.world.camera.position.z
                            );
                            final_pos += &position;
                            last_option_click = Instant::now();
                        }
                    }
                    Key::Num2 => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(400)
                        {
                            state.add_light(
                                "cube.glb",
                                "cube",
                                LightMeta {
                                    name: "Extra_light".to_string(),
                                    instances_per_row: 1,
                                    spacing: 0.0,
                                    position: vec![Vector3::new(
                                        state.world.camera.position.x,
                                        state.world.camera.position.y,
                                        state.world.camera.position.z,
                                    )],
                                    color: vec![Vector3::new(1.0,1.0,1.0)],
                                    strength: 100.0,
                                    transparency: 0.0,
                                },
                            );
                            let position = format!(
                                "Vector3::new(
                                    {},
                                    {},
                                    {},
                                ),",
                                state.world.camera.position.x,
                                state.world.camera.position.y,
                                state.world.camera.position.z
                            );
                            final_lights += &position;
                            last_option_click = Instant::now();
                        }
                    }
                    Key::Minus => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(400)
                        {
                            state.world.speed_multiplier -= 0.5;
                            if state.world.speed_multiplier < 0.0 {
                                state.world.speed_multiplier = 0.0
                            }
                            println!("Game speed: {}", state.world.speed_multiplier);
                            last_option_click = Instant::now();
                        }
                    }
                    Key::Equal => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(400)
                        {
                            state.world.speed_multiplier += 0.5;
                            println!("Game speed: {}", state.world.speed_multiplier);
                            last_option_click = Instant::now();
                        }
                    }
                    Key::Escape => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(300)
                        {
                            println!("Cube positions: {}", final_pos);
                            println!("Light positions: {}", final_lights);
                            state.window.set_should_close(true);
                            last_option_click = Instant::now();
                        }
                    }
                    Key::F => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(300)
                        {
                            if state.world.camera.free_fly {
                                let camera = &mut state.world.camera;
                                camera.free_fly = false;
                                state
                                    .world
                                    .physics_world
                                    .rigid_bodies
                                    .get_mut(state.world.camera_handle)
                                    .unwrap()
                                    .set_gravity_scale(0.0, true);
                            } else {
                                state.world.camera.free_fly = true;
                                state
                                    .world
                                    .physics_world
                                    .rigid_bodies
                                    .get_mut(state.world.camera_handle)
                                    .unwrap()
                                    .set_gravity_scale(3.0, true);
                            }
                            last_option_click = Instant::now();
                        }
                    }
                    Key::R => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(500)
                        {
                            let is_on_flag: wgpu::Buffer;
                            if state.ray_tracing.is_on {
                                state.ray_tracing.is_on = false;
                                is_on_flag = state.device.create_buffer_init(
                                    &wgpu::util::BufferInitDescriptor {
                                        label: Some("Ray Tracing Flag Buffer"),
                                        contents: bytemuck::cast_slice(&[0]),
                                        usage: wgpu::BufferUsages::UNIFORM
                                            | wgpu::BufferUsages::COPY_DST,
                                    },
                                );
                            } else {
                                state.ray_tracing.is_on = true;
                                is_on_flag = state.device.create_buffer_init(
                                    &wgpu::util::BufferInitDescriptor {
                                        label: Some("Ray Tracing Flag Buffer"),
                                        contents: bytemuck::cast_slice(&[1]),
                                        usage: wgpu::BufferUsages::UNIFORM
                                            | wgpu::BufferUsages::COPY_DST,
                                    },
                                );
                            }
                            state.ray_tracing.is_on_flag = is_on_flag;
                            state.ray_tracing.shadow_map_binding =
                                Some(ray_trace::create_shadow_map_binding(
                                    &state.device,
                                    &state.ray_tracing.shadow_map_binding_layout,
                                    &state.ray_tracing.shadow,
                                    &state.ray_tracing.shadow_map_sampler,
                                    &state.ray_tracing.is_on_flag,
                                ));
                            last_option_click = Instant::now();
                        }
                    }
                    _ => {}
                },
                glfw::WindowEvent::FramebufferSize(width, height) => {
                    state.update_surface();
                    state.resize((width, height));
                }

                _ => {}
            }
        }
        state.update(&mut count);
        if state.world.camera.position.y < -20.0 {
            println!("Cube positions: {}", final_pos);
            println!("You DIED!");
            state.window.set_should_close(true);
        }
        match state.render() {
            Ok(_) => {}
            Err(wgpu::SurfaceError::Lost) => state.update_surface(),
            Err(e) => eprintln!("{:?}", e),
        }
        state.window.swap_buffers();

        let elapsed = now.elapsed();
        if elapsed < count.desired_delay {
            count.delay = count.desired_delay - elapsed;
            thread::sleep(count.delay);
        } else {
            count.delay = Duration::from_secs(0);
        }
        count.delta = (now.elapsed().as_secs_f32()) * state.world.speed_multiplier;
        count.frames += 1;
    }
}
