use base::{
    bind_group_layout,
    material::{Depth, HdrLoader},
    pipeline::{self, Pipeline},
};
use bytemuck::{self, bytes_of, cast_slice};
use egui::TextureId;
use egui_wgpu::ScreenDescriptor;
use glfw::{fail_on_errors, Action, Context, Key, Window, WindowEvent};
use rand::{rng, Rng};
use rapier3d::{na::Vector3 as RapVec3, prelude::RigidBodyHandle};
use rayon::prelude::*;
use shaders::{
    light::{Light, LightInstance},
    ray_trace::{self, BvhNode, GpuInstance, GpuSdfPrimitive, SdfCompositor},
    sky,
};
use std::{
    collections::{HashMap, HashSet},
    thread,
    time::{Duration, Instant},
};
use arboard::Clipboard;
use tokio::{self};
use wgpu::{self, util::DeviceExt};
mod base;
mod model;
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
    chunks::Chunk,
    physics::Physics,
};

use crate::{
    base::{
        material::{CubeTexture, Material},
        pipeline::ColourGrading,
    },
    shaders::{
        mipgen::Irradiance,
        ray_trace::{DepthScene, RayTracing},
        reflections::Probe,
        upscale::Upscaler,
    },
};

pub enum ColliderType {
    ConvexHull,
    TriMesh,
    Cuboid,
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
#[repr(C, align(16))]
#[derive(Clone, Debug, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GraphicsSettings {
    // 0: Disabled, 1: Low, 2: Medium, 3: High
    shadows: u32,
    reflections: u32,
    upscale: u32,
    reflection_pass: u32,
}
struct MarchStep {
    pos: [f32; 3],
    sdf_val: f32,
    t: f32,
}

struct MarchDebugResult {
    steps: Vec<MarchStep>,
    hit: bool,
    hit_prim_idx: Option<usize>,
    ray_origin: [f32; 3],
    ray_dir: [f32; 3],
    t_final: f32,
    cpu_us: u64,
    step_count: u32,
}

struct Gui {
    context: egui::Context,
    state: egui::RawInput,
    renderer: egui_wgpu::Renderer,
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
    spin_speed: f32,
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
    debug_bindings: Option<wgpu::BindGroup>,
    debug_pipeline: Option<wgpu::RenderPipeline>,
    ray_tracing: RayTracing,
    sdf_compositor: SdfCompositor,
    sdf_primitives: Vec<GpuSdfPrimitive>,
    sdf_shader_source: String,
    sdf_sel: (usize, usize),
    graphics: GraphicsSettings,
    reflections: Probe,
    sky: CubeTexture,
    fps: u32,
    start_time: Instant,
    max_march_steps: u32,
    current_segs: [[f32; 4]; 72],
    debug_composite_buf: Option<wgpu::Buffer>,
    march_debug: Option<MarchDebugResult>,
    global_texture_register: HashMap<String, usize>,
    global_texture_pool: Vec<Material>,
}

impl<'a> State<'a> {
    async fn new(
        window: &'a mut Window,
        free_fly: bool,
        settings: GraphicsSettings,
        world_size: f32,
    ) -> Self {
        let size = window.get_framebuffer_size();
        let instance_descriptor = wgpu::InstanceDescriptor {
            // backends: wgpu::Backends::all(),
            // flags: wgpu::InstanceFlags::VALIDATION,
            backends: wgpu::Backends::METAL,
            flags: wgpu::InstanceFlags::empty(),
            ..Default::default()
        };
        let instance = wgpu::Instance::new(&instance_descriptor);
        let target = unsafe { wgpu::SurfaceTargetUnsafe::from_window(&window) }.unwrap();
        let surface = unsafe { instance.create_surface_unsafe(target) }.unwrap();
        let adapter_descripter = wgpu::RequestAdapterOptionsBase {
            // power_preference: wgpu::PowerPreference::default(),
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        };
        let adapter = instance.request_adapter(&adapter_descripter).await.unwrap();
        let info = adapter.get_info();
        println!("GPU: {} ({:?})", info.name, info.backend);
        let mut adapter_limits = wgpu::Limits::default();
        adapter_limits.max_buffer_size = adapter.limits().max_buffer_size;
        adapter_limits.max_bind_groups = 5;
        // adapter_limits.max_binding_array_elements_per_shader_stage = 128;
        let max_binding_array = adapter.limits().max_binding_array_elements_per_shader_stage;
        println!("max_binding_array_elements_per_shader_stage: {}", max_binding_array);
        adapter_limits.max_binding_array_elements_per_shader_stage = max_binding_array;

        let device_desciptor = wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TEXTURE_BINDING_ARRAY
                | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
                | wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING,
            required_limits: adapter_limits,
            label: Some("Device"),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        };
        let (device, queue) = adapter.request_device(&device_desciptor).await.unwrap();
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
        println!("{:#?}", surface_compatibilities.present_modes[0]);
        surface.configure(&device, &config);
        println!("Creating Sky");

        let loader = HdrLoader::new(&device);

        let fx = ColourGrading {
            exposure: 1.1,
            contrast: 1.0,
            saturation: 1.1,
            tint: 0.0,
            temp: 0.3,
            viginette: 0.1,
            _pad0: 0.0,
            _pad1: 1.0,
        };
        let sky_file = "sunset.hdr";

        let sky = tokio::task::spawn_blocking({
            let device = device.clone();
            let queue = queue.clone();
            move || {
                loader.from_equirectangular_img(&device, &queue, sky_file, "sky", 512, Some("Sky")) // changed from 4096 to 512
            }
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
            position: Point3::new(5.0, 2.0, 5.0),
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

        let reflections = Probe::new(&device, irradiance, &camera_buff, &config, &settings, &sky);

        let ray_tracing = RayTracing::new(
            &device,
            &settings,
            world_size,
            sky.clone(),
            &reflections.binding_layout,
            &config,
        );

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
            builder.add_bind_group_layout(&light_layout);
            builder.add_bind_group_layout(&ray_tracing.shadow_map_binding_layout);
            builder.add_bind_group_layout(&reflections.binding_layout);
            builder.set_depth_testing(true);
            builder.set_blending(wgpu::BlendState::ALPHA_BLENDING);
            render_pipeline = builder.build_pipeline("Object Render Pipeline");
        }
        let hdr = pipeline::HdrPipeline::new(&device, &config, fx);
        let global_light_instances: Vec<LightInstance> = Vec::new();
        let mut physics_world = Physics::new();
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

        let global_texture_register = HashMap::new();
        let global_texture_pool = Vec::new();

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
            spin_speed: 0.0,
        };
        let sdf_compositor = SdfCompositor::new(&device);
        let sdf_shader_source = std::fs::read_to_string("src/shaders/sdf_composite.wgsl")
            .unwrap_or_else(|_| include_str!("shaders/sdf_composite.wgsl").to_string());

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
            debug_bindings: None,
            debug_pipeline: None,
            ray_tracing,
            sdf_compositor,
            sdf_primitives: vec![],
            sdf_shader_source,
            sdf_sel: (0, 0),
            graphics: settings,
            reflections,
            sky,
            fps: 60,
            start_time: Instant::now(),
            max_march_steps: 96,
            current_segs: [[0.0f32; 4]; 72],
            debug_composite_buf: None,
            march_debug: None,
            global_texture_register,
            global_texture_pool,
        }
    }
    fn render(&mut self, gui: &mut Gui, render_ui: bool) -> Result<(), wgpu::SurfaceError> {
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

        if self.graphics.shadows != 0 {
            self.ray_tracing.update(
                &self.device,
                &self.queue,
                &self.depth_texture,
                &self.world,
                &self.reflections.binding,
            );
        }

        self.reflections.update(
            &self.device,
            &self.queue,
            &self.sky_pipeline,
            &self.light_pipeline,
            &self.render_pipeline,
            &mut self.world,
            &self.ray_tracing,
            &self.render_order,
            &self.graphics,
            &self.global_texture_pool,
        );

        //Render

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
                    &self.reflections.binding,
                    &self.world.light_binding.as_ref().unwrap(),
                    &self.ray_tracing.shadow_map_binding.as_ref().unwrap(),
                    &self.global_texture_pool,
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
                    &self.reflections.binding,
                    &self.world.light_binding.as_ref().unwrap(),
                    &self.ray_tracing.shadow_map_binding.as_ref().unwrap(),
                    &self.global_texture_pool,
                );
            } /*
              render_pass.set_pipeline(self.debug_pipeline.as_ref().unwrap());
              render_pass.set_bind_group(0, self.debug_bindings.as_ref().unwrap(), &[]);
              render_pass.draw(0..6, 0..1);*/
        }
        // SDF composite: ray march SDF primitives into the HDR texture
        self.sdf_compositor.dispatch(
            &mut command_encoder,
            self.size.0 as u32,
            self.size.1 as u32,
        );

        let mut gui_out: Vec<TextureId> = Vec::new();
        let mut gui_refl: Option<u32> = None;
        let mut gui_shadows: Option<u32> = None;
        if render_ui {
            let hdr_view = self.hdr.view_hdr().clone();
            let (out, refl, shadows) = self.render_gui(&mut command_encoder, gui, &hdr_view);
            gui_out = out;
            gui_refl = refl;
            gui_shadows = shadows
        }
        self.hdr.process_hdr(&mut command_encoder, &image_view);
        self.queue.submit(std::iter::once(command_encoder.finish()));

        drawable.present();
        if render_ui {
            self.clean_gui(gui, gui_out);
        }
        if let Some(refl) = gui_refl {
            self.graphics.reflections = refl;
            self.reflections = Probe::new(
                &self.device,
                self.reflections.irradiance.clone(),
                &self.world.camera_buffer,
                &self.config,
                &self.graphics,
                &self.sky,
            );
            self.ray_tracing.meta.quality.reflections = refl;
            self.ray_tracing.meta_buffer =
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("Metadata buffer"),
                        contents: bytemuck::cast_slice(&[self.ray_tracing.meta]),
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                    });
        }
        if let Some(shadows) = gui_shadows {
            self.graphics.shadows = shadows;
            self.ray_tracing.meta.quality.shadows = shadows;
            self.ray_tracing.upscaler.factor = match shadows {
                1 => 4,
                2 => 2,
                3 => 1,
                _ => 1,
            };
            self.ray_tracing.meta_buffer =
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("Metadata buffer"),
                        contents: bytemuck::cast_slice(&[self.ray_tracing.meta]),
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                    });

            let gfx = bytemuck::bytes_of(&self.graphics);
            self.queue
                .write_buffer(&self.reflections.runtime_graphics, 0, gfx);
            self.queue
                .write_buffer(&self.reflections.render_graphics, 0, gfx);

            self.ray_tracing.upscaler = Upscaler::new(&self.device, self.ray_tracing.meta);
            self.rebuild_rt(self.window.get_framebuffer_size());
        }
        Ok(())
    }
    fn rebuild_rt(&mut self, new_size: (i32, i32)) {
        let fact = self.ray_tracing.upscaler.factor as i32;
        self.ray_tracing.meta.half_res = [(new_size.0 / fact) as u32, (new_size.1 / fact) as u32];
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
        ));

        let mut conf = self.config.clone();
        conf.width = self.ray_tracing.meta.half_res[0];
        conf.height = self.ray_tracing.meta.half_res[1];
        self.ray_tracing.depth = Depth::make_depth_texture(&self.device, &conf, "Depth testing");
        self.ray_tracing.depth_test =
            DepthScene::new(&self.device, &conf, &self.reflections.binding_layout);
    }
    fn resize(&mut self, new_size: (i32, i32)) {
        if new_size.0 > 0 && new_size.1 > 0 {
            self.size = new_size;
            self.config.width = new_size.0 as u32;
            self.config.height = new_size.1 as u32;
            self.update_surface();

            self.depth_texture =
                Depth::make_depth_texture(&self.device, &self.config, "depth_texture");
            self.world
                .camera_proj
                .resize(new_size.0 as u32, new_size.1 as u32);
            self.hdr
                .resize_hdr(&self.device, new_size.0 as u32, new_size.1 as u32);

            self.rebuild_rt(new_size);

            self.sdf_compositor.create_bindings(
                &self.device,
                &self.world.camera_buffer,
                &self.ray_tracing.sdf_buffer,
                &self.world.light_buf,
                &self.depth_texture.view,
                self.hdr.view_hdr(),
                &self.sky.view,
                &self.sky.sampler,
            );
        }
    }

    fn update_surface(&mut self) {
        let target = unsafe { wgpu::SurfaceTargetUnsafe::from_window(&self.window) }.unwrap();
        self.surface = unsafe { self.instance.create_surface_unsafe(target) }.unwrap();
        self.surface.configure(&self.device, &self.config);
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
        let elapsed = self.start_time.elapsed().as_secs_f32();
        let time_data = [elapsed.to_bits(), self.max_march_steps];
        self.queue.write_buffer(&self.sdf_compositor.time_buf, 0, bytemuck::cast_slice(&time_data));
        // Precompute snake segment positions on CPU — eliminates all sin() from the GPU march loop.
        // sin() is only a function of time (not of ray position), so it's identical for every pixel.
        if !self.sdf_primitives.is_empty() {
            let r = self.sdf_primitives[0].half_ext[0];
            let t = elapsed;
            let mut segs = [[0.0f32; 4]; 72];
            for i in 0..12usize {
                let cx = (i as f32 - 5.5) * r * 1.5;
                // S1 static
                segs[i]      = [cx, 0.0, 0.0, 0.0];
                // S2 wiggle
                segs[12 + i] = [cx, (cx * 0.7 + t).sin() * r * 1.5, 0.0, 0.0];
                // S3 head tracking (same wave as S2)
                segs[24 + i] = [cx, (cx * 0.7 + t).sin() * r * 1.5, 0.0, 0.0];
                // S4 capsules (same wave)
                segs[36 + i] = [cx, (cx * 0.7 + t).sin() * r * 1.5, 0.0, 0.0];
                // S5 phase-delayed secondary motion; .z stores y-velocity for hair droop physics
                let s5_angle = cx * 1.5 + t * 3.0 - i as f32 * 0.1;
                segs[48 + i] = [cx, s5_angle.sin() * r * 1.5, s5_angle.cos() * r * 1.5 * 3.0, 0.0];
                // S6 SH Fourier snake — same sine wave as S2
                segs[60 + i] = [cx, (cx * 0.7 + t).sin() * r * 1.5, 0.0, 0.0];
            }
            self.queue.write_buffer(&self.sdf_compositor.snake_segs_buf, 0, bytemuck::cast_slice(&segs));
            self.current_segs = segs;
        }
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
        let rust_body_handles: Vec<RigidBodyHandle> = self
            .world
            .objects
            .iter()
            .filter(|(name, _)| name.as_str() == "rust" || name.starts_with("rust_"))
            .flat_map(|(_, obj)| obj.instances.iter().map(|inst| inst.body_handle))
            .collect();
        if !rust_body_handles.is_empty() {
            let spin_speed = self.world.spin_speed;
            let y_delta = rapier3d::na::UnitQuaternion::from_axis_angle(
                &rapier3d::na::Vector3::y_axis(),
                spin_speed * counter.delta,
            );
            for body_handle in rust_body_handles {
                if let Some(body) = self.world.physics_world.rigid_bodies.get_mut(body_handle) {
                    let current = body.rotation().clone();
                    body.set_rotation(y_delta * current, true);
                }
            }
        }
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
                    let _ = BvhNode::build_bvh_for_obj(&mut self.ray_tracing, obj_id, obj);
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
            self.fps = counter.frames;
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

        let buffers: [wgpu::Buffer; 5] = self.ray_tracing.update_buffers(
            &self.device,
            &tris,
            &chunks,
            &instance_register,
            &instances,
            &bvh_nodes,
        );

        let shadow_bindings = self.ray_tracing.create_shadow_bindings(
            &self.device,
            &self.world.camera_buffer,
            &buffers[0],
            &buffers[1],
            &buffers[2],
            &buffers[3],
            &self.world.light_buf,
            &buffers[4],
            &self.ray_tracing.sdf_buffer,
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
            &mut self.global_texture_register,
            &mut self.global_texture_pool,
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
        let _ = BvhNode::build_bvh_for_obj(&mut self.ray_tracing, obj_id, obj);

        self.ray_tracing
            .texture_view_manager
            .update(&self.global_texture_pool, &self.device);
    }
    fn add_light(&mut self, obj_file: &str, folder: &str, light_meta: LightMeta) {
        let model = &models::Model::load_model(
            obj_file,
            folder,
            &self.device,
            &self.queue,
            &self.material_binding_layout,
            true,
            &mut self.global_texture_register,
            &mut self.global_texture_pool,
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
            &mut self.global_texture_register,
            &mut self.global_texture_pool,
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
                collider_type: ColliderType::Cuboid,
                dynamic: false,
                friction: 0.2,
                mass: 0.0,
            },
        );

        self.add_obj(
            "rust.glb",
            "models",
            ObjMeta {
                name: "rust".to_string(),
                instances_per_row: 1,
                spacing: 0.0,
                auto_rotate: false,
                position: vec![Vector3::new(0.0, 0.0, 0.0)],
                rotation: Quaternion::new(1.0, 0.0, 0.0, 0.0),
                collider_type: ColliderType::Cuboid,
                dynamic: false,
                friction: 0.2,
                mass: 0.0,
            },
        ); /*
           self.add_obj(
               "shiny_metal.glb",
               "models",
               ObjMeta {
                   name: "shiny metal cube".to_string(),
                   instances_per_row: 1,
                   spacing: 0.0,
                   auto_rotate: false,
                   position: vec![Vector3::new(5.0, 0.0, 5.0)],
                   rotation: Quaternion::new(1.0, 0.0, 0.0, 0.0),
                   collider_type: ColliderType::Cuboid,
                   dynamic: false,
                   friction: 0.2,
                   mass: 0.0,
               },
           );*/

        if self.world.light_binding.is_none() {
            self.create_dummy_light("cube.glb", "cube");
        }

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

        let buffers: [wgpu::Buffer; 5] = self.ray_tracing.update_buffers(
            &self.device,
            &tris,
            &chunks,
            &instance_register,
            &instances,
            &bvh_nodes,
        );

        // Snake SDF tutorial — 5 steps visible simultaneously, spaced 15 units apart in Z
        let snake_r = 0.55_f32;
        let sdf_primitives = vec![
            GpuSdfPrimitive {
                center:   [0.0, 1.0, 10.0],
                kind:     10,
                half_ext: [snake_r, 0.0, 0.0],
                roughness: 0.3,
                color:    [0.2, 0.8, 0.3],
                metallic: 0.1,
            },
            GpuSdfPrimitive {
                center:   [0.0, 1.0, 25.0],
                kind:     11,
                half_ext: [snake_r, 0.0, 0.0],
                roughness: 0.3,
                color:    [0.3, 0.6, 0.9],
                metallic: 0.1,
            },
            GpuSdfPrimitive {
                center:   [0.0, 1.0, 40.0],
                kind:     12,
                half_ext: [snake_r, 0.0, 0.0],
                roughness: 0.2,
                color:    [0.9, 0.7, 0.1],
                metallic: 0.3,
            },
            GpuSdfPrimitive {
                center:   [0.0, 1.0, 55.0],
                kind:     13,
                half_ext: [snake_r, 0.0, 0.0],
                roughness: 0.15,
                color:    [0.8, 0.2, 0.4],
                metallic: 0.5,
            },
            GpuSdfPrimitive {
                center:   [0.0, 1.0, 70.0],
                kind:     14,
                half_ext: [snake_r, 0.0, 0.0],
                roughness: 0.1,
                color:    [0.6, 0.2, 0.9],
                metallic: 0.7,
            },
            GpuSdfPrimitive {
                center:   [0.0, 1.0, 85.0],
                kind:     15,
                half_ext: [snake_r, 0.0, 0.0],
                roughness: 0.15,
                color:    [1.0, 0.55, 0.05],
                metallic: 0.4,
            },
        ];
        self.ray_tracing.sdf_buffer = self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("SDF primitives"),
                contents: bytemuck::cast_slice(&sdf_primitives),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            },
        );
        self.sdf_primitives = sdf_primitives;

        self.ray_tracing.create_shadow_bindings(
            &self.device,
            &self.world.camera_buffer,
            &buffers[0],
            &buffers[1],
            &buffers[2],
            &buffers[3],
            &self.world.light_buf,
            &buffers[4],
            &self.ray_tracing.sdf_buffer,
        );

        // Build SDF compositor bind groups now that textures are ready
        self.sdf_compositor.create_bindings(
            &self.device,
            &self.world.camera_buffer,
            &self.ray_tracing.sdf_buffer,
            &self.world.light_buf,
            &self.depth_texture.view,
            self.hdr.view_hdr(),
            &self.sky.view,
            &self.sky.sampler,
        );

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
        ));
    }
    pub fn render_gui(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        gui: &mut Gui,
        view: &wgpu::TextureView,
    ) -> (Vec<TextureId>, Option<u32>, Option<u32>) {
        let window_size = self.window.get_size();
        let pixels_per_point = self.window.get_content_scale().0;

        gui.state.screen_rect = Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(window_size.0 as f32, window_size.1 as f32),
        ));
        if let Some(viewport) = gui.state.viewports.get_mut(&egui::ViewportId::ROOT) {
            viewport.native_pixels_per_point = Some(pixels_per_point);
        }
        let mut new_reflections: Option<u32> = None;
        let mut new_shadows: Option<u32> = None;
        let mut clear_debug = false;
        let full_output = gui.context.run(gui.state.take(), |ctx| {
            egui::Window::new("Debug UI").show(ctx, |ui| {
                let mut refl_level: f32 = self.graphics.reflections as f32;
                let response = ui.add(
                    egui::Slider::new(&mut refl_level, 0.0..=3.0)
                        .integer()
                        .text("Reflection quality"),
                );
                if response.changed() {
                    let refl = refl_level.clamp(0.0, 3.0) as u32;
                    new_reflections = Some(refl);
                }

                let mut shadow_level: f32 = self.graphics.shadows as f32;
                let response = ui.add(
                    egui::Slider::new(&mut shadow_level, 0.0..=3.0)
                        .integer()
                        .text("Ray Tracing quality"),
                );
                if response.changed() {
                    let shadows = shadow_level.clamp(0.0, 3.0) as u32;
                    new_shadows = Some(shadows);
                }
                ui.label("");
                ui.label(format!("FPS: {}", self.fps));
                ui.add(
                    egui::Slider::new(&mut self.max_march_steps, 1..=512)
                        .text("Max march steps"),
                );
                ui.label("");
                ui.label("Key Binds:");
                ui.label("Tab: Change cursor visibility");
                ui.label("1: Create cube below camera");
                ui.label("2: Create light at camera");
                ui.label("3: Create metal cube in front of camera");
                ui.label("8: Lower FOV");
                ui.label("9: Increase FOV");
                ui.label("0: Reset FOV");
                ui.label("-: Slow down game time");
                ui.label("=: Quicken game time");
                ui.label("Escape: Quit");
                ui.label("u: Toggle GUI");
                ui.label("");

                let mut update_buffer: bool = false;
                let mut a: f32 = self.hdr.fx_uniform.contrast as f32;
                let response = ui.add(egui::Slider::new(&mut a, 0.5..=1.5).text("Contrast"));
                if response.changed() {
                    self.hdr.fx_uniform.contrast = a;
                    update_buffer = true;
                }

                let mut a: f32 = self.hdr.fx_uniform.exposure as f32;
                let response = ui.add(egui::Slider::new(&mut a, 0.0..=3.0).text("Exposure"));
                if response.changed() {
                    self.hdr.fx_uniform.exposure = a;
                    update_buffer = true;
                }

                let mut a: f32 = self.hdr.fx_uniform.saturation as f32;
                let response = ui.add(egui::Slider::new(&mut a, 0.0..=2.0).text("Saturation"));
                if response.changed() {
                    self.hdr.fx_uniform.saturation = a;
                    update_buffer = true;
                }

                let mut a: f32 = self.hdr.fx_uniform.tint as f32;
                let response = ui.add(egui::Slider::new(&mut a, -1.0..=1.0).text("Tint"));
                if response.changed() {
                    self.hdr.fx_uniform.tint = a;
                    update_buffer = true;
                }

                let mut a: f32 = self.hdr.fx_uniform.temp as f32;
                let response = ui.add(egui::Slider::new(&mut a, -1.0..=1.0).text("Temperature"));
                if response.changed() {
                    self.hdr.fx_uniform.temp = a;
                    update_buffer = true;
                }

                let mut a: f32 = self.hdr.fx_uniform.viginette as f32;
                let response = ui.add(egui::Slider::new(&mut a, 0.0..=0.75).text("Viginette"));
                if response.changed() {
                    self.hdr.fx_uniform.viginette = a;
                    update_buffer = true;
                }

                if update_buffer {
                    self.queue
                        .write_buffer(&self.hdr.fx, 0, bytes_of(&self.hdr.fx_uniform));
                }

                let mut b: f32 = self.world.spin_speed;
                let response = ui.add(egui::Slider::new(&mut b, -5.0..=5.0).text("Spin Speed"));
                if response.changed() {
                    self.world.spin_speed = b;
                }

                ui.separator();
                ui.label("SDF Primitives");
                ui.horizontal(|ui| {
                    if ui.button("Reload from disk [R]").clicked() {
                        if let Some(src) = self.sdf_compositor.reload_pipeline(&self.device) {
                            self.sdf_shader_source = src;
                        }
                    }
                    if ui.button("Apply shader").clicked() {
                        self.sdf_compositor.compile_from_source(&self.device, &self.sdf_shader_source.clone());
                    }
                });
                egui::CollapsingHeader::new("SDF Shader Editor")
                    .default_open(false)
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("sdf_shader_scroll")
                            .max_height(300.0)
                            .show(ui, |ui| {
                                let te = egui::TextEdit::multiline(&mut self.sdf_shader_source)
                                    .font(egui::TextStyle::Monospace)
                                    .desired_width(f32::INFINITY)
                                    .show(ui);
                                // Only update stored selection when there is an actual range.
                                // This way clicking a button (which briefly steals focus and
                                // collapses the selection to a cursor) doesn't erase it.
                                if let Some(cr) = te.cursor_range {
                                    let a = cr.primary.index;
                                    let b = cr.secondary.index;
                                    if a != b {
                                        self.sdf_sel = (a.min(b), a.max(b));
                                    }
                                }
                            });
                        ui.horizontal(|ui| {
                            if ui.button("Copy selected").clicked() {
                                let (s, e) = self.sdf_sel;
                                let e = e.min(self.sdf_shader_source.len());
                                let s = s.min(e);
                                if s < e {
                                    let text = self.sdf_shader_source[s..e].to_string();
                                    if let Ok(mut cb) = Clipboard::new() {
                                        let _ = cb.set_text(text);
                                    }
                                }
                            }
                            if ui.button("Paste").clicked() {
                                if let Ok(mut cb) = Clipboard::new() {
                                    if let Ok(text) = cb.get_text() {
                                        let (s, e) = self.sdf_sel;
                                        let e = e.min(self.sdf_shader_source.len());
                                        let s = s.min(e);
                                        self.sdf_shader_source.replace_range(s..e, &text);
                                        self.sdf_sel = (s, s);
                                    }
                                }
                            }
                        });
                    });
                let mut sdf_changed = false;
                for (idx, prim) in self.sdf_primitives.iter_mut().enumerate() {
                    let header = match prim.kind {
                        0  => format!("Sphere {}", idx),
                        2  => format!("Plane {}", idx),
                        10 => format!("Snake S1 — static spheres ({})", idx),
                        11 => format!("Snake S2 — wiggle ({})", idx),
                        12 => format!("Snake S3 — head tracking ({})", idx),
                        13 => format!("Snake S4 — capsules ({})", idx),
                        14 => format!("Snake S5 — secondary motion ({})", idx),
                        _  => format!("Box {}", idx),
                    };
                    ui.collapsing(header, |ui| {
                        let type_label = match prim.kind {
                            0  => "Sphere", 2 => "Plane",
                            10 => "Snake S1", 11 => "Snake S2", 12 => "Snake S3",
                            13 => "Snake S4", 14 => "Snake S5",
                            _  => "Box",
                        };
                        egui::ComboBox::from_label(format!("Type##{}", idx))
                            .selected_text(type_label)
                            .show_ui(ui, |ui| {
                                if ui.selectable_label(prim.kind == 0, "Sphere").clicked() { prim.kind = 0; sdf_changed = true; }
                                if ui.selectable_label(prim.kind == 1, "Box").clicked()    { prim.kind = 1; sdf_changed = true; }
                                if ui.selectable_label(prim.kind == 2, "Plane").clicked()  { prim.kind = 2; sdf_changed = true; }
                                ui.separator();
                                if ui.selectable_label(prim.kind == 10, "Snake S1 — static").clicked()          { prim.kind = 10; sdf_changed = true; }
                                if ui.selectable_label(prim.kind == 11, "Snake S2 — wiggle").clicked()           { prim.kind = 11; sdf_changed = true; }
                                if ui.selectable_label(prim.kind == 12, "Snake S3 — head tracking").clicked()    { prim.kind = 12; sdf_changed = true; }
                                if ui.selectable_label(prim.kind == 13, "Snake S4 — capsules").clicked()         { prim.kind = 13; sdf_changed = true; }
                                if ui.selectable_label(prim.kind == 14, "Snake S5 — secondary motion").clicked() { prim.kind = 14; sdf_changed = true; }
                            });

                        if prim.kind == 2 {
                            ui.label("Normal (will be normalized)");
                            if ui.add(egui::Slider::new(&mut prim.center[0], -1.0..=1.0).text("X")).changed() { sdf_changed = true; }
                            if ui.add(egui::Slider::new(&mut prim.center[1], -1.0..=1.0).text("Y")).changed() { sdf_changed = true; }
                            if ui.add(egui::Slider::new(&mut prim.center[2], -1.0..=1.0).text("Z")).changed() { sdf_changed = true; }
                            ui.label("Offset");
                            if ui.add(egui::Slider::new(&mut prim.half_ext[0], -50.0..=50.0).text("d")).changed() { sdf_changed = true; }
                        } else if prim.kind >= 10 {
                            ui.label("Position");
                            if ui.add(egui::Slider::new(&mut prim.center[0], -50.0..=50.0).text("X")).changed() { sdf_changed = true; }
                            if ui.add(egui::Slider::new(&mut prim.center[1], -50.0..=50.0).text("Y")).changed() { sdf_changed = true; }
                            if ui.add(egui::Slider::new(&mut prim.center[2], -100.0..=100.0).text("Z")).changed() { sdf_changed = true; }
                            ui.label("Segment radius");
                            if ui.add(egui::Slider::new(&mut prim.half_ext[0], 0.1..=3.0).text("r")).changed() { sdf_changed = true; }
                        } else {
                            ui.label("Position");
                            if ui.add(egui::Slider::new(&mut prim.center[0], -50.0..=50.0).text("X")).changed() { sdf_changed = true; }
                            if ui.add(egui::Slider::new(&mut prim.center[1], -50.0..=50.0).text("Y")).changed() { sdf_changed = true; }
                            if ui.add(egui::Slider::new(&mut prim.center[2], -50.0..=50.0).text("Z")).changed() { sdf_changed = true; }

                            ui.label("Size");
                            let size_x_label = if prim.kind == 0 { "Radius" } else { "X" };
                            if ui.add(egui::Slider::new(&mut prim.half_ext[0], 0.05..=10.0).text(size_x_label)).changed() { sdf_changed = true; }
                            if prim.kind == 1 {
                                if ui.add(egui::Slider::new(&mut prim.half_ext[1], 0.05..=10.0).text("Y")).changed() { sdf_changed = true; }
                                if ui.add(egui::Slider::new(&mut prim.half_ext[2], 0.05..=10.0).text("Z")).changed() { sdf_changed = true; }
                            }
                        }

                        ui.label("Material");
                        if ui.add(egui::Slider::new(&mut prim.roughness, 0.0..=1.0).text("Roughness")).changed() { sdf_changed = true; }
                        if ui.add(egui::Slider::new(&mut prim.metallic, 0.0..=1.0).text("Metallic")).changed() { sdf_changed = true; }

                        ui.label("Color");
                        if ui.add(egui::Slider::new(&mut prim.color[0], 0.0..=1.0).text("R")).changed() { sdf_changed = true; }
                        if ui.add(egui::Slider::new(&mut prim.color[1], 0.0..=1.0).text("G")).changed() { sdf_changed = true; }
                        if ui.add(egui::Slider::new(&mut prim.color[2], 0.0..=1.0).text("B")).changed() { sdf_changed = true; }
                    });
                }
                if sdf_changed {
                    self.queue.write_buffer(
                        &self.ray_tracing.sdf_buffer,
                        0,
                        bytemuck::cast_slice(&self.sdf_primitives),
                    );
                }

                if let Some(ref debug) = self.march_debug {
                    ui.separator();
                    egui::CollapsingHeader::new("Ray March Debug")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.label(format!(
                                "Steps: {}  |  CPU time: {} µs",
                                debug.step_count, debug.cpu_us
                            ));
                            ui.label(format!(
                                "Origin: ({:.2}, {:.2}, {:.2})",
                                debug.ray_origin[0], debug.ray_origin[1], debug.ray_origin[2]
                            ));
                            ui.label(format!(
                                "Dir:    ({:.3}, {:.3}, {:.3})",
                                debug.ray_dir[0], debug.ray_dir[1], debug.ray_dir[2]
                            ));
                            if debug.hit {
                                let hp = debug.steps.last().map(|s| s.pos).unwrap_or([0.0; 3]);
                                ui.label(egui::RichText::new(format!(
                                    "HIT  t={:.3}  pos=({:.2},{:.2},{:.2})",
                                    debug.t_final, hp[0], hp[1], hp[2]
                                )).color(egui::Color32::YELLOW));
                                if let Some(idx) = debug.hit_prim_idx {
                                    let kind_name = if idx < self.sdf_primitives.len() {
                                        match self.sdf_primitives[idx].kind {
                                            0  => "Sphere",
                                            1  => "Box",
                                            2  => "Plane",
                                            10 => "Snake S1 — static",
                                            11 => "Snake S2 — wiggle",
                                            12 => "Snake S3 — head tracking",
                                            13 => "Snake S4 — capsules",
                                            14 => "Snake S5 — secondary motion",
                                            15 => "Snake S6 — SH Fourier LOD",
                                            _  => "Unknown",
                                        }
                                    } else { "?" };
                                    ui.label(format!("Prim #{}: {}", idx, kind_name));
                                }
                            } else {
                                ui.label(egui::RichText::new("MISS (no hit in 96 steps)").color(egui::Color32::RED));
                            }
                            ui.separator();
                            ui.label("Steps (scroll to see all):");
                            egui::ScrollArea::vertical()
                                .id_salt("march_steps_scroll")
                                .max_height(180.0)
                                .show(ui, |ui| {
                                    for (i, step) in debug.steps.iter().enumerate() {
                                        let is_hit = debug.hit && i + 1 == debug.step_count as usize;
                                        let color = if is_hit {
                                            egui::Color32::YELLOW
                                        } else {
                                            let frac = i as f32 / debug.steps.len().max(1) as f32;
                                            egui::Color32::from_rgb(
                                                (55.0 + frac * 200.0) as u8,
                                                55,
                                                (255.0 - frac * 200.0) as u8,
                                            )
                                        };
                                        ui.colored_label(color, format!(
                                            "#{:02} t={:.3} sdf={:+.4}  ({:.1},{:.1},{:.1})",
                                            i, step.t, step.sdf_val,
                                            step.pos[0], step.pos[1], step.pos[2]
                                        ));
                                    }
                                });
                            if ui.button("Clear Debug").clicked() {
                                clear_debug = true;
                            }
                        });
                }
            });
        });
        if clear_debug {
            self.clear_march_debug();
        }
        let paint_jobs = gui.context.tessellate(full_output.shapes, pixels_per_point);
        let screen_desc = ScreenDescriptor {
            size_in_pixels: [
                (window_size.0 as f32 * pixels_per_point) as u32,
                (window_size.1 as f32 * pixels_per_point) as u32,
            ],
            pixels_per_point,
        };
        for (id, image_delta) in &full_output.textures_delta.set {
            gui.renderer
                .update_texture(&self.device, &self.queue, *id, image_delta);
        }
        gui.renderer.update_buffers(
            &self.device,
            &self.queue,
            encoder,
            &paint_jobs,
            &screen_desc,
        );
        let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("egui pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes: None,
        });

        let mut rpass = rpass.forget_lifetime();
        gui.renderer.render(&mut rpass, &paint_jobs, &screen_desc);
        (
            full_output.textures_delta.free,
            new_reflections,
            new_shadows,
        )
    }
    pub fn clean_gui(&self, gui: &mut Gui, out: Vec<TextureId>) {
        for id in &out {
            gui.renderer.free_texture(id);
        }
    }

    fn trigger_march_debug(&mut self, px: f64, py: f64) {
        let (w, h) = self.window.get_size();
        let (origin, dir) = pixel_to_ray(
            &self.world.camera_uniform, px, py, w as u32, h as u32,
        );
        let result = run_march_debug(origin, dir, &self.sdf_primitives, &self.current_segs, self.max_march_steps);
        let debug_spheres = march_steps_to_spheres(&result);
        let combined: Vec<GpuSdfPrimitive> = self.sdf_primitives.iter()
            .chain(debug_spheres.iter())
            .cloned()
            .collect();
        let buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("combined SDF + debug"),
            contents: bytemuck::cast_slice(&combined),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        self.sdf_compositor.update_sdf_group0(
            &self.device,
            &self.world.camera_buffer,
            &buf,
            &self.world.light_buf,
        );
        self.debug_composite_buf = Some(buf);
        self.march_debug = Some(result);
    }

    fn clear_march_debug(&mut self) {
        self.march_debug = None;
        self.debug_composite_buf = None;
        self.sdf_compositor.update_sdf_group0(
            &self.device,
            &self.world.camera_buffer,
            &self.ray_tracing.sdf_buffer,
            &self.world.light_buf,
        );
    }
}

fn v3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0]-b[0], a[1]-b[1], a[2]-b[2]] }
fn v3_dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }
fn v3_len(a: [f32; 3]) -> f32 { v3_dot(a, a).sqrt() }
fn v3_norm(a: [f32; 3]) -> [f32; 3] {
    let l = v3_len(a);
    if l < 1e-10 { return [0.0; 3]; }
    [a[0]/l, a[1]/l, a[2]/l]
}

// Column-major matrix (cgmath convention): m[col][row]. Multiply M * v.
fn mat4_mul_vec4(m: &[[f32; 4]; 4], v: [f32; 4]) -> [f32; 4] {
    [
        m[0][0]*v[0] + m[1][0]*v[1] + m[2][0]*v[2] + m[3][0]*v[3],
        m[0][1]*v[0] + m[1][1]*v[1] + m[2][1]*v[2] + m[3][1]*v[3],
        m[0][2]*v[0] + m[1][2]*v[1] + m[2][2]*v[2] + m[3][2]*v[3],
        m[0][3]*v[0] + m[1][3]*v[1] + m[2][3]*v[2] + m[3][3]*v[3],
    ]
}

fn cpu_smin(a: f32, b: f32, k: f32) -> f32 {
    let h = ((k - (a - b).abs()) / k).max(0.0);
    a.min(b) - h * h * k * 0.25
}

fn cpu_sdf_capsule(p: [f32; 3], a: [f32; 3], b: [f32; 3], r: f32) -> f32 {
    let ab = v3_sub(b, a);
    let ap = v3_sub(p, a);
    let t = (v3_dot(ap, ab) / v3_dot(ab, ab).max(1e-10)).clamp(0.0, 1.0);
    let q = [a[0]+ab[0]*t, a[1]+ab[1]*t, a[2]+ab[2]*t];
    v3_len(v3_sub(p, q)) - r
}

fn cpu_sdf_eval(p: [f32; 3], prim: &GpuSdfPrimitive, segs: &[[f32; 4]; 72]) -> f32 {
    let c = [prim.center[0], prim.center[1], prim.center[2]];
    match prim.kind {
        0 => v3_len(v3_sub(p, c)) - prim.half_ext[0],
        2 => {
            let n = v3_norm(c);
            v3_dot(p, n) - prim.half_ext[0]
        }
        10..=15 => {
            let lp = v3_sub(p, c);
            let r = prim.half_ext[0];
            let bound = v3_len(lp) - r * 10.0;
            if bound > r { return bound; }
            let base = (prim.kind - 10) as usize * 12;
            match prim.kind {
                10 | 11 | 12 => {
                    let k = r * 0.6;
                    let limit = if prim.kind == 12 { 11usize } else { 12 };
                    let mut d = 1e9f32;
                    for i in 0..limit {
                        let s = segs[base + i];
                        d = cpu_smin(d, v3_len(v3_sub(lp, [s[0], s[1], 0.0])) - r, k);
                    }
                    if prim.kind == 12 {
                        let p10 = [segs[base+10][0], segs[base+10][1], 0.0f32];
                        let p11 = [segs[base+11][0], segs[base+11][1], 0.0f32];
                        let vel = v3_norm(v3_sub(p11, p10));
                        let head_end = [p11[0]+vel[0]*r*1.4, p11[1]+vel[1]*r*1.4, p11[2]+vel[2]*r*1.4];
                        d = cpu_smin(d, cpu_sdf_capsule(lp, p11, head_end, r * 0.85), k);
                    }
                    d
                }
                _ => {
                    let k = r * 0.4;
                    let mut d = 1e9f32;
                    let mut ca = [segs[base][0], segs[base][1], 0.0f32];
                    for i in 1..12 {
                        let cb = [segs[base+i][0], segs[base+i][1], 0.0f32];
                        d = cpu_smin(d, cpu_sdf_capsule(lp, ca, cb, r), k);
                        ca = cb;
                    }
                    d
                }
            }
        }
        _ => {
            let lp = v3_sub(p, c);
            let q = [
                (lp[0].abs() - prim.half_ext[0]).max(0.0),
                (lp[1].abs() - prim.half_ext[1]).max(0.0),
                (lp[2].abs() - prim.half_ext[2]).max(0.0),
            ];
            v3_len(q) + (lp[0].abs() - prim.half_ext[0])
                .max(lp[1].abs() - prim.half_ext[1])
                .max(lp[2].abs() - prim.half_ext[2])
                .min(0.0)
        }
    }
}

fn cpu_scene_sdf(p: [f32; 3], prims: &[GpuSdfPrimitive], segs: &[[f32; 4]; 72]) -> f32 {
    prims.iter().fold(1e9f32, |d, prim| d.min(cpu_sdf_eval(p, prim, segs)))
}

fn pixel_to_ray(
    cam: &CameraUniform,
    px: f64,
    py: f64,
    w: u32,
    h: u32,
) -> ([f32; 3], [f32; 3]) {
    let nx = (px as f32 + 0.5) / w as f32 * 2.0 - 1.0;
    let ny = 1.0 - (py as f32 + 0.5) / h as f32 * 2.0;
    let near = mat4_mul_vec4(&cam.inv_view, mat4_mul_vec4(&cam.inv_proj, [nx, ny, 0.0, 1.0]));
    let far  = mat4_mul_vec4(&cam.inv_view, mat4_mul_vec4(&cam.inv_proj, [nx, ny, 1.0, 1.0]));
    let nw = near[3];
    let fw = far[3];
    let np = [near[0]/nw, near[1]/nw, near[2]/nw];
    let fp = [far[0]/fw,  far[1]/fw,  far[2]/fw];
    let origin = [cam.view_pos[0], cam.view_pos[1], cam.view_pos[2]];
    (origin, v3_norm(v3_sub(fp, np)))
}

fn run_march_debug(
    origin: [f32; 3],
    dir: [f32; 3],
    prims: &[GpuSdfPrimitive],
    segs: &[[f32; 4]; 72],
    max_steps: u32,
) -> MarchDebugResult {
    let t0 = Instant::now();
    let mut steps: Vec<MarchStep> = Vec::with_capacity(max_steps as usize);
    let mut t = 0.01f32;
    let t_max = 500.0f32;
    let mut hit = false;
    let mut hit_prim_idx = None;
    for _ in 0..max_steps {
        if t >= t_max { break; }
        let p = [origin[0]+dir[0]*t, origin[1]+dir[1]*t, origin[2]+dir[2]*t];
        let d = cpu_scene_sdf(p, prims, segs);
        steps.push(MarchStep { pos: p, sdf_val: d, t });
        if d < 0.001 {
            hit = true;
            hit_prim_idx = prims.iter().enumerate()
                .min_by(|(_, a), (_, b)| {
                    cpu_sdf_eval(p, a, segs)
                        .partial_cmp(&cpu_sdf_eval(p, b, segs))
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i);
            break;
        }
        t += d.max(0.001);
    }
    let cpu_us = t0.elapsed().as_micros() as u64;
    let step_count = steps.len() as u32;
    MarchDebugResult {
        steps,
        hit,
        hit_prim_idx,
        ray_origin: origin,
        ray_dir: dir,
        t_final: t,
        cpu_us,
        step_count,
    }
}

fn march_steps_to_spheres(result: &MarchDebugResult) -> Vec<GpuSdfPrimitive> {
    let n = result.steps.len();
    result.steps.iter().enumerate().map(|(i, step)| {
        let is_hit = result.hit && i + 1 == n;
        let (r, g, b) = if is_hit {
            (1.0f32, 1.0, 0.0)
        } else {
            let frac = i as f32 / n.max(1) as f32;
            (0.1 + frac * 0.9, 0.1, 0.9 - frac * 0.8)
        };
        let radius = if is_hit { 0.08 } else { step.sdf_val.abs().clamp(0.04, 1.5) };
        GpuSdfPrimitive {
            center: step.pos,
            kind: 0,
            half_ext: [radius, 0.0, 0.0],
            roughness: 0.5,
            color: [r, g, b],
            metallic: 0.0,
        }
    }).collect()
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
    let target_fps: u32 = 120;

    const FREE_FLY: bool = true;

    let mut render_ui = true;

    let gs = GraphicsSettings {
        // shadows: 3,
        // reflections: 3,
        // upscale: 3,
        shadows: 0,
        reflections: 0,
        upscale: 0,
        reflection_pass: 0,
    };

    const WORLD_SIZE: f32 = 250.0;

    let mut glfw_handle = glfw::init(fail_on_errors!()).unwrap();

    let (mut window, events) = glfw_handle.with_primary_monitor(|glfw, monitor_opt| {
        let monitor = monitor_opt.expect("No primary monitor found");
        let video_mode = monitor.get_video_mode().expect("Failed to get video mode");

        glfw.create_window(
            video_mode.width,
            video_mode.height,
            "RT Game Engine",
            glfw::WindowMode::Windowed,
        )
        .expect("Failed to create GLFW window.")
    });

    window.set_key_polling(true);
    window.set_char_polling(true);
    window.set_mouse_button_polling(true);
    window.set_cursor_pos_polling(true);
    window.set_framebuffer_size_polling(true);
    print_key_binds();
    let mut state = State::new(&mut window, FREE_FLY, gs, WORLD_SIZE).await;

    let context = egui::Context::default();
    let renderer = egui_wgpu::Renderer::new(
        &state.device,
        wgpu::TextureFormat::Rgba16Float,
        None,
        1,
        false,
    );
    let mut gui = Gui {
        context,
        state: egui::RawInput::default(),
        renderer,
    };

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

    state.window.make_current();
    state.resize(state.window.get_framebuffer_size());

    while !state.window.should_close() {
        let now = Instant::now();
        glfw_handle.poll_events();
        for (_, event) in glfw::flush_messages(&events) {
            match event {
                WindowEvent::MouseButton(btn, action, _) => {
                    if btn == glfw::MouseButton::Button2 && action == glfw::Action::Press {
                        let (px, py) = match state.window.get_cursor_mode() {
                            glfw::CursorMode::Disabled => {
                                let (w, h) = state.window.get_size();
                                (w as f64 / 2.0, h as f64 / 2.0)
                            }
                            _ => state.window.get_cursor_pos(),
                        };
                        state.trigger_march_debug(px, py);
                    }
                    if render_ui {
                        let pressed = action == glfw::Action::Press;
                        let cursor_pos = state.window.get_cursor_pos();
                        gui.state.events.push(egui::Event::PointerButton {
                            pos: egui::pos2(cursor_pos.0 as f32, cursor_pos.1 as f32),
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::default(),
                        });
                    }
                }
                WindowEvent::CursorPos(x, y) => {
                    if render_ui {
                        gui.state
                            .events
                            .push(egui::Event::PointerMoved(egui::pos2(x as f32, y as f32)));
                    }
                }
                WindowEvent::Char(c) => {
                    if render_ui {
                        gui.state.events.push(egui::Event::Text(c.to_string()));
                    }
                }
                WindowEvent::Key(Key::Tab, _, Action::Press, _) => {
                    match state.window.get_cursor_mode() {
                        glfw::CursorMode::Normal => {
                            state.window.set_cursor_mode(glfw::CursorMode::Disabled)
                        }
                        _ => state.window.set_cursor_mode(glfw::CursorMode::Normal),
                    }
                }
                WindowEvent::Key(key, _, action, mods) => {
                    if render_ui {
                        let pressed = action != Action::Release;
                        let modifiers = egui::Modifiers {
                            alt: mods.contains(glfw::Modifiers::Alt),
                            ctrl: mods.contains(glfw::Modifiers::Control),
                            shift: mods.contains(glfw::Modifiers::Shift),
                            mac_cmd: mods.contains(glfw::Modifiers::Super),
                            command: mods.contains(glfw::Modifiers::Control)
                                || mods.contains(glfw::Modifiers::Super),
                        };
                        let egui_key = match key {
                            Key::Backspace => Some(egui::Key::Backspace),
                            Key::Delete => Some(egui::Key::Delete),
                            Key::Enter | Key::KpEnter => Some(egui::Key::Enter),
                            Key::Left => Some(egui::Key::ArrowLeft),
                            Key::Right => Some(egui::Key::ArrowRight),
                            Key::Up => Some(egui::Key::ArrowUp),
                            Key::Down => Some(egui::Key::ArrowDown),
                            Key::Home => Some(egui::Key::Home),
                            Key::End => Some(egui::Key::End),
                            Key::PageUp => Some(egui::Key::PageUp),
                            Key::PageDown => Some(egui::Key::PageDown),
                            Key::Escape => None, // handled unconditionally below
                            Key::A => Some(egui::Key::A),
                            Key::C => Some(egui::Key::C),
                            Key::V => Some(egui::Key::V),
                            Key::X => Some(egui::Key::X),
                            Key::Z => Some(egui::Key::Z),
                            _ => None,
                        };
                        if let Some(k) = egui_key {
                            gui.state.events.push(egui::Event::Key {
                                key: k,
                                physical_key: None,
                                pressed,
                                repeat: action == Action::Repeat,
                                modifiers,
                            });
                        }
                    }
                    if !render_ui { match key {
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
                                    color: vec![Vector3::new(10.0, 10.0, 10.0)],
                                    strength: 100.0,
                                    transparency: 1.0,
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
                    Key::Num3 => {
                        if Instant::now().duration_since(last_option_click)
                            >= Duration::from_millis(400)
                        {
                            state.add_obj(
                                "shiny_metal.glb",
                                "models",
                                ObjMeta {
                                    name: "extra_shiny_cube".to_string(),
                                    instances_per_row: 1,
                                    spacing: 0.0,
                                    auto_rotate: false,
                                    position: vec![Vector3::new(
                                        state.world.camera.position.x,
                                        state.world.camera.position.y - 2.0,
                                        state.world.camera.position.z + 3.0,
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
                    _ => {}
                }}
                if key == Key::U
                    && action == Action::Press
                    && Instant::now().duration_since(last_option_click)
                        >= Duration::from_millis(1000)
                {
                    render_ui = !render_ui;
                    last_option_click = Instant::now();
                }
                if key == Key::Escape
                    && action == Action::Press
                    && Instant::now().duration_since(last_option_click)
                        >= Duration::from_millis(300)
                {
                    println!("Cube positions: {}", final_pos);
                    println!("Light positions: {}", final_lights);
                    state.window.set_should_close(true);
                    last_option_click = Instant::now();
                }
                }
                glfw::WindowEvent::FramebufferSize(width, height) => {
                    state.resize((width, height));
                }

                _ => {}
            }
        }
        state.update(&mut count);
        if state.world.camera.position.y < -20.0 {
            println!("Cube positions: {}", final_pos);
            state.window.set_should_close(true);
        }
        match state.render(&mut gui, render_ui) {
            Ok(_) => {}
            Err(wgpu::SurfaceError::Lost) => {
                state.resize(state.window.get_framebuffer_size());
            }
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
