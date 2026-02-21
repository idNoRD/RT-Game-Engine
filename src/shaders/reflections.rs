use bytemuck::bytes_of;
use cgmath::{Deg, Matrix4, Point3, Vector3};
use wgpu::{util::DeviceExt, Origin3d, SurfaceConfiguration};

use crate::{
    base::material::{CubeTexture, Depth, Material},
    player::camera::CameraUniform,
    shaders::mipgen::{Irradiance, MipCube},
    GraphicsSettings, RayTracing, RenderOrder, World,
};

pub fn create_camera_uniforms(eye: Point3<f32>, device: &wgpu::Device) -> [wgpu::Buffer; 6] {
    let look_dirs = [
        Vector3::new(1.0, 0.0, 0.0),  // +X
        Vector3::new(-1.0, 0.0, 0.0), // -X
        Vector3::new(0.0, -1.0, 0.0), // +Y
        Vector3::new(0.0, 1.0, 0.0),  // -Y
        Vector3::new(0.0, 0.0, 1.0),  // +Z
        Vector3::new(0.0, 0.0, -1.0), // -Z
    ];

    let up_dirs = [
        Vector3::new(0.0, -1.0, 0.0), // +X
        Vector3::new(0.0, -1.0, 0.0), // -X
        Vector3::new(0.0, 0.0, -1.0), // +Y
        Vector3::new(0.0, 0.0, 1.0),  // -Y
        Vector3::new(0.0, -1.0, 0.0), // +Z
        Vector3::new(0.0, -1.0, 0.0), // -Z
    ];

    let proj = cgmath::perspective(Deg(90.0), 1.0, 0.1, 250.0);

    std::array::from_fn(|i| {
        let view = Matrix4::look_at_rh(eye, eye + look_dirs[i], up_dirs[i]);

        let uniform = CameraUniform::from_mats(view, proj, eye);

        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("reflection camera uniform"),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC,
            contents: bytes_of(&uniform),
        })
    })
}

pub struct Probe {
    pub env: CubeTexture,
    pub colour_attachment: CubeTexture,
    pub binding_layout: wgpu::BindGroupLayout,
    pub binding: wgpu::BindGroup,
    pub reflection_graphics: wgpu::Buffer,
    pub runtime_graphics: wgpu::Buffer,
    pub render_graphics: wgpu::Buffer,
    pub depth: Depth,
    pub mips: u32,
    pub mipgen: MipCube,
    pub size: u32,
    pub irradiance: Irradiance,
}

impl Probe {
    pub fn new(
        device: &wgpu::Device,
        irradiance_src: Irradiance,
        camera_buff: &wgpu::Buffer,
        config: &SurfaceConfiguration,
        settings: &GraphicsSettings,
        sky: &CubeTexture,
    ) -> Self {
        let size = match settings.reflections {
            1 => 256,
            2 => 512,
            3 => 16,
            _ => 64,
        };
        let mips = (size as f32).log2().floor() as u32 + 1;
        let format = wgpu::TextureFormat::Rgba16Float;

        let env: CubeTexture;
        let colour_attachment: CubeTexture;
        let irradiance: Irradiance;
        if settings.reflections == 0 {
            env = sky.clone();
            colour_attachment = sky.clone();
            irradiance = irradiance_src;
        } else {
            env = CubeTexture::create_2d_texture(
                device,
                size,
                size,
                format,
                mips,
                wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::STORAGE_BINDING,
                Some("Reflection probe"),
                6,
                wgpu::TextureViewDimension::Cube,
            );
            colour_attachment = CubeTexture::create_2d_texture(
                device,
                size,
                size,
                format,
                1,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                Some("Colour attachment"),
                6,
                wgpu::TextureViewDimension::Cube,
            );
            irradiance = Irradiance::new(device);
        }

        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Env_Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let graphics_uniform = GraphicsSettings {
            shadows: 0,
            reflections: 0,
            upscale: 0,
            reflection_pass: 1,
        };
        let runtime_graphics = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Reflection render quality settings"),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            contents: bytes_of(settings),
        });
        let reflection_graphics = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Reflection render quality settings"),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_SRC,
            contents: bytes_of(&graphics_uniform),
        });
        let render_graphics = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Reflection render quality settings"),
            usage: wgpu::BufferUsages::UNIFORM
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            contents: bytes_of(settings),
        });

        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Env binding"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&env.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&irradiance.cube_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&sky.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&env.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: camera_buff.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: runtime_graphics.as_entire_binding(),
                },
            ],
        });

        let mut config_copy = config.clone();
        config_copy.width = size;
        config_copy.height = size;
        let depth = Depth::make_depth_texture(&device, &config_copy, "Reflections depth map");

        let mipgen = MipCube::new(device);

        Self {
            env,
            binding,
            binding_layout: layout,
            reflection_graphics,
            runtime_graphics,
            render_graphics,
            depth,
            colour_attachment,
            mips,
            mipgen,
            size,
            irradiance,
        }
    }
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sky_pipeline: &wgpu::RenderPipeline,
        light_pipeline: &wgpu::RenderPipeline,
        render_pipeline: &wgpu::RenderPipeline,
        world: &mut World,
        ray_tracing: &RayTracing,
        render_order: &RenderOrder,
        graphics: &GraphicsSettings,
        material_pool: &Vec<Material>,
    ) {
        if graphics.reflections != 0 && graphics.reflections != 3 {
            let command_encoder_descriptor = wgpu::CommandEncoderDescriptor {
                label: Some("Command Encoder"),
            };

            let mut command_encoder = device.create_command_encoder(&command_encoder_descriptor);

            let settings_size = std::mem::size_of::<GraphicsSettings>() as wgpu::BufferAddress;
            command_encoder.copy_buffer_to_buffer(
                &self.reflection_graphics,
                0,
                &self.runtime_graphics,
                0,
                settings_size,
            );

            let uni_size = std::mem::size_of::<CameraUniform>() as wgpu::BufferAddress;
            let uniforms = create_camera_uniforms(world.camera.position, device);
            for face in 0..6 {
                command_encoder.copy_buffer_to_buffer(
                    &uniforms[face],
                    0,
                    &world.camera_buffer,
                    0,
                    uni_size,
                );
                let face_view =
                    self.colour_attachment
                        .texture
                        .create_view(&wgpu::TextureViewDescriptor {
                            base_array_layer: face as u32,
                            base_mip_level: 0,
                            mip_level_count: Some(1),
                            array_layer_count: Some(1),
                            dimension: Some(wgpu::TextureViewDimension::D2),
                            ..Default::default()
                        });
                let colour_attachment = wgpu::RenderPassColorAttachment {
                    view: &face_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                };
                let label = format!("cubemap face {}", face);
                let render_pass_descriptor = wgpu::RenderPassDescriptor {
                    label: Some(&label),
                    color_attachments: &[Some(colour_attachment)],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.depth.view,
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
                    let mut render_pass =
                        command_encoder.begin_render_pass(&render_pass_descriptor);
                    render_pass.set_pipeline(&sky_pipeline);
                    render_pass.set_bind_group(0, &world.camera_bind_group, &[]);
                    render_pass.set_bind_group(1, &world.sky_binding, &[]);
                    render_pass.draw(0..4, 0..1);
                    use crate::models::DrawModel;
                    render_pass.set_pipeline(&render_pipeline);
                    for i in &render_order.objects {
                        let obj = world.objects.get(i).unwrap();
                        render_pass.draw_instances(
                            &obj,
                            0..obj.instances.len() as u32,
                            &self.binding,
                            &world.light_binding.as_ref().unwrap(),
                            &ray_tracing.shadow_map_binding.as_ref().unwrap(),
                            material_pool,
                        );
                    }
                    use crate::models::DrawLight;
                    render_pass.set_pipeline(&light_pipeline);
                    for i in &render_order.lights {
                        let light = world.lights.get(i).unwrap();
                        render_pass.draw_light_instances(
                            &light,
                            0..light.instances.len() as u32,
                            &world.camera_bind_group,
                        );
                    }
                    //transparent
                    //
                    //
                    for i in &render_order.transparent_lights {
                        let light = world.lights.get(i).unwrap();
                        render_pass.draw_light_instances(
                            &light,
                            0..light.instances.len() as u32,
                            &world.camera_bind_group,
                        );
                    }
                    render_pass.set_pipeline(&render_pipeline);
                    for i in &render_order.transparent_objects {
                        let obj = world.objects.get(i).unwrap();
                        render_pass.draw_instances(
                            &obj,
                            0..obj.instances.len() as u32,
                            &self.binding,
                            &world.light_binding.as_ref().unwrap(),
                            &ray_tracing.shadow_map_binding.as_ref().unwrap(),
                            material_pool,
                        );
                    }
                }
            }
            command_encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.colour_attachment.texture,
                    mip_level: 0,
                    origin: Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.env.texture,
                    mip_level: 0,
                    origin: Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: self.env.texture.width(),
                    height: self.env.texture.height(),
                    depth_or_array_layers: 6,
                },
            );

            self.mipgen.gen_mips(
                device,
                &mut command_encoder,
                &self.env.texture,
                &self.env.sampler,
                self.size,
                self.mips,
                128,
                16,
            );

            command_encoder.copy_buffer_to_buffer(
                &self.render_graphics,
                0,
                &self.runtime_graphics,
                0,
                settings_size,
            );

            self.irradiance.generate(
                device,
                &mut command_encoder,
                &self.env.texture,
                &self.env.sampler,
            );

            queue.submit(std::iter::once(command_encoder.finish()));
            let _ = device.poll(wgpu::MaintainBase::Wait);

            world
                .camera_uniform
                .update_view_proj(&world.camera, world.camera_proj);
            queue.write_buffer(&world.camera_buffer, 0, bytes_of(&world.camera_uniform));
        }
    }
}
