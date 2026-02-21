use std::cmp::min;

use wgpu::util::{BufferInitDescriptor, DeviceExt};

#[repr(C, align(16))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct MipMeta {
    src: u32,
    roughness: f32,
    max_samples: u32,
    min_samples: u32,
}

pub struct MipCube {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

impl MipCube {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/mipcube.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MipMap_generator"),
            entries: &[
                // Src env:
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                // Sampler for src:
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // Dst with mipmap
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                // metadata
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MipMap generator"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("MipMap Generator"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("create_mipmap"),
            compilation_options: Default::default(),
            cache: None,
        });
        return Self { pipeline, layout };
    }
    pub fn gen_mips(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        env: &wgpu::Texture,
        env_sampler: &wgpu::Sampler,
        base: u32,
        mips: u32,
        max_samples: u32,
        min_samples: u32,
    ) {
        for mip_n in 1..mips {
            let src_n = mip_n - 1;
            let src_view = env.create_view(&wgpu::TextureViewDescriptor {
                label: Some("env_cube_src_mip_view"),
                base_mip_level: src_n,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(6),
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            });
            let dst_view = env.create_view(&wgpu::TextureViewDescriptor {
                label: Some("env_cube_dst_mip_view"),
                base_mip_level: mip_n,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(6),
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            let meta = device.create_buffer_init(&BufferInitDescriptor {
                label: Some("Mip map metadata"),
                usage: wgpu::BufferUsages::UNIFORM,
                contents: bytemuck::bytes_of(&MipMeta {
                    src: src_n,
                    roughness: (mip_n as f32 / (mips as f32 - 1.0)),
                    max_samples,
                    min_samples,
                }),
            });
            let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("MipGen binding"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(env_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&dst_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: meta.as_entire_binding(),
                    },
                ],
            });
            let mip_size = base >> mip_n;
            let gs = 8;
            let gx = (mip_size + gs - 1) / gs;
            let gy = (mip_size + gs - 1) / gs;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("MipGen pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &binding, &[]);
                pass.dispatch_workgroups(gx, gy, 6);
            }
        }
    }
}

pub struct MipGen {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

impl MipGen {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/mipgen.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("MipMap_generator"),
            entries: &[
                // Src:
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Sampler for src:
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // Dst with mipmap
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // metadata
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("MipMap generator"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("MipMap Generator"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("create_mipmap"),
            compilation_options: Default::default(),
            cache: None,
        });
        return Self { pipeline, layout };
    }
    pub fn gen_mips(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::Texture,
        src_sampler: &wgpu::Sampler,
        mips: u32,
    ) {
        for mip_n in 1..mips {
            let src_n = mip_n - 1;
            let src_view = src.create_view(&wgpu::TextureViewDescriptor {
                label: Some("mipgen_src_view"),
                base_mip_level: src_n,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(1),
                dimension: Some(wgpu::TextureViewDimension::D2),
                ..Default::default()
            });
            let dst_view = src.create_view(&wgpu::TextureViewDescriptor {
                label: Some("mipgen_dst_view"),
                base_mip_level: mip_n,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(1),
                dimension: Some(wgpu::TextureViewDimension::D2),
                ..Default::default()
            });
            let meta = device.create_buffer_init(&BufferInitDescriptor {
                label: Some("Mip map metadata"),
                usage: wgpu::BufferUsages::UNIFORM,
                contents: bytemuck::bytes_of(&MipMeta {
                    src: src_n,
                    roughness: 0.0,
                    max_samples: 0,
                    min_samples: 0,
                }),
            });
            let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("MipGen binding"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(src_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&dst_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: meta.as_entire_binding(),
                    },
                ],
            });
            let mip_size = min(src.width(),src.height()) >> mip_n;
            let gs = 8;
            let gx = (mip_size + gs - 1) / gs;
            let gy = (mip_size + gs - 1) / gs;
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("MipGen pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &binding, &[]);
                pass.dispatch_workgroups(gx, gy, 1);
            }
        }
    }
}

#[derive(Clone)]
pub struct Irradiance {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    pub _texture: wgpu::Texture,
    pub storage_view: wgpu::TextureView,
    pub cube_view: wgpu::TextureView,
    pub res: u32,
}

impl Irradiance {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/irradiance.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Irradiance map generator"),
            entries: &[
                // Src env:
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                // Sampler for src:
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // Dst storage cube
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Irradiance map generator"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Irradiance map Generator"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("cs_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let res = 32;
        let txt = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Irradiance map"),
            size: wgpu::Extent3d {
                width: res,
                height: res,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let storage_view = txt.create_view(&wgpu::TextureViewDescriptor {
            label: Some("irradiance_storage_view"),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(6),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let cube_view = txt.create_view(&wgpu::TextureViewDescriptor {
            label: Some("irradiance_cube_view"),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(6),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        return Self {
            pipeline,
            layout,
            _texture: txt,
            storage_view,
            cube_view,
            res,
        };
    }
    pub fn generate(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_env: &wgpu::Texture,
        src_sampler: &wgpu::Sampler,
    ) {
        let src_view = src_env.create_view(&wgpu::TextureViewDescriptor {
            label: Some("env_cube_src_mip_view"),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(6),
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Irradiance generator bidnings"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&src_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.storage_view),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &binding, &[]);

            let gs = 8;
            let gx = (self.res + gs - 1) / gs;
            let gy = (self.res + gs - 1) / gs;

            pass.dispatch_workgroups(gx, gy, 6);
        }
    }
}
