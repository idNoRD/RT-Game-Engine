use crate::shaders::ray_trace::GpuMeta;

pub struct Upscaler {
    pub pipeline: wgpu::ComputePipeline,
    pub bind_group_layouts: [wgpu::BindGroupLayout; 3],
    pub bind_group: Option<[wgpu::BindGroup; 3]>,
    pub meta: GpuMeta,
    pub out_texture: wgpu::Texture,
    pub out: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    pub factor: u32,
}

impl Upscaler {
    pub fn new(device: &wgpu::Device, meta: GpuMeta) -> Self {
        let layouts = [
            &device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group 0: In"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::ReadOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            }),
            &device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group 1: Depth"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            }),
            &device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group 2: Out"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                }],
            }),
        ];
        let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/upscale.wgsl"));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Upscaling pipeline layout"),
            bind_group_layouts: &layouts,
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Upscaling pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("upscale"),
            compilation_options: Default::default(),
            cache: None,
        });
        let out_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Upscaled image"),
            size: wgpu::Extent3d {
                width: meta.full_res[0],
                height: meta.full_res[1],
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
        let out = out_texture.create_view(&wgpu::TextureViewDescriptor {
            ..Default::default()
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shadow Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let fact: u32;
        match meta.quality.shadows {
            0 => fact = 2,
            1 => fact = 4,
            2 => fact = 2,
            3 => fact = 1,
            _ => fact = 8
        }

        return Self {
            pipeline,
            bind_group_layouts: layouts.map(|f| f.clone()),
            bind_group: None,
            meta,
            out_texture,
            out,
            sampler,
            factor: fact,
        };
    }
    pub fn create_upscaled_texture(&mut self, device: &wgpu::Device, meta: GpuMeta) {
        self.meta = meta;
        let out_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Upscaled image"),
            size: wgpu::Extent3d {
                width: meta.full_res[0],
                height: meta.full_res[1],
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
        let out = out_texture.create_view(&wgpu::TextureViewDescriptor {
            ..Default::default()
        });

        self.out_texture = out_texture;
        self.out = out;
    }
    pub fn create_bindings(
        &mut self,
        device: &wgpu::Device,
        low_res: &wgpu::TextureView,
        low_res_sampler: &wgpu::Sampler,
        depth: &wgpu::TextureView,
        depth_sampler: &wgpu::Sampler,
        meta: &wgpu::Buffer,
    ) {
        let bindings = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Group 0: In"),
                layout: &self.bind_group_layouts[0],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(low_res),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(low_res_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: meta.as_entire_binding(),
                    },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Group 1: Depth"),
                layout: &self.bind_group_layouts[1],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(depth),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(depth_sampler),
                    },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Group 2: Out"),
                layout: &self.bind_group_layouts[2],
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.out),
                }],
            }),
        ];
        self.bind_group = Some(bindings);
    }
    pub fn dispatch(&self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let bindings = self.bind_group.as_ref().unwrap();

        let full = (self.meta.full_res[0], self.meta.full_res[1]);

        let g = (8, 8);
        let gx = (full.0 + (g.0 - 1)) / g.0;
        let gy = (full.1 + (g.1 - 1)) / g.1;

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Upscaler"),
        });
        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Bilateral Upscaling pass"),
                timestamp_writes: None,
            });
            compute_pass.set_pipeline(&self.pipeline);
            compute_pass.set_bind_group(0, &bindings[0], &[]);
            compute_pass.set_bind_group(1, &bindings[1], &[]);
            compute_pass.set_bind_group(2, &bindings[2], &[]);
            compute_pass.dispatch_workgroups(gx, gy, 1);
        }
        let _ = device.poll(wgpu::MaintainBase::WaitForSubmissionIndex(
            queue.submit(Some(encoder.finish())),
        ));
    }
}
