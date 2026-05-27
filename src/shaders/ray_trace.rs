use std::num::NonZeroU32;

use crate::base::material::{CubeTexture, Depth, Material};
use crate::base::pipeline::Pipeline;
use crate::model::models::{Vertex, VertexModel};
use crate::model::object;
use crate::player::chunks::{Chunk, ChunkSystem};
use crate::shaders::upscale::Upscaler;
use crate::{model::object::Object, player::chunks::AABB};
use crate::{GraphicsSettings, World};
use cgmath::{Matrix4, Vector3, Vector4};
use wgpu::util::DeviceExt;
use wgpu::{Origin3d, SurfaceConfiguration};

const MAX_TEXTURE_N: u32 = 64;

pub struct RayTracing {
    pub shadow_pipeline: wgpu::ComputePipeline,
    pub shadow: wgpu::Texture,
    pub shadow_view: wgpu::TextureView,
    pub shadow_map_binding: Option<wgpu::BindGroup>,
    pub shadow_map_binding_layout: wgpu::BindGroupLayout,
    pub shadow_map_sampler: wgpu::Sampler,
    pub chunking_system: ChunkSystem,

    pub binding0: Option<wgpu::BindGroup>,
    pub binding1: Option<wgpu::BindGroup>,
    pub binding2: Option<wgpu::BindGroup>,
    pub binding3: Option<wgpu::BindGroup>,

    pub texture_view_manager: TextureViewManager,

    layouts: [wgpu::BindGroupLayout; 5],

    pub meta: GpuMeta,
    pub meta_buffer: wgpu::Buffer,

    pub sdf_buffer: wgpu::Buffer,

    pub upscaler: Upscaler,
    pub depth_test: DepthScene,
    pub depth: Depth,
}

impl RayTracing {
    pub fn new(
        device: &wgpu::Device,
        settings: &GraphicsSettings,
        world_size: f32,
        sky: CubeTexture,
        reflection_layout: &wgpu::BindGroupLayout,
        config: &wgpu::SurfaceConfiguration,
    ) -> Self {
        let layouts = [
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group 0: Camera and tris"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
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
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group 1: Chunks"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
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
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group 2: Shadow and global"),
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
                        ty: wgpu::BindingType::StorageTexture {
                            access: wgpu::StorageTextureAccess::WriteOnly,
                            format: wgpu::TextureFormat::Rgba16Float,
                            view_dimension: wgpu::TextureViewDimension::D2,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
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
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group 3: Extra"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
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
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Group 4: Reflections"),
                entries: &[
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: Some(NonZeroU32::new(MAX_TEXTURE_N).unwrap()),
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: Some(NonZeroU32::new(MAX_TEXTURE_N).unwrap()),
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            }),
        ];
        let meta = GpuMeta {
            half_res: [2056, 1329],
            full_res: [4112, 2658],
            quality: *settings,
        };

        let mut config_copy = config.clone();
        config_copy.width = meta.half_res[0];
        config_copy.height = meta.half_res[1];
        let depth_test = DepthScene::new(device, &config_copy, reflection_layout);
        let depth = Depth::make_depth_texture(&device, &config_copy, "Depth testing");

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

        // Dummy far-away primitive so the buffer is never zero-length.
        // Shadow rays will never intersect it (center is 1e9 units away).
        let dummy_sdf = GpuSdfPrimitive {
            center:   [1e9, 1e9, 1e9],
            kind:     0,
            half_ext: [0.001, 0.001, 0.001],
            roughness: 0.5,
            color:    [0.0, 0.0, 0.0],
            metallic: 0.0,
        };
        let sdf_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("SDF primitives"),
            contents: bytemuck::cast_slice(&[dummy_sdf]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let upscaler = Upscaler::new(&device, meta);

        let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/shadows.wgsl"));
        let referenced_layouts = [
            &layouts[0],
            &layouts[1],
            &layouts[2],
            &layouts[3],
            &layouts[4],
        ];
        let shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Shadow Pipeline Layout"),
                bind_group_layouts: &referenced_layouts,
                push_constant_ranges: &[],
            });
        let shadow_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Shadow Pipeline"),
            layout: Some(&shadow_pipeline_layout),
            module: &shader,
            entry_point: Some("ray_trace"),
            compilation_options: Default::default(),
            cache: None,
        });

        let shadow_map_binding_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Shadow Map Binding"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: false },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                        count: None,
                    },
                ],
            });
        let shadow_map_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Shadow Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let chunking_system = ChunkSystem::new(world_size);

        let texture_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mipmap_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let texture_view_manager = TextureViewManager::new(
            layouts[4].clone(),
            sky.view.clone(),
            sky.sampler.clone(),
            texture_sampler,
        );

        Self {
            shadow_pipeline,
            shadow_view,
            shadow,
            shadow_map_binding: None,
            shadow_map_binding_layout,
            shadow_map_sampler,
            chunking_system,
            binding0: None,
            binding1: None,
            binding2: None,
            binding3: None,
            layouts,
            meta,
            meta_buffer,
            sdf_buffer,
            upscaler,
            texture_view_manager,
            depth_test,
            depth,
        }
    }
    fn pack_meta(texture_id: u32, roughness: f32, metallic: f32) -> u32 {
        let tex = texture_id & 0xFF;

        let rough = (roughness.clamp(0.0, 1.0) * 255.0) as u32;
        let metal = (metallic.clamp(0.0, 1.0) * 255.0) as u32;

        tex | (rough << 8) | (metal << 16)
    }
    pub fn gather_triangles(objects: &Vec<&Object>) -> Vec<GpuTri> {
        let local = true;
        let mut tris: Vec<GpuTri> = Vec::new();
        for obj in objects.into_iter() {
            let model = &obj.model;
            let vertices = &model._meta.verticies;
            let uv_coords = &model._meta.texture_coords;
            let indices = &model._meta.indicies;
            let mesh_ranges = &model._meta.mesh_ranges;
            if local {
                for mesh_range in mesh_ranges.iter() {
                    let start = mesh_range.index_start;
                    let end = start + mesh_range.index_count;
                    for idx in indices[start..end].chunks(3) {
                        if idx.len() == 3 {
                            let v0_local: [f32; 3] = vertices[idx[0] as usize].xyz().into();
                            let v1_local: [f32; 3] = vertices[idx[1] as usize].xyz().into();
                            let v2_local: [f32; 3] = vertices[idx[2] as usize].xyz().into();

                            let v0_vec = Vector3::from(v0_local);
                            let v1_vec = Vector3::from(v1_local);
                            let v2_vec = Vector3::from(v2_local);

                            let v0_homo = Vector4::new(v0_vec.x, v0_vec.y, v0_vec.z, 1.0);
                            let v1_homo = Vector4::new(v1_vec.x, v1_vec.y, v1_vec.z, 1.0);
                            let v2_homo = Vector4::new(v2_vec.x, v2_vec.y, v2_vec.z, 1.0);

                            let v0: [f32; 3] = [v0_homo.x, v0_homo.y, v0_homo.z];
                            let v1: [f32; 3] = [v1_homo.x, v1_homo.y, v1_homo.z];
                            let v2: [f32; 3] = [v2_homo.x, v2_homo.y, v2_homo.z];
                            tris.push(GpuTri {
                                v0,
                                v1,
                                v2,
                                meta: RayTracing::pack_meta(
                                    mesh_range.global_texture_index,
                                    mesh_range.roughness,
                                    mesh_range.metallic,
                                ),
                                uc0: uv_coords[idx[0] as usize][0],
                                vc0: uv_coords[idx[0] as usize][1],
                                uvc1: uv_coords[idx[1] as usize],
                                uvc2: uv_coords[idx[2] as usize],
                            });
                        }
                    }
                }
            } else {
                for instance in obj.instances.iter() {
                    let transform = Matrix4::from_translation(instance.position)
                        * Matrix4::from(instance.rotation);
                    for mesh_range in mesh_ranges.iter() {
                        let start = mesh_range.index_start;
                        let end = start + mesh_range.index_count;
                        for idx in indices[start..end].chunks(3) {
                            if idx.len() == 3 {
                                let v0_local: [f32; 3] = vertices[idx[0] as usize].xyz().into();
                                let v1_local: [f32; 3] = vertices[idx[1] as usize].xyz().into();
                                let v2_local: [f32; 3] = vertices[idx[2] as usize].xyz().into();

                                let v0_vec = Vector3::from(v0_local);
                                let v1_vec = Vector3::from(v1_local);
                                let v2_vec = Vector3::from(v2_local);

                                let v0_homo = Vector4::new(v0_vec.x, v0_vec.y, v0_vec.z, 1.0);
                                let v1_homo = Vector4::new(v1_vec.x, v1_vec.y, v1_vec.z, 1.0);
                                let v2_homo = Vector4::new(v2_vec.x, v2_vec.y, v2_vec.z, 1.0);

                                let v0_world = transform * v0_homo;
                                let v1_world = transform * v1_homo;
                                let v2_world = transform * v2_homo;

                                let v0: [f32; 3] = [v0_world.x, v0_world.y, v0_world.z];
                                let v1: [f32; 3] = [v1_world.x, v1_world.y, v1_world.z];
                                let v2: [f32; 3] = [v2_world.x, v2_world.y, v2_world.z];

                                tris.push(GpuTri {
                                    v0,
                                    v1,
                                    v2,
                                    meta: RayTracing::pack_meta(
                                        mesh_range.global_texture_index,
                                        mesh_range.roughness,
                                        mesh_range.metallic,
                                    ),
                                    uc0: uv_coords[idx[0] as usize][0],
                                    vc0: uv_coords[idx[0] as usize][1],
                                    uvc1: uv_coords[idx[1] as usize],
                                    uvc2: uv_coords[idx[2] as usize],
                                });
                            }
                        }
                    }
                }
            }
        }
        tris
    }
    pub fn create_shadow_bindings(
        &self,
        device: &wgpu::Device,
        camera_uniform: &wgpu::Buffer,
        tris: &wgpu::Buffer,
        chunks: &wgpu::Buffer,
        chunk_instances: &wgpu::Buffer,
        gloabl_instances: &wgpu::Buffer,
        lights: &wgpu::Buffer,
        bvh_nodes: &wgpu::Buffer,
        sdf: &wgpu::Buffer,
    ) -> [wgpu::BindGroup; 4] {
        let shadow_bindings = [
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Shadows Group 0"),
                layout: &self.layouts[0],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: camera_uniform.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: tris.as_entire_binding(),
                    },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Shadows Group 1"),
                layout: &self.layouts[1],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: chunks.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: chunk_instances.as_entire_binding(),
                    },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Shadows Group 2"),
                layout: &self.layouts[2],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&self.depth.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.shadow_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.meta_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: gloabl_instances.as_entire_binding(),
                    },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Shadows Group 3"),
                layout: &self.layouts[3],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: bvh_nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: sdf.as_entire_binding(),
                    },
                ],
            }),
        ];
        shadow_bindings
    }
    pub fn update_buffers(
        &self,
        device: &wgpu::Device,
        tris: &Vec<GpuTri>,
        chunks: &[Chunk; 25],
        chunk_instances: &Vec<u32>,
        gloabl_instances: &Vec<GpuInstance>,
        bvh_nodes: &Vec<BvhNode>,
    ) -> [wgpu::Buffer; 5] {
        let tri_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Triangle buffer"),
            contents: bytemuck::cast_slice(tris),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let chunk_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Chunk buffer"),
            contents: bytemuck::cast_slice(chunks),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let chunk_inst_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Chunk inst buffer"),
            contents: bytemuck::cast_slice(chunk_instances),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let global_inst_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Global inst buffer"),
            contents: bytemuck::cast_slice(gloabl_instances),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let bvh_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BVH buffer"),
            contents: bytemuck::cast_slice(bvh_nodes),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });
        [
            tri_buffer,
            chunk_buffer,
            chunk_inst_buffer,
            global_inst_buffer,
            bvh_buffer,
        ]
    }
    pub fn update(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        depth: &Depth,
        world: &World,
        reflections: &wgpu::BindGroup,
    ) {
        let shadow_width: u32 = self.meta.half_res[0];
        let shadow_height: u32 = self.meta.half_res[1];

        self.depth_test
            .step_(world, &mut self.depth, device, reflections, queue);
        let mut shadow_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Shadow compute"),
        });
        {
            let mut compute_pass =
                shadow_encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Shadow Compute"),
                    timestamp_writes: None,
                });
            compute_pass.set_pipeline(&self.shadow_pipeline);
            compute_pass.set_bind_group(0, &self.binding0, &[]);
            compute_pass.set_bind_group(1, &self.binding1, &[]);
            compute_pass.set_bind_group(2, &self.binding2, &[]);
            compute_pass.set_bind_group(3, &self.binding3, &[]);
            compute_pass.set_bind_group(4, &self.texture_view_manager.binding, &[]);
            compute_pass.dispatch_workgroups((shadow_width + 7) / 8, (shadow_height + 7) / 8, 1);
        }
        let _ = device.poll(wgpu::MaintainBase::WaitForSubmissionIndex(
            queue.submit(Some(shadow_encoder.finish())),
        ));

        //Upscale shadow map
        self.upscaler.create_bindings(
            &device,
            &self.shadow_view,
            &depth.view,
            &self.meta_buffer,
        );
        self.upscaler.dispatch(&device, &queue);
    }
}

pub struct DepthScene {
    pipeline: wgpu::RenderPipeline,
    depth_stencil: Depth,
    colour_attachment: wgpu::Texture,
}

impl DepthScene {
    pub fn new(
        device: &wgpu::Device,
        config: &SurfaceConfiguration,
        reflection_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let pipeline: wgpu::RenderPipeline;
        {
            let mut builder = Pipeline::new(&device);
            builder.add_vertex_buffer_layout(<VertexModel as Vertex>::desc());
            builder.add_vertex_buffer_layout(object::RawInstance::desc());
            builder.set_shader_module("cheap.wgsl", "vs_main", "fs_main");
            builder.set_pixel_format(wgpu::TextureFormat::Rgba8Unorm);
            builder.add_bind_group_layout(&reflection_layout);
            builder.set_depth_testing(true);
            builder.set_blending(wgpu::BlendState::ALPHA_BLENDING);
            pipeline = builder.build_pipeline("Cheap depth Render Pipeline");
        };
        let depth_stencil = Depth::make_depth_texture(device, config, "Depth stencil");
        let colour_attachment = device.create_texture(&wgpu::TextureDescriptor {
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            label: None,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
        });
        Self {
            pipeline,
            depth_stencil,
            colour_attachment,
        }
    }
    pub fn step_(
        &self,
        world: &World,
        depth_write: &mut Depth,
        device: &wgpu::Device,
        reflections: &wgpu::BindGroup,
        queue: &wgpu::Queue,
    ) {
        let mut command_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            ..Default::default()
        });
        let face_view = self
            .colour_attachment
            .create_view(&wgpu::TextureViewDescriptor {
                base_array_layer: 0,
                base_mip_level: 0,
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
        let render_pass_descriptor = wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(colour_attachment)],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_stencil.view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
        };

        {
            let mut render_pass = command_encoder.begin_render_pass(&render_pass_descriptor);
            render_pass.set_pipeline(&self.pipeline);
            render_pass.set_bind_group(0, reflections, &[]);
            for (_, obj) in &world.objects {
                render_pass.set_vertex_buffer(0, obj.model.meshes[0].vertex_buffer.slice(..));
                render_pass.set_index_buffer(
                    obj.model.meshes[0].index_buffer.slice(..),
                    wgpu::IndexFormat::Uint32,
                );
                render_pass.set_vertex_buffer(1, obj.instance_buffer.slice(..));
                for mesh in &obj.model.meshes {
                    render_pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
                    render_pass
                        .set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                    render_pass.draw_indexed(
                        0..mesh.elements_count,
                        0,
                        0u32..(obj.instances.len() as u32),
                    );
                }
            }
        }
        command_encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.depth_stencil._texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &depth_write._texture,
                mip_level: 0,
                origin: Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: depth_write._texture.width(),
                height: depth_write._texture.height(),
                depth_or_array_layers: 1,
            },
        );
        queue.submit(std::iter::once(command_encoder.finish()));
        let _ = device.poll(wgpu::MaintainBase::Wait);
    }
}

#[repr(C, align(16))]
#[derive(Clone, Debug, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTri {
    pub v0: [f32; 3],
    pub uc0: f32,
    pub v1: [f32; 3],
    pub vc0: f32,
    pub v2: [f32; 3],
    pub meta: u32,

    pub uvc1: [f32; 2],
    pub uvc2: [f32; 2],
}

#[repr(C, align(16))]
#[derive(Clone, Debug, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSdfPrimitive {
    pub center:   [f32; 3],
    pub kind:     u32,       // 0 = sphere, 1 = box, 2 = plane
    pub half_ext: [f32; 3], // sphere: radius; box: half-extents; plane: [offset, _, _]
    pub roughness: f32,
    pub color:    [f32; 3],
    pub metallic: f32,
}

pub fn create_display_binding(
    device: &wgpu::Device,
    texture: &wgpu::Texture,
    shadow_sampler: &wgpu::Sampler,
) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
    let shadow_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Shadow Binding"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                count: None,
            },
        ],
    });
    let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Display Shadow Map Bind Group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&shadow_sampler),
            },
        ],
    });
    (layout, shadow_bind_group)
}
pub fn create_debug_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
) -> wgpu::RenderPipeline {
    let debug_pipeline: wgpu::RenderPipeline;
    {
        let mut builder = Pipeline::new(&device);
        builder.set_shader_module("debug.wgsl", "vs_main", "fs_main");
        builder.set_pixel_format(wgpu::TextureFormat::Rgba16Float);
        builder.add_bind_group_layout(layout);
        builder.set_depth_testing(false);
        debug_pipeline = builder.build_pipeline("Debug Pipeline");
    }
    debug_pipeline
}

pub fn create_shadow_map_binding(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shadow_texture: &wgpu::Texture,
    shadow_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Shadow Map Bind Group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&shadow_texture.create_view(
                    &wgpu::TextureViewDescriptor {
                        label: Some("Shadow out"),
                        format: Some(wgpu::TextureFormat::Rgba16Float),
                        dimension: Some(wgpu::TextureViewDimension::D2),
                        ..Default::default()
                    },
                )),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(&shadow_sampler),
            },
        ],
    });
    shadow_bind_group
}
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuInstance {
    pub aabb: AABB,
    pub transform: [[f32; 4]; 4],
    pub rotation: [[f32; 4]; 4],
}

#[repr(C, align(16))]
#[derive(Debug, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BvhNode {
    min: [f32; 3],
    _padding0: f32,
    max: [f32; 3],
    _padding1: f32,
    pub is_leaf: u32,
    _padding2: u32,
    pub base_children: [u32; 2],
}
impl BvhNode {
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        BvhNode {
            min,
            _padding0: 0.0,
            max,
            _padding1: 1.0,
            is_leaf: 0,
            base_children: [0, 0],
            _padding2: 2,
        }
    }
    pub fn build_bvh_for_obj(
        ray_tracer: &mut RayTracing,
        id: u32,
        object: &Object,
    ) -> Result<(), u32> {
        let mut tris = RayTracing::gather_triangles(&vec![object]);
        tris.sort_by(|a, b| {
            let center_a = (Vector3::from(a.v0) + Vector3::from(a.v1) + Vector3::from(a.v2)) / 3.0;
            let center_b = (Vector3::from(b.v0) + Vector3::from(b.v1) + Vector3::from(b.v2)) / 3.0;
            center_a
                .x
                .partial_cmp(&center_b.x)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut bvh_nodes: Vec<BvhNode> = Vec::new();
        let mut tri_storage: Vec<GpuTri> = Vec::new();
        let root = BvhNode::build_bvh(&mut tris, &mut bvh_nodes, &mut tri_storage);

        for (idx, _) in object.instances.iter().enumerate() {
            if let Some(gpu_instance) = ray_tracer
                .chunking_system
                .instances
                .get_mut(&(id, idx as u32))
            {
                gpu_instance.aabb.root_bvh = root;
            }
        }

        ray_tracer.chunking_system.tris.insert(id, tri_storage);
        ray_tracer.chunking_system.bvh.insert(id, bvh_nodes);
        Ok(())
    }
    fn build_bvh(
        triangles: &mut [GpuTri],
        bvh_nodes: &mut Vec<BvhNode>,
        tri_storage: &mut Vec<GpuTri>,
    ) -> u32 {
        let mut aabb_min = Vector3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut aabb_max = Vector3::new(-f32::INFINITY, -f32::INFINITY, -f32::INFINITY);
        for tri in triangles.iter() {
            for v in [&tri.v0, &tri.v1, &tri.v2] {
                let cg_vec = Vector3::from(*v);
                aabb_min.x = aabb_min.x.min(cg_vec.x);
                aabb_min.y = aabb_min.y.min(cg_vec.y);
                aabb_min.z = aabb_min.z.min(cg_vec.z);
                aabb_max.x = aabb_max.x.max(cg_vec.x);
                aabb_max.y = aabb_max.y.max(cg_vec.y);
                aabb_max.z = aabb_max.z.max(cg_vec.z);
            }
        }
        const LEAF_LIMIT: usize = 4;
        if triangles.len() <= LEAF_LIMIT {
            let start_idx = tri_storage.len() as u32;
            tri_storage.extend_from_slice(triangles);
            let end_idx = tri_storage.len() as u32;
            let bvh = BvhNode {
                min: aabb_min.into(),
                _padding0: 0.0,
                max: aabb_max.into(),
                _padding1: 1.0,
                is_leaf: 1,
                base_children: [start_idx, end_idx],
                _padding2: 2,
            };
            let idx = bvh_nodes.len() as u32;
            bvh_nodes.push(bvh);
            return idx;
        }
        let extent = aabb_max - aabb_min;
        let split = if extent.x > extent.y && extent.x > extent.z {
            0
        } else if extent.y > extent.z {
            1
        } else {
            2
        };
        triangles.sort_by(|a, b| {
            let a0 = Vector3::from(a.v0);
            let a1 = Vector3::from(a.v1);
            let a2 = Vector3::from(a.v2);
            let b0 = Vector3::from(b.v0);
            let b1 = Vector3::from(b.v1);
            let b2 = Vector3::from(b.v2);
            let center_a = (a0 + a1 + a2) / 3.0;
            let center_b = (b0 + b1 + b2) / 3.0;
            let a_v = match split {
                0 => center_a.x,
                1 => center_a.y,
                _ => center_a.z,
            };
            let b_v = match split {
                0 => center_b.x,
                1 => center_b.y,
                _ => center_b.z,
            };
            a_v.partial_cmp(&b_v).unwrap_or(std::cmp::Ordering::Equal)
        });
        let midpoint = triangles.len() / 2;
        let (left_tris, right_tris) = triangles.split_at_mut(midpoint);

        let left_child = BvhNode::build_bvh(left_tris, bvh_nodes, tri_storage);
        let right_child = BvhNode::build_bvh(right_tris, bvh_nodes, tri_storage);

        let bvh = BvhNode {
            min: aabb_min.into(),
            _padding0: 0.0,
            max: aabb_max.into(),
            _padding1: 1.0,
            is_leaf: 0,
            base_children: [left_child, right_child],
            _padding2: 2,
        };
        let idx = bvh_nodes.len() as u32;
        bvh_nodes.push(bvh);
        idx
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuMeta {
    pub half_res: [u32; 2],
    pub full_res: [u32; 2],
    pub quality: GraphicsSettings,
}

pub struct TextureViewManager {
    pub binding: Option<wgpu::BindGroup>,
    pub layout: wgpu::BindGroupLayout,
    pub sky_view: wgpu::TextureView,
    pub sky_sampler: wgpu::Sampler,
    pub texture_sampler: wgpu::Sampler,
}

impl TextureViewManager {
    pub fn new(
        layout: wgpu::BindGroupLayout,
        sky_view: wgpu::TextureView,
        sky_sampler: wgpu::Sampler,
        texture_sampler: wgpu::Sampler,
    ) -> Self {
        Self {
            binding: None,
            layout,
            sky_view,
            sky_sampler,
            texture_sampler,
        }
    }

    pub fn update(&mut self, pool: &[Material], device: &wgpu::Device) {
        let dummy = device.create_texture(&wgpu::TextureDescriptor {
            format: wgpu::TextureFormat::R8Unorm,
            dimension: wgpu::TextureDimension::D2,
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            label: None,
            mip_level_count: 1,
            sample_count: 1,
            view_formats: &[],
        });
        let dummy_view = dummy.create_view(&wgpu::TextureViewDescriptor {
            ..Default::default()
        });
        let mut textures: [&wgpu::TextureView; MAX_TEXTURE_N as usize] =
            std::array::from_fn(|_| &dummy_view);
        let mut normals: [&wgpu::TextureView; MAX_TEXTURE_N as usize] = textures.clone();
        for (idx, mat) in pool.iter().enumerate() {
            if idx > MAX_TEXTURE_N as usize {
                panic!("NUMBER OF TEXTURES EXCEED THE MAXIMUM NUMBER OF TEXTURES PER BINDINGS");
            } else {
                textures[idx] = &mat.view;
                normals[idx] = &mat.normal_view;
            }
        }

        self.binding = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Texture pool binding"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.sky_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sky_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureViewArray(&textures),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureViewArray(&normals),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&self.texture_sampler),
                },
            ],
        }))
    }
}

pub struct SdfCompositor {
    pub pipeline: wgpu::ComputePipeline,
    pub pipeline_layout: wgpu::PipelineLayout,
    pub layouts: [wgpu::BindGroupLayout; 4],
    pub bind_group: Option<[wgpu::BindGroup; 4]>,
    pub time_buf: wgpu::Buffer,
    pub snake_segs_buf: wgpu::Buffer,
}

impl SdfCompositor {
    pub fn new(device: &wgpu::Device) -> Self {
        let layouts = [
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("SDF Group 0: Camera+Primitives+Lights"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: true },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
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
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("SDF Group 1: Depth"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            }),
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("SDF Group 2: HDR Output"),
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
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("SDF Group 3: Sky"),
                entries: &[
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
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            }),
        ];
        let time_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("SDF time uniform"),
            contents: bytemuck::cast_slice(&[0u32; 2]),  // [time as f32 bits, max_steps u32]
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        // 7 snakes × 12 segments × vec4<f32>: CPU-precomputed positions, no sin() on GPU
        let snake_segs_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("snake segment positions"),
            contents: bytemuck::cast_slice(&[[0.0f32; 4]; 84]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("SDF Composite Pipeline Layout"),
            bind_group_layouts: &[&layouts[0], &layouts[1], &layouts[2], &layouts[3]],
            push_constant_ranges: &[],
        });
        let shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/sdf_composite.wgsl"));
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("SDF Composite Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("sdf_composite"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            pipeline_layout,
            layouts,
            bind_group: None,
            time_buf,
            snake_segs_buf,
        }
    }

    /// Compile the pipeline from an in-memory WGSL source string.
    pub fn compile_from_source(&mut self, device: &wgpu::Device, source: &str) {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("sdf_composite (live)"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        self.pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("SDF Composite Pipeline (live)"),
            layout: Some(&self.pipeline_layout),
            module: &shader,
            entry_point: Some("sdf_composite"),
            compilation_options: Default::default(),
            cache: None,
        });
    }

    /// Reload from `src/shaders/sdf_composite.wgsl` on disk.
    /// Returns the loaded source on success so the caller can sync its copy.
    pub fn reload_pipeline(&mut self, device: &wgpu::Device) -> Option<String> {
        let source = match std::fs::read_to_string("src/shaders/sdf_composite.wgsl") {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[SDF] reload failed — can't read file: {}", e);
                return None;
            }
        };
        self.compile_from_source(device, &source);
        eprintln!("[SDF] shader reloaded ok");
        Some(source)
    }

    pub fn create_bindings(
        &mut self,
        device: &wgpu::Device,
        camera_buf: &wgpu::Buffer,
        sdf_buf: &wgpu::Buffer,
        lights_buf: &wgpu::Buffer,
        depth_view: &wgpu::TextureView,
        hdr_view: &wgpu::TextureView,
        sky_view: &wgpu::TextureView,
        sky_sampler: &wgpu::Sampler,
    ) {
        self.bind_group = Some([
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SDF Group 0"),
                layout: &self.layouts[0],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: camera_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: sdf_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.time_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.snake_segs_buf.as_entire_binding(),
                    },
                ],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SDF Group 1"),
                layout: &self.layouts[1],
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(depth_view),
                }],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SDF Group 2"),
                layout: &self.layouts[2],
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(hdr_view),
                }],
            }),
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SDF Group 3"),
                layout: &self.layouts[3],
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(sky_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(sky_sampler),
                    },
                ],
            }),
        ]);
    }

    pub fn update_sdf_group0(
        &mut self,
        device: &wgpu::Device,
        camera_buf: &wgpu::Buffer,
        sdf_buf: &wgpu::Buffer,
        lights_buf: &wgpu::Buffer,
    ) {
        if let Some(ref mut bindings) = self.bind_group {
            bindings[0] = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("SDF Group 0"),
                layout: &self.layouts[0],
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: camera_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: sdf_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lights_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.time_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.snake_segs_buf.as_entire_binding() },
                ],
            });
        }
    }

    pub fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, width: u32, height: u32) {
        let bindings = match &self.bind_group {
            Some(b) => b,
            None => return,
        };
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("SDF Composite Pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bindings[0], &[]);
        pass.set_bind_group(1, &bindings[1], &[]);
        pass.set_bind_group(2, &bindings[2], &[]);
        pass.set_bind_group(3, &bindings[3], &[]);
        pass.dispatch_workgroups((width + 7) / 8, (height + 7) / 8, 1);
    }
}
