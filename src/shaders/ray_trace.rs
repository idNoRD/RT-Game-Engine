use crate::player::chunks::{Chunk, ChunkSystem};
use crate::base::pipeline::Pipeline;
use crate::{model::object::Object, player::chunks::AABB};
use cgmath::{Matrix4, Vector3, Vector4};
use wgpu::util::DeviceExt;

#[repr(C, align(16))]
#[derive(Clone, Debug, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuTri {
    pub v0: [f32; 3],
    _padding_0: f32,
    pub v1: [f32; 3],
    _padding_1: f32,
    pub v2: [f32; 3],
    _padding_2: f32,
}
pub fn gather_triangles(objects: &Vec<&Object>) -> Vec<GpuTri> {
    let local = true;
    let mut tris: Vec<GpuTri> = Vec::new();
    for obj in objects.into_iter() {
        let model = &obj.model;
        let vertices = &model._meta.verticies;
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
                            _padding_1: 1.0,
                            _padding_2: 2.0,
                            _padding_0: 0.0,
                        });
                    }
                }
            }
        } else {
            for instance in obj.instances.iter() {
                let transform =
                    Matrix4::from_translation(instance.position) * Matrix4::from(instance.rotation);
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
                                _padding_1: 1.0,
                                _padding_2: 2.0,
                                _padding_0: 0.0,
                            });
                        }
                    }
                }
            }
        }
    }
    tris
}
pub fn create_shadow_layouts(device: &wgpu::Device) -> [wgpu::BindGroupLayout; 4] {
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
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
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
            ],
        }),
    ];
    layouts
}
pub fn create_shadow_bindings(
    layouts: &[wgpu::BindGroupLayout; 4],
    device: &wgpu::Device,
    camera_uniform: &wgpu::Buffer,
    tris: &wgpu::Buffer,
    chunks: &wgpu::Buffer,
    chunk_instances: &wgpu::Buffer,
    texture_view: &wgpu::TextureView,
    meta: &wgpu::Buffer,
    gloabl_instances: &wgpu::Buffer,
    lights: &wgpu::Buffer,
    bvh_nodes: &wgpu::Buffer,
) -> [wgpu::BindGroup; 4] {
    let shadow_bindings = [
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadows Group 0"),
            layout: &layouts[0],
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
            layout: &layouts[1],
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
            layout: &layouts[2],
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: gloabl_instances.as_entire_binding(),
                },
            ],
        }),
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Shadows Group 3"),
            layout: &layouts[3],
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: bvh_nodes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: lights.as_entire_binding(),
                },
            ],
        }),
    ];
    shadow_bindings
}
pub fn update_buffers(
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

pub fn create_compute_shadow_pipeline(
    device: &wgpu::Device,
    binding_layouts: &[&wgpu::BindGroupLayout; 4],
) -> wgpu::ComputePipeline {
    let shader = device.create_shader_module(wgpu::include_wgsl!("../shaders/shadows.wgsl"));
    let shadow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Shadow Pipeline Layout"),
        bind_group_layouts: binding_layouts,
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
    shadow_pipeline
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
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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
    is_on_flag: &wgpu::Buffer,
) -> wgpu::BindGroup {
    let shadow_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Shadow Map Bind Group"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: is_on_flag.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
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
                binding: 2,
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
        chunk_system: &mut ChunkSystem,
        id: u32,
        object: &Object,
    ) -> Result<(), u32> {
        let mut tris = gather_triangles(&vec![object]);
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
            if let Some(gpu_instance) = chunk_system.instances.get_mut(&(id, idx as u32)) {
                gpu_instance.aabb.root_bvh = root;
            }
        }

        chunk_system.tris.insert(id, tri_storage);
        chunk_system.bvh.insert(id, bvh_nodes);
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
}
