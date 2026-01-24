use cgmath::{
    InnerSpace, Matrix4, Point3, Quaternion, Vector2, Vector3, Vector4,
};
use std::collections::HashMap;

use crate::{
    model::object::Object,
    shaders::ray_trace::{BvhNode, GpuInstance, GpuTri},
};
use rapier3d::prelude::nalgebra::Point3 as RapPoint3;

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Chunk {
    coord: [f32; 2],
    min: [f32; 2],
    max: [f32; 2],
    pub instances_start: u32,
    pub instances_count: u32,
    valid: u32,
    _padding: u32,
    _padding2: u32,
    _padding3: u32,
}
impl Chunk {
    fn new(coord: Vector2<f32>, chunk_size: f32) -> Self {
        let hc = chunk_size / 2.0;
        let min_x = coord.x - hc;
        let min_z = coord.y - hc;
        Chunk {
            coord: [coord.x, coord.y],
            min: [min_x, min_z],
            max: [coord.x + hc, coord.y + hc],
            instances_start: 0,
            instances_count: 0,
            valid: 1,
            _padding: 7,
            _padding2: 7,
            _padding3: 8,
        }
    }
}

#[derive(Debug)]
pub struct ChunkSystem {
    pub chunks: [(Chunk, Vec<(u32, u32)>); 25],
    pub instances: HashMap<(u32, u32), GpuInstance>,
    pub bvh: HashMap<u32, Vec<BvhNode>>,
    pub tris: HashMap<u32, Vec<GpuTri>>,
}

impl ChunkSystem {
    pub fn new(world_size: f32) -> Self {
        let grid_length = 5;
        let half_world = world_size / 2.0;
        let chunk_size = world_size / grid_length as f32;
        let chunks = std::array::from_fn(|i| {
            let gx = (i % grid_length) as f32;
            let gy = (i / grid_length) as f32;

            let x = -half_world + (chunk_size * 0.5) + gx * chunk_size;
            let y = -half_world + (chunk_size * 0.5) + gy * chunk_size;
            (Chunk::new(Vector2::new(x, y), chunk_size), Vec::new())
        });
        ChunkSystem {
            chunks,
            instances: HashMap::new(),
            bvh: HashMap::new(),
            tris: HashMap::new(),
        }
    }
    pub fn add_obj(&mut self, object: &Object, key: u32) {
        for (id, inst) in object.instances.iter().enumerate() {
            let transform = Matrix4::from_translation(inst.position);
            let rotation = Matrix4::from(inst.rotation);
            let model = transform * rotation;
            let aabb = AABB::from_vertices(&object.model._meta.verticies, model);
            self.instances.insert(
                (key, id as u32),
                GpuInstance {
                    aabb,
                    transform: transform.into(),
                    rotation: rotation.into(),
                },
            );
            self.assign_chunk(&(key, id as u32));
        }
    }
    fn assign_chunk(&mut self, key: &(u32, u32)) {
        for (_, instances) in self.chunks.iter_mut() {
            instances.retain(|i| i != key);
        }
        if let Some(inst) = self.instances.get(key) {
            let aabb = inst.aabb;

            for (chunk, inst) in self.chunks.iter_mut() {
                let inst_min = [aabb.min[0], aabb.min[2]];
                let inst_max = [aabb.max[0], aabb.max[2]];

                let overlap_x = chunk.min[0] <= inst_max[0] && chunk.max[0] >= inst_min[0];
                let overlap_y = chunk.min[1] <= inst_max[1] && chunk.max[1] >= inst_min[1];
                if overlap_x && overlap_y {
                    if !inst.contains(key) {
                        inst.push(*key);
                    }
                }
            }
        }
    }
    pub fn update_instance(
        &mut self,
        object: &Object,
        position: Vector3<f32>,
        rotation: Quaternion<f32>,
        key: &(u32, u32),
    ) {
        let transform_matrix = Matrix4::from_translation(position);
        let rotation_matrix = Matrix4::from(rotation);
        let model_matrix = transform_matrix * rotation_matrix;
        let vertices = &object.model._meta.verticies;
        let aabb = AABB::from_vertices(vertices, model_matrix);

        if let Some(inst) = self.instances.get_mut(key) {
            let mut updated_aabb = aabb;
            updated_aabb.root_bvh = inst.aabb.root_bvh;
            updated_aabb.bvh_offset = inst.aabb.bvh_offset;
            updated_aabb.tri_offset = inst.aabb.tri_offset;
            inst.aabb = updated_aabb;
            inst.transform = transform_matrix.into();
            inst.rotation = rotation_matrix.into();
        } else {
            self.instances.insert(
                *key,
                GpuInstance {
                    aabb,
                    transform: transform_matrix.into(),
                    rotation: rotation_matrix.into(),
                },
            );
        }
        self.assign_chunk(key);
    }
    fn is_chunk_visible(
        chunk: &Chunk,
        view_proj: &Matrix4<f32>,
        camera_pos: &Vector3<f32>,
    ) -> bool {
        let corners = [
            [chunk.min[0], chunk.min[1]],
            [chunk.min[0], chunk.max[1]],
            [chunk.max[0], chunk.min[1]],
            [chunk.max[0], chunk.max[1]],
        ];
        for corner in corners.iter() {
            let world = Point3::new(corner[0], camera_pos.y, corner[1]);
            let view_world = view_proj * world.to_homogeneous();
            if view_world.w.abs() < 0.00001 {
                continue;
            }
            let ndc = view_world.truncate() / view_world.w;
            if ndc.x >= -1.0 && ndc.x <= 1.0 && ndc.z >= 0.0 && ndc.z <= 1.0 {
                return true;
            }
        }
        false
    }
    pub fn construct_chunk_instances(
        &mut self,
        camera_pos: &Vector3<f32>,
        camera_proj: &Matrix4<f32>,
        //-> (Vec<chunks used>, Vec<instance register>, Vec<The actual instances>,)
    ) -> (Vec<u32>, Vec<u32>, Vec<((u32, u32), GpuInstance)>) {
        //let chunk_length = self.chunk_size;
        // Vec<(chunk index, dst to chunk, the chunk)>
        let mut included: Vec<(u32, f32, &mut Chunk)> = self
            .chunks
            .iter_mut()
            .enumerate()
            .filter_map(|(index, (chunk, _))| {
                let center = Vector3::new(
                    (chunk.min[0] + chunk.max[0]) * 0.5,
                    camera_pos.y,
                    (chunk.min[1] + chunk.max[1]) * 0.5,
                );
                let dst_to_chunk = (center - camera_pos).magnitude();
                let visible = ChunkSystem::is_chunk_visible(chunk, camera_proj, camera_pos);
                if visible || dst_to_chunk <= 400.0 {
                    chunk.valid = 1;
                    Some((index as u32, dst_to_chunk, chunk))
                } else {
                    chunk.valid = 0;
                    chunk.instances_start = 0;
                    chunk.instances_count = 0;
                    None
                }
            })
            .collect();
        included.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut register: Vec<u32> = Vec::new();
        let mut instances: Vec<((u32, u32), GpuInstance)> = Vec::new();
        let mut instance_map: HashMap<(u32, u32), u32> = HashMap::new();
        let included_indices: Vec<u32> = included.iter().map(|(index, _, _)| *index).collect();
        for index in &included_indices {
            let start = register.len();
            let count = self.chunks[*index as usize].1.len();
            self.chunks[*index as usize].0.instances_start = start as u32;
            self.chunks[*index as usize].0.instances_count = count as u32;
            for idx in &self.chunks[*index as usize].1 {
                if let Some(inst) = self.instances.get(idx) {
                    let inst_idx = *instance_map.entry(*idx).or_insert_with(|| {
                        instances.push((*idx, *inst));
                        (instances.len() - 1) as u32
                    });
                    register.push(inst_idx);
                }
            }
        }
        (included_indices, register, instances)
    }

    pub fn collect_bvh(
        &mut self,
        instances: &mut Vec<((u32, u32), GpuInstance)>,
    ) -> (Vec<BvhNode>, Vec<GpuTri>) {
        let mut indicies: Vec<usize> = (0..instances.len()).collect();
        indicies.sort_by_key(|&i| instances[i].0 .0);

        let mut disposable = instances.clone();
        disposable.sort_by_key(|(key, _)| key.0);

        let mut bvh_nodes: Vec<BvhNode> = vec![BvhNode::new([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])];
        let mut gpu_tris: Vec<GpuTri> = Vec::new();

        let mut current_obj: Option<u32> = None;
        let mut current_bvh_nodes: Vec<BvhNode> = Vec::new();
        let mut current_tris: Vec<GpuTri> = Vec::new();

        let mut offset = 1u32;
        let mut tri_offset = 0u32;

        for (idx, (key, _)) in disposable.iter().enumerate() {
            if current_obj != Some(key.0) {

                if current_obj.is_some() {
                    if !current_bvh_nodes.is_empty() {
                        bvh_nodes.extend(&current_bvh_nodes);
                        offset += current_bvh_nodes.len() as u32;
                    }
                    if !current_tris.is_empty() {
                        gpu_tris.extend(&current_tris);
                        tri_offset += current_tris.len() as u32;
                    }
                }

                current_bvh_nodes = self.bvh.get(&key.0).cloned().unwrap_or_default();
                current_tris = self.tris.get(&key.0).cloned().unwrap_or_default();
                current_obj = Some(key.0);
            }

            instances[indicies[idx]].1.aabb.bvh_offset = offset;
            instances[indicies[idx]].1.aabb.tri_offset = tri_offset;

            if let Some(prev_inst) = self.instances.get_mut(&*key) {
                prev_inst.aabb.bvh_offset = offset;
                prev_inst.aabb.tri_offset = tri_offset;
            }
        }

        if current_obj.is_some() {
            if !current_bvh_nodes.is_empty() {
                bvh_nodes.extend(&current_bvh_nodes);
            }
            if !current_tris.is_empty() {
                gpu_tris.extend(&current_tris);
            }
        }
        (bvh_nodes, gpu_tris)
    }
}

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct AABB {
    position: [f32; 3],
    _padding0: f32,
    pub min: [f32; 3],
    _padding1: f32,
    pub max: [f32; 3],
    _padding2: f32,
    pub root_bvh: u32,
    pub bvh_offset: u32,
    pub tri_offset: u32,
    _padding3: u32,
}
impl AABB {
    pub fn _new() -> Self {
        let min = [f32::INFINITY, f32::INFINITY, f32::INFINITY];
        let max = [-f32::INFINITY, -f32::INFINITY, -f32::INFINITY];
        AABB {
            position: [0.0, 0.0, 0.0],
            _padding0: 0.0,
            min,
            _padding1: 1.0,
            max,
            _padding2: 2.0,
            root_bvh: 0,
            bvh_offset: 0,
            tri_offset: 0,
            _padding3: 3,
        }
    }
    pub fn from_vertices(vertices: &[RapPoint3<f32>], model_matrix: Matrix4<f32>) -> Self {
        let mut min = Vector3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
        let mut max = Vector3::new(-f32::INFINITY, -f32::INFINITY, -f32::INFINITY);

        for &vertex in vertices {
            let local = Vector4::new(vertex.x, vertex.y, vertex.z, 1.0);
            let world = (model_matrix * local).truncate();
            min.x = min.x.min(world.x);
            min.y = min.y.min(world.y);
            min.z = min.z.min(world.z);
            max.x = max.x.max(world.x);
            max.y = max.y.max(world.y);
            max.z = max.z.max(world.z);
        }

        let center = (min + max) * 0.5;

        AABB {
            position: [center.x, center.y, center.z],
            _padding0: 0.0,
            min: [min.x, min.y, min.z],
            _padding1: 1.0,
            max: [max.x, max.y, max.z],
            _padding2: 2.0,
            root_bvh: 0,
            bvh_offset: 0,
            tri_offset: 0,
            _padding3: 3,
        }
    }
}
