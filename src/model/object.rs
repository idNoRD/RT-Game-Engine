use bytemuck::{Pod, Zeroable};
use cgmath::{Matrix3, Matrix4, Quaternion, Vector3};
use rapier3d::prelude::RigidBodyHandle;
use std::mem;
use wgpu::VertexBufferLayout;
use super::models::Model;
pub struct Object {
    pub model: Model,
    pub instances: Vec<ObjectInstance>,
    pub instance_buffer: wgpu::Buffer,
}
#[derive(Debug)]
pub struct ObjectInstance {
    pub position: Vector3<f32>,
    pub rotation: Quaternion<f32>,
    pub body_handle: RigidBodyHandle,
    pub last_position: Vector3<f32>,
    pub last_rotation: Quaternion<f32>,
}
#[repr(C, align(16))]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct RawInstance {
    model: [[f32; 4]; 4],
    normal: [[f32; 3]; 3],
    _padding: [f32;3],
}
impl Object {
    /*
    pub fn create_instance_buffer(&self, device: &wgpu::Device,) -> wgpu::Buffer {
        let instance_data: Vec<RawInstance> = self.instances.iter().map(ObjectInstance::raw).collect();
        return device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Object Instance Buffer"),
            contents: bytemuck::cast_slice(&instance_data),
            usage: wgpu::BufferUsages::VERTEX,
        })
    }*/
}
impl RawInstance {
    pub fn desc() -> VertexBufferLayout<'static> {
        VertexBufferLayout {
            array_stride: mem::size_of::<RawInstance>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 5,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 4]>() as wgpu::BufferAddress,
                    shader_location: 6,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 8]>() as wgpu::BufferAddress,
                    shader_location: 7,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 12]>() as wgpu::BufferAddress,
                    shader_location: 8,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 16]>() as wgpu::BufferAddress,
                    shader_location: 9,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 19]>() as wgpu::BufferAddress,
                    shader_location: 10,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 22]>() as wgpu::BufferAddress,
                    shader_location: 11,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 25]>() as wgpu::BufferAddress,
                    shader_location: 12,
                    format: wgpu::VertexFormat::Float32,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 26]>() as wgpu::BufferAddress,
                    shader_location: 13,
                    format: wgpu::VertexFormat::Float32,
                },
            ],
        }
    }
}
impl ObjectInstance {
    pub fn raw(&self) -> RawInstance {
        let rotation = Matrix4::from(self.rotation);
        let translation = Matrix4::from_translation(self.position);
        let model = translation * rotation;
        return RawInstance {
            model: model.into(),
            normal: Matrix3::from(self.rotation).into(),
            _padding: [0.0,1.0, 2.0]
        };
    }
}
