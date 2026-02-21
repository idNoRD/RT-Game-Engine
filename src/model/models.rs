use crate::base::material::PBR;
use crate::shaders::mipgen::MipGen;
use crate::{base::material::Material, shaders::light::Light};
use anyhow::anyhow;
use bytemuck::{Pod, Zeroable};
use gltf::material::AlphaMode;
use gltf::{image as gltfImg, mesh::Mode};
use rapier3d::na::Point3 as RapPoint3;
use std::collections::HashMap;
use std::{env::current_dir, mem, ops::Range};
use wgpu::util::DeviceExt;

use super::object::Object;
pub trait Vertex {
    fn desc() -> wgpu::VertexBufferLayout<'static>;
}
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VertexModel {
    pub position: [f32; 3],
    pub texture_coords: [f32; 2],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub bitangent: [f32; 3],
}
#[derive(Clone, Debug)]
pub struct ObjMesh {
    pub vertex_buffer: wgpu::Buffer,
    pub index_buffer: wgpu::Buffer,
    pub elements_count: u32,
    pub material: Option<usize>,
}
#[derive(Clone, Debug)]
pub struct MetaData {
    pub _name: String,
    pub verticies: Vec<RapPoint3<f32>>,
    pub indicies: Vec<u32>,
    pub mesh_ranges: Vec<MeshRange>,
    pub texture_coords: Vec<[f32;2]>,
}
pub struct Model {
    pub meshes: Vec<ObjMesh>,
    pub _meta: MetaData,
}
#[derive(Clone)]
pub struct BinaryTexture {
    pub diffuse: Vec<u8>,
    pub width: u32,
    pub height: u32,
}
#[derive(Clone, Debug)]
pub struct MeshRange {
    pub index_start: usize,
    pub index_count: usize,
    pub global_texture_index: u32,
    pub roughness: f32,
    pub metallic: f32,
}
impl Model {
    pub fn load_model(
        file: &str,
        folder: &str,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        mesh_only: bool,
        register: &mut HashMap<String, usize>,
        pool: &mut Vec<Material>,
    ) -> anyhow::Result<Model> {
        println!("Loading {}", file);

        let mut path = current_dir().unwrap();
        path.push("src/model");
        path.push(folder);
        path.push(file);
        let (docs, buffers, images) = gltf::import(path).unwrap();

        //textures

        let mut texture_pool: HashMap<String, BinaryTexture> = HashMap::new();
        for (img, data) in docs.images().zip(images.iter()) {
            let name = img
                .name()
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("image_{}.png", img.index()));

            let (width, height) = (data.width, data.height);
            let rgba = match data.format {
                gltfImg::Format::R8G8B8A8 => data.pixels.clone(),
                gltfImg::Format::R8G8B8 => {
                    let mut out = Vec::with_capacity((width * height * 4) as usize);
                    for p in data.pixels.chunks(3) {
                        out.extend_from_slice(p);
                        out.push(255);
                    }
                    out
                }
                _ => {
                    let dyn_img = image::load_from_memory(&data.pixels)?;
                    dyn_img.to_rgba8().into_raw()
                }
            };
            texture_pool.insert(
                name,
                BinaryTexture {
                    diffuse: rgba,
                    width,
                    height,
                },
            );
        }

        // meshes:

        let mut v_total: Vec<RapPoint3<f32>> = Vec::new();
        let mut idx_total: Vec<u32> = Vec::new();
        let mut mesh_ranges: Vec<MeshRange> = Vec::new();
        let mut meshes: Vec<ObjMesh> = Vec::new();
        let mut materials: Vec<usize> = Vec::new();
        let mut v_offset = 0u32;
        let mut uv_total: Vec<[f32;2]> = Vec::new();

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Texture mip map encoder"),
        });
        let mipgen = MipGen::new(device);

        for mesh in docs.meshes() {
            for prim in mesh.primitives() {
                //only for tri based meshes
                //may require triangulate modifier in blender
                if prim.mode() != Mode::Triangles {
                    continue;
                }

                let reader = prim.reader(|b| Some(&buffers[b.index()]));

                let positions: Vec<[f32; 3]> = reader
                    .read_positions()
                    .ok_or_else(|| anyhow!("Tri has no POSITION"))?
                    .collect();

                let normals: Vec<[f32; 3]> = reader
                    .read_normals()
                    .map(|n| n.collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0, 1.0]; positions.len()]);

                let texcoords: Vec<[f32; 2]> = reader
                    .read_tex_coords(0)
                    .map(|tc| tc.into_f32().collect())
                    .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

                let mut vertices: Vec<VertexModel> = positions
                    .iter()
                    .enumerate()
                    .map(|(i, p)| VertexModel {
                        position: *p,
                        texture_coords: [texcoords[i][0], 1.0 - texcoords[i][1]],
                        normal: normals[i],
                        tangent: [0.0; 3],
                        bitangent: [0.0; 3],
                    })
                    .collect();

                // Indices
                let indices: Vec<u32> = if let Some(ind) = reader.read_indices() {
                    ind.into_u32().collect()
                } else {
                    (0..vertices.len() as u32).collect()
                };

                let mut tri_included = vec![0u32; vertices.len()];

                for c in indices.chunks(3) {
                    if c.len() < 3 {
                        continue;
                    }
                    let v0 = vertices[c[0] as usize];
                    let v1 = vertices[c[1] as usize];
                    let v2 = vertices[c[2] as usize];

                    let pos0: cgmath::Vector3<_> = v0.position.into();
                    let pos1: cgmath::Vector3<_> = v1.position.into();
                    let pos2: cgmath::Vector3<_> = v2.position.into();

                    let uv0: cgmath::Vector2<_> = v0.texture_coords.into();
                    let uv1: cgmath::Vector2<_> = v1.texture_coords.into();
                    let uv2: cgmath::Vector2<_> = v2.texture_coords.into();

                    let delta_pos1 = pos1 - pos0;
                    let delta_pos2 = pos2 - pos0;

                    let delta_uv1 = uv1 - uv0;
                    let delta_uv2 = uv2 - uv0;

                    let denom = delta_uv1.x * delta_uv2.y - delta_uv1.y * delta_uv2.x;
                    let r = if denom.abs() > 1e-8 { 1.0 / denom } else { 0.0 };

                    let tangent = (delta_pos1 * delta_uv2.y - delta_pos2 * delta_uv1.y) * r;
                    let bitangent = (delta_pos2 * delta_uv1.x - delta_pos1 * delta_uv2.x) * -r;

                    for &idx in c {
                        let vi = &mut vertices[idx as usize];
                        vi.tangent = (tangent + cgmath::Vector3::from(vi.tangent)).into();
                        vi.bitangent = (bitangent + cgmath::Vector3::from(vi.bitangent)).into();
                        tri_included[idx as usize] += 1;
                    }
                }

                for (i, n) in tri_included.into_iter().enumerate() {
                    if n == 0 {
                        continue;
                    }
                    let denom = 1.0 / n as f32;
                    let v = &mut vertices[i];
                    v.tangent = (cgmath::Vector3::from(v.tangent) * denom).into();
                    v.bitangent = (cgmath::Vector3::from(v.bitangent) * denom).into();
                }

                // material linking

                let material = prim.material();

                let raw_pbr = material.pbr_metallic_roughness();
                let alpha = match material.alpha_mode() {
                    AlphaMode::Opaque => 1.0,
                    _ => material.pbr_metallic_roughness().base_color_factor()[3],
                };
                let pbr = PBR {
                    roughness: raw_pbr.roughness_factor(),
                    metallic: raw_pbr.metallic_factor(),
                    alpha,
                    _padding: 0.0,
                };
                let mat_name = material
                    .name()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("material_{}", material.index().unwrap_or(0)));

                // img texture
                let mut diffuse_name = mat_name.clone();
                if let Some(tex) = material.pbr_metallic_roughness().base_color_texture() {
                    let img_index = tex.texture().source().index();
                    let img = docs.images().nth(img_index).unwrap();
                    diffuse_name = img
                        .name()
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("image_{}.png", img_index));
                }

                // normal texture
                let normal_name = if let Some(norm_tex) = material.normal_texture() {
                    let img_index = norm_tex.texture().source().index();
                    let img = docs.images().nth(img_index).unwrap();
                    img.name()
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| format!("image_{}.png", img_index))
                } else {
                    "flatMap.png".to_string()
                };

                // buffers
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("{file:?} Vertex Buffer")),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });

                let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("{file:?} Index Buffer")),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                });
                let mut global_material_id = 0;
                if !mesh_only {
                    // Materials have string handles to prevent duplication
                    // "materialName-objectFile-vertexCount"
                    let material_code = format!("{}-{}-{}", diffuse_name, file, vertices.len());
                    println!("Added material: {}", material_code);
                    if let Some(mat_index) = register.get(&material_code) {
                        materials.push(*mat_index);
                        global_material_id = *mat_index;
                    } else {
                        let mat_id = pool.len();
                        register.insert(material_code, mat_id);
                        pool.push(Material::new(
                            &diffuse_name,
                            &normal_name,
                            device,
                            queue,
                            layout,
                            true,
                            texture_pool.get(&diffuse_name).cloned(),
                            texture_pool.get(&normal_name).cloned(),
                            pbr,
                            &mipgen,
                            &mut encoder,
                        ));
                        materials.push(mat_id);
                        global_material_id = mat_id;
                    }
                }

                // metadata
                let index_start = idx_total.len();
                v_total.extend(
                    vertices
                        .iter()
                        .map(|v| RapPoint3::new(v.position[0], v.position[1], v.position[2])),
                );
                let mut texture_coords: Vec<[f32;2]> = Vec::new();
                for v in vertices.iter() {
                    texture_coords.push(v.texture_coords);
                }
                uv_total.extend(texture_coords);
                idx_total.extend(indices.iter().map(|i| i + v_offset));
                v_offset += vertices.len() as u32;

                mesh_ranges.push(MeshRange {
                    index_start,
                    index_count: indices.len(),
                    global_texture_index: global_material_id as u32,
                    roughness: pbr.roughness,
                    metallic: pbr.metallic,
                });
                println!("{} has {} triangles", file, indices.len() / 3);

                meshes.push(ObjMesh {
                    vertex_buffer,
                    index_buffer,
                    elements_count: indices.len() as u32,
                    material: Some(global_material_id),
                });
            }
        }

        queue.submit(std::iter::once(encoder.finish()));
        let _ = device.poll(wgpu::MaintainBase::Wait);

        let _meta = MetaData {
            _name: file.to_string(),
            verticies: v_total,
            indicies: idx_total,
            mesh_ranges,
            texture_coords: uv_total,
        };

        Ok(Model {
            meshes,
            _meta,
        })
    }
}
impl Vertex for VertexModel {
    fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: mem::size_of::<VertexModel>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 3]>() as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 5]>() as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 8]>() as wgpu::BufferAddress,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: mem::size_of::<[f32; 11]>() as wgpu::BufferAddress,
                    shader_location: 4,
                    format: wgpu::VertexFormat::Float32x3,
                },
            ],
        }
    }
}
pub trait DrawModel<'a> {
    fn draw_instances(
        &mut self,
        obj: &'a Object,
        instances: Range<u32>,
        env_binding: &'a wgpu::BindGroup,
        light_binding: &'a wgpu::BindGroup,
        shadow_map_binding: &'a wgpu::BindGroup,
        material_pool: &'a Vec<Material>,
    );
}
impl<'a, 'b> DrawModel<'b> for wgpu::RenderPass<'a>
where
    'b: 'a,
{
    fn draw_instances(
        &mut self,
        obj: &'b Object,
        instances: Range<u32>,
        env_binding: &'a wgpu::BindGroup,
        light_binding: &'a wgpu::BindGroup,
        shadow_map_binding: &'a wgpu::BindGroup,
        material_pool: &'a Vec<Material>,
    ) {
        self.set_vertex_buffer(0, obj.model.meshes[0].vertex_buffer.slice(..));
        self.set_index_buffer(
            obj.model.meshes[0].index_buffer.slice(..),
            wgpu::IndexFormat::Uint32,
        );
        self.set_vertex_buffer(1, obj.instance_buffer.slice(..));
        self.set_bind_group(1, light_binding, &[]);
        self.set_bind_group(2, shadow_map_binding, &[]);
        self.set_bind_group(3, env_binding, &[]);
        for mesh in &obj.model.meshes {
            self.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            self.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            self.set_bind_group(
                0,
                &material_pool[mesh.material.unwrap()].bind_group,
                &[],
            );
            self.draw_indexed(0..mesh.elements_count, 0, instances.to_owned());
        }
    }
}

pub trait DrawLight<'a> {
    fn draw_light_instances(
        &mut self,
        light: &'a Light,
        instances: Range<u32>,
        camera_bind_group: &'a wgpu::BindGroup,
    );
}
impl<'a, 'b> DrawLight<'b> for wgpu::RenderPass<'a>
where
    'b: 'a,
{
    fn draw_light_instances(
        &mut self,
        light: &'b Light,
        instances: Range<u32>,
        camera_bind_group: &'a wgpu::BindGroup,
    ) {
        self.set_vertex_buffer(0, light.vertex_buffer.slice(..));
        self.set_vertex_buffer(1, light.instance_buffer.slice(..));
        self.set_index_buffer(light.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
        self.set_bind_group(0, camera_bind_group, &[]);
        self.draw_indexed(0..light.elements_count, 0, instances);
    }
}
