use anyhow::{anyhow, Result};
use cgmath::{InnerSpace, Vector3};
use image::ImageBuffer;
use std::cmp::min;
use std::env::current_dir;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::Extent3d;

use crate::model::models::BinaryTexture;
use crate::shaders::mipgen::{self, Irradiance, MipGen};

use super::bind_group;
#[derive(Clone, Debug)]
pub struct Material {
    pub bind_group: wgpu::BindGroup,
    pub view: wgpu::TextureView,
    pub normal_view: wgpu::TextureView,
}

#[repr(C, align(16))]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct PBR {
    pub roughness: f32,
    pub metallic: f32,
    pub alpha: f32,
    pub _padding: f32,
}
pub struct Depth {
    pub _texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub _sampler: wgpu::Sampler,
}
pub fn load_binary(file: &str) -> Result<Vec<u8>, anyhow::Error> {
    let mut filepath = current_dir().unwrap();
    filepath.push(file);
    let filepath = filepath.into_os_string().into_string().unwrap();
    let data =
        std::fs::read(&filepath).map_err(|e| anyhow!("Failed to load binary '{}': {}", file, e))?;
    Ok(data)
}
pub struct SimpleTexture {
    pub texture: wgpu::Texture,
    pub converted: ImageBuffer<image::Rgba<u8>, Vec<u8>>,
    pub dimensions: (u32, u32),
    pub texture_size: Extent3d,
}

fn srgb_to_linear_u8(v: u8) -> u8 {
    let srgb = v as f32 / 255.0;
    let linear = if srgb <= 0.04045 {
        srgb / 12.92
    } else {
        ((srgb + 0.055) / 1.055).powf(2.4)
    };
    (linear.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

fn convert_albedo_to_linear(buffer: &mut ImageBuffer<image::Rgba<u8>, Vec<u8>>) {
    for pixel in buffer.pixels_mut() {
        pixel.0[0] = srgb_to_linear_u8(pixel.0[0]);
        pixel.0[1] = srgb_to_linear_u8(pixel.0[1]);
        pixel.0[2] = srgb_to_linear_u8(pixel.0[2]);
    }
}

pub fn load_txt(
    bin: Vec<u8>,
    device: &wgpu::Device,
    filename: &str,
    rgba: bool,
    size: Option<(u32, u32)>,
    decode_srgb: bool,
) -> (SimpleTexture, u32) {
    let mut converted: ImageBuffer<image::Rgba<_>, Vec<_>>;
    let dimensions: (u32, u32);
    if rgba {
        converted = ImageBuffer::from_raw(size.unwrap().0, size.unwrap().1, bin).unwrap();
        dimensions = converted.dimensions();
    } else {
        let loaded_image = image::load_from_memory(&bin).unwrap();
        converted = loaded_image.to_rgba8();
        dimensions = converted.dimensions();
    }
    if decode_srgb {
        convert_albedo_to_linear(&mut converted);
    }
    let texture_size = wgpu::Extent3d {
        width: dimensions.0,
        height: dimensions.1,
        depth_or_array_layers: 1,
    };
    let mip_level_count = (min(dimensions.0, dimensions.1) as f32).log2().floor() as u32 + 1;
    let texture_descriptor = wgpu::TextureDescriptor {
        label: Some(filename),
        size: texture_size,
        mip_level_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[wgpu::TextureFormat::Rgba8Unorm],
    };
    let texture = device.create_texture(&texture_descriptor);
    (
        SimpleTexture {
            texture,
            converted,
            dimensions,
            texture_size,
        },
        mip_level_count,
    )
}
impl Material {
    pub fn new(
        filename: &str,
        norm_filename: &str,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        from_binary: bool,
        binary_texture: Option<BinaryTexture>,
        binary_normal: Option<BinaryTexture>,
        pbr: PBR,
        mipgen: &MipGen,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Self {
        let texture: SimpleTexture;
        let norm_texture: SimpleTexture;
        let mips: u32;
        let norm_mips: u32;
        if from_binary {
            let binary_texture = binary_texture.unwrap();
            if let Some(binary_normal) = binary_normal {
                (norm_texture,norm_mips) = load_txt(
                    binary_normal.diffuse,
                    &device,
                    norm_filename,
                    true,
                    Some((binary_normal.width, binary_normal.height)),
                    false,
                );
            } else {
                (norm_texture,norm_mips) = load_txt(
                    load_binary("src/img/flatMap.png").unwrap(),
                    &device,
                    norm_filename,
                    false,
                    None,
                    false,
                );
            }
            (texture,mips) = load_txt(
                binary_texture.diffuse,
                &device,
                filename,
                true,
                Some((binary_texture.width, binary_texture.height)),
                true,
            );
        } else {
            let bytes = load_binary(&filename).unwrap();
            let norm_bytes = load_binary(&norm_filename).unwrap();
            (texture,mips) = load_txt(bytes, device, filename, false, None, true);
            (norm_texture,norm_mips) = load_txt(norm_bytes, device, norm_filename, false, None, false);
        }
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &texture.converted,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * texture.dimensions.0),
                rows_per_image: Some(texture.dimensions.1),
            },
            texture.texture_size,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &norm_texture.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &norm_texture.converted,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * norm_texture.dimensions.0),
                rows_per_image: Some(norm_texture.dimensions.1),
            },
            norm_texture.texture_size,
        );

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            min_filter: wgpu::FilterMode::Linear,
            mag_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        mipgen.gen_mips(device, encoder, &texture.texture, &sampler,mips);
        mipgen.gen_mips(device, encoder, &norm_texture.texture, &sampler, norm_mips);
        let view = texture.texture.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: 0,
            mip_level_count: Some(mips),
            ..Default::default()
        });

        let normal_view = norm_texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: 0,
                mip_level_count: Some(norm_mips),
                ..Default::default()
            });

        let pbr_buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: Some("PBR settings"),
            contents: bytemuck::cast_slice(&[pbr]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let mut builder = bind_group::Builder::new(device);
        builder.set_layout(layout);
        builder.add_material(&view, &sampler, &normal_view, &pbr_buffer);
        let bind_group = builder.build(filename);

        Material {
            bind_group,
            view,
            normal_view,
        }
    }
    pub fn create_2d_texture(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
        filter: wgpu::FilterMode,
        label: Option<&str>,
    ) -> (wgpu::Texture, wgpu::TextureView, wgpu::Sampler) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label,
            format: Some(format),
            dimension: Some(wgpu::TextureViewDimension::D2),
            aspect: wgpu::TextureAspect::All,
            base_mip_level: 0,
            mip_level_count: None,
            base_array_layer: 0,
            array_layer_count: None,
            usage: Some(usage),
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: filter,
            min_filter: filter,
            mipmap_filter: wgpu::FilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 100.0,
            compare: None,
            anisotropy_clamp: 1,
            border_color: None,
        });
        (texture, view, sampler)
    }
}

impl Depth {
    pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
    pub fn make_depth_texture(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        label: &str,
    ) -> Depth {
        let size = wgpu::Extent3d {
            width: config.width.max(1),
            height: config.height.max(1),
            depth_or_array_layers: 1,
        };
        let desc = wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Depth::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        };
        let _texture = device.create_texture(&desc);
        let view = _texture.create_view(&wgpu::TextureViewDescriptor::default());
        let _sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            lod_min_clamp: 0.0,
            lod_max_clamp: 100.0,
            ..Default::default()
        });
        Depth {
            _texture,
            view,
            _sampler,
        }
    }
}

#[derive(Clone)]
pub struct CubeTexture {
    pub texture: wgpu::Texture,
    pub sampler: wgpu::Sampler,
    pub view: wgpu::TextureView,
}
impl CubeTexture {
    pub fn create_2d_texture(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
        mip_level_count: u32,
        usage: wgpu::TextureUsages,
        label: Option<&str>,
        depth_or_array_layers: u32,
        texture_view_dimension: wgpu::TextureViewDimension,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label,
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label,
            dimension: Some(texture_view_dimension),
            array_layer_count: Some(depth_or_array_layers),
            ..Default::default()
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        Self {
            texture,
            sampler,
            view,
        }
    }
}
pub struct HdrLoader {
    src_format: wgpu::TextureFormat,
    dst_format: wgpu::TextureFormat,
    layout: wgpu::BindGroupLayout,
    compute_pipeline: wgpu::ComputePipeline,
}
impl HdrLoader {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader =
            device.create_shader_module(wgpu::include_wgsl!("../shaders/equirectangular.wgsl"));
        let src_format = wgpu::TextureFormat::Rgba32Float;
        let dst_format = wgpu::TextureFormat::Rgba16Float;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Equirectangular_HDR_loader"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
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
                        format: dst_format,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Equirectangular Pipeline"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Equirectangular Pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("compute_equirect_to_cubemap"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            compute_pipeline,
            layout,
            dst_format,
            src_format,
        }
    }
    pub fn from_equirectangular_img(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        file: &str,
        folder: &str,
        dst_size: u32,
        label: Option<&str>,
    ) -> Result<(CubeTexture, Vector3<f32>, [f32; 3], Irradiance)> {
        let mut path = current_dir().unwrap();
        path.push("src/model");
        path.push(folder);
        path.push(file);
        let bin = std::fs::read(&path)
            .map_err(|e| anyhow!("Failed to find texture '{:?}': {}", path, e))?;
        let data = bytemuck::cast_slice(&bin);
        let img = image::load_from_memory_with_format(data, image::ImageFormat::Hdr)?;
        let (height, width) = (img.height(), img.width());
        let buffer = img.to_rgba32f();
        let raw_pixels = buffer.as_raw();
        let (dir, color) = find_sun(raw_pixels, width, height);
        let src = CubeTexture::create_2d_texture(
            device,
            width,
            height,
            self.src_format,
            1,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            Some("sky src"),
            1,
            wgpu::TextureViewDimension::D2,
        );
        queue.write_texture(
            wgpu::TexelCopyTextureInfoBase {
                texture: &src.texture,
                aspect: wgpu::TextureAspect::All,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
            },
            bytemuck::cast_slice(raw_pixels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * std::mem::size_of::<[f32; 4]>() as u32),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let mip_level_count = (dst_size as f32).log2().floor() as u32 + 1;
        let dst = CubeTexture::create_2d_texture(
            device,
            dst_size,
            dst_size,
            self.dst_format,
            mip_level_count,
            wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            label,
            6,
            wgpu::TextureViewDimension::Cube,
        );
        let view = dst.texture.create_view(&wgpu::TextureViewDescriptor {
            label,
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            array_layer_count: Some(6),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            ..Default::default()
        });
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
        {
            let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label,
                ..Default::default()
            });
            let work_num = (dst_size + 15) / 16;
            compute_pass.set_pipeline(&self.compute_pipeline);
            compute_pass.set_bind_group(0, &binding, &[]);
            compute_pass.dispatch_workgroups(work_num, work_num, 6);
        }
        let mipgen = mipgen::MipCube::new(&device);
        mipgen.gen_mips(
            &device,
            &mut encoder,
            &dst.texture,
            &dst.sampler,
            dst_size,
            mip_level_count,
            1024,
            64,
        );

        let irradience = Irradiance::new(&device);
        irradience.generate(&device, &mut encoder, &dst.texture, &dst.sampler);

        queue.submit([encoder.finish()]);
        Ok((dst, dir, color, irradience))
    }
}
fn find_sun(pixels: &Vec<f32>, width: u32, height: u32) -> (Vector3<f32>, [f32; 3]) {
    let mut max_brightness: f32 = 0.0;
    let mut sun_uv: (u32, u32) = (0, 0);
    let mut sun_color: [f32; 3] = [0.0; 3];
    for x in 0..width {
        for y in 0..height {
            let px_idx = ((y * width + x) * 4) as usize;
            let px = &pixels[px_idx..(px_idx + 4)];
            let px_color = normalize_color([px[0], px[1], px[2]]);
            let brightness = px_color[0] + px_color[1] + px_color[2];
            if brightness > max_brightness {
                max_brightness = brightness;
                sun_uv = (x, y);
                sun_color = [px_color[0], px_color[1], px_color[2]];
            }
        }
    }
    let sun_intensity = 1.0;
    let sun_color = [
        sun_color[0] * sun_intensity,
        sun_color[1] * sun_intensity,
        sun_color[2] * sun_intensity,
    ];
    let u = sun_uv.0 as f32 / width as f32;
    let v = sun_uv.1 as f32 / height as f32;
    let theta = u * std::f32::consts::TAU - std::f32::consts::PI;
    let phi = v * std::f32::consts::PI;
    let dir = cgmath::Vector3::new(phi.sin() * theta.cos(), phi.cos(), phi.sin() * theta.sin());
    println!("Sun color: {:?}", sun_color);
    (dir.normalize(), sun_color)
}
fn normalize_color(color: [f32; 3]) -> [f32; 3] {
    let max_component = color[0].max(color[1]).max(color[2]).max(0.000001);
    let norm = [
        color[0] / max_component,
        color[1] / max_component,
        color[2] / max_component,
    ];
    norm
}
