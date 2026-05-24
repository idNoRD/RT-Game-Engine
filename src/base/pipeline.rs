use super::material::Depth;
use crate::{base::material::Material, model::object::RawInstance};
use bytemuck::bytes_of;
use wgpu::{util::DeviceExt, DepthStencilState};

pub struct Pipeline<'a> {
    shader_filename: String,
    vertex_entry: String,
    fragment_entry: String,
    pixel_format: wgpu::TextureFormat,
    vertex_buffer_layouts: Vec<wgpu::VertexBufferLayout<'static>>,
    device: &'a wgpu::Device,
    bind_group_layouts: Vec<&'a wgpu::BindGroupLayout>,
    depth_testing: bool,
    blend: Option<wgpu::BlendState>,
}

impl<'a> Pipeline<'a> {
    pub fn new(device: &'a wgpu::Device) -> Self {
        Pipeline {
            shader_filename: "../shaders/shader.wgsl".to_string(),
            vertex_entry: "vs_main".to_string(),
            fragment_entry: "fs_main".to_string(),
            pixel_format: wgpu::TextureFormat::Rgba16Float,
            vertex_buffer_layouts: Vec::new(),
            device,
            bind_group_layouts: Vec::new(),
            depth_testing: true,
            blend: None,
        }
    }
    pub fn reset(&mut self) {
        self.vertex_buffer_layouts.clear();
        self.bind_group_layouts.clear();
    }
    pub fn add_vertex_buffer_layout(&mut self, layout: wgpu::VertexBufferLayout<'static>) {
        self.vertex_buffer_layouts.push(layout);
    }
    pub fn add_bind_group_layout(&mut self, layout: &'a wgpu::BindGroupLayout) {
        self.bind_group_layouts.push(layout);
    }
    pub fn set_depth_testing(&mut self, depth: bool) {
        self.depth_testing = depth;
    }
    pub fn set_shader_module(
        &mut self,
        shader_filename: &str,
        vertex_entry: &str,
        fragment_entry: &str,
    ) {
        self.shader_filename = shader_filename.to_string();
        self.vertex_entry = vertex_entry.to_string();
        self.fragment_entry = fragment_entry.to_string();
    }
    pub fn set_pixel_format(&mut self, pixel_format: wgpu::TextureFormat) {
        self.pixel_format = pixel_format;
    }
    pub fn set_blending(&mut self, blend: wgpu::BlendState) {
        self.blend = Some(blend);
    }
    pub fn build_pipeline(&mut self, label: &str) -> wgpu::RenderPipeline {
        let shader_source = match self.shader_filename.as_str() {
            "shader.wgsl" => include_str!("../shaders/shader.wgsl"),
            "light.wgsl" => include_str!("../shaders/light.wgsl"),
            "hdr.wgsl" => include_str!("../shaders/hdr.wgsl"),
            "sky.wgsl" => include_str!("../shaders/sky.wgsl"),
            "debug.wgsl" => include_str!("../shaders/debug.wgsl"),
            "cheap.wgsl" => include_str!("../shaders/cheap.wgsl"),
            _ => panic!("Unknown shader filename: {}", self.shader_filename),
        };
        let shader = wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        };
        let shader_module = self.device.create_shader_module(shader);
        let pipeline_layout_descripter = wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &self.bind_group_layouts,
            push_constant_ranges: &[],
        };
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&pipeline_layout_descripter);
        let render_targets = &[Some(wgpu::ColorTargetState {
            format: self.pixel_format,
            blend: self.blend,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let mut layouts = self.vertex_buffer_layouts.clone();
        layouts.push(RawInstance::desc());
        let render_pipeline_descriptor = wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),

            cache: None,

            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some(&self.vertex_entry),
                buffers: &self.vertex_buffer_layouts,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some(&self.fragment_entry),
                targets: render_targets,
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            depth_stencil: if self.depth_testing == true {
                Some(DepthStencilState {
                    format: Depth::DEPTH_FORMAT,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                })
            } else {
                Some(DepthStencilState {
                    format: Depth::DEPTH_FORMAT,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::Always,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                })
            },
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
        };
        let render_pipeline = self
            .device
            .create_render_pipeline(&render_pipeline_descriptor);
        self.reset();
        return render_pipeline;
    }
}
#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColourGrading {
    pub contrast: f32,
    pub exposure: f32,
    pub saturation: f32,

    pub tint: f32,
    pub temp: f32,

    pub viginette: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}
impl ColourGrading {
    pub fn _default() -> Self {
        ColourGrading {
            exposure: 1.0,
            contrast: 1.0,
            saturation: 1.0,
            tint: 0.0,
            temp: 0.0,
            viginette: 0.0,
            _pad0: 0.0,
            _pad1: 1.0,
        }
    }
}
pub struct HdrPipeline {
    pub pipeline: wgpu::RenderPipeline,
    pub bind_group: wgpu::BindGroup,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub width: u32,
    pub height: u32,
    pub layout: wgpu::BindGroupLayout,
    pub fx_uniform: ColourGrading,
    pub fx: wgpu::Buffer,
}
impl HdrPipeline {
    pub fn new(
        device: &wgpu::Device,
        config: &wgpu::SurfaceConfiguration,
        fx: ColourGrading,
    ) -> Self {
        let (width, height) = (config.width, config.height);
        let format = wgpu::TextureFormat::Rgba16Float;
        let (texture, view, sampler) = Material::create_2d_texture(
            device,
            width,
            height,
            format,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::STORAGE_BINDING,
            wgpu::FilterMode::Nearest,
            Some("Hdr::texture"),
        );
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Hdr::layout"),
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
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let fx_buff = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Colour effects"),
            contents: bytes_of(&fx),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let binding = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Hdr::binding"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: fx_buff.as_entire_binding(),
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Hdr Pipeline"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("hdr.wgsl Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/hdr.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Hdr_Pipeline"),
            layout: Some(&pipeline_layout),
            cache: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: config.format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
        });
        Self {
            pipeline,
            bind_group: binding,
            layout,
            texture,
            view,
            width,
            height,
            fx_uniform: fx,
            fx: fx_buff,
        }
    }
    pub fn resize_hdr(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let (texture, view, sampler) = Material::create_2d_texture(
            device,
            width,
            height,
            wgpu::TextureFormat::Rgba16Float,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::STORAGE_BINDING,
            wgpu::FilterMode::Nearest,
            Some("Hdr::texture"),
        );
        self.texture = texture;
        self.view = view;
        self.bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Hdr::bind_group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&self.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: self.fx.as_entire_binding(),
                },
            ],
        });
        self.width = width;
        self.height = height;
    }
    pub fn view_hdr(&self) -> &wgpu::TextureView {
        &self.view
    }
    pub fn process_hdr(&self, encoder: &mut wgpu::CommandEncoder, output: &wgpu::TextureView) {
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Hdr::process"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &output,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        render_pass.set_pipeline(&self.pipeline);
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}
