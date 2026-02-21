pub struct Builder<'a> {
    entries: Vec<::wgpu::BindGroupEntry<'a>>,
    layout: Option<&'a wgpu::BindGroupLayout>,
    device: &'a wgpu::Device,
}

impl<'a> Builder<'a> {
    pub fn new(device: &'a wgpu::Device) -> Self {
        Builder {
            entries: Vec::new(),
            layout: None,
            device,
        }
    }
    fn reset(&mut self) {
        self.entries.clear();
    }

    pub fn set_layout(&mut self, layout: &'a wgpu::BindGroupLayout) {
        self.layout = Some(layout);
    }

    pub fn add_material(
        &mut self,
        view: &'a wgpu::TextureView,
        sampler: &'a wgpu::Sampler,
        norm_view: &'a wgpu::TextureView,
        pbr: &'a wgpu::Buffer,

    ) {
        self.entries.push(wgpu::BindGroupEntry {
            binding: self.entries.len() as u32,
            resource: wgpu::BindingResource::TextureView(view),
        });
        self.entries.push(wgpu::BindGroupEntry {
            binding: self.entries.len() as u32,
            resource: wgpu::BindingResource::Sampler(sampler),
        });
        self.entries.push(wgpu::BindGroupEntry {
            binding: self.entries.len() as u32,
            resource: wgpu::BindingResource::TextureView(norm_view),
        });
        self.entries.push(wgpu::BindGroupEntry {
            binding: self.entries.len() as u32,
            resource: wgpu::BindingResource::Sampler(sampler),
        });
        self.entries.push(wgpu::BindGroupEntry {
            binding: self.entries.len() as u32,
            resource: pbr.as_entire_binding(),
        });
    } /*
      pub fn add_buffer(&mut self, buffer: &'a wgpu::Buffer, offset: u64) {
          self.entries.push(wgpu::BindGroupEntry {
              binding: self.entries.len() as u32,
              resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                  buffer,
                  offset,
                  size: None,
              }),
          });
      }*/
    pub fn build(&mut self, label: &str) -> wgpu::BindGroup {
        let descriptor = wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: self.layout.unwrap(),
            entries: &self.entries,
        };
        let bind_group = self.device.create_bind_group(&descriptor);
        self.reset();
        bind_group
    }
}
