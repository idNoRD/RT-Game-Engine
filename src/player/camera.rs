use bytemuck::{Pod, Zeroable};
use cgmath::{perspective, InnerSpace, Matrix4, Point3, Rad, SquareMatrix, Vector3, Zero};
use glfw::{Action, Key};
pub struct Camera {
    pub position: Point3<f32>,
    pub yaw: Rad<f32>,
    pub pitch: Rad<f32>,
    pub velocity: Vector3<f32>,
    pub jump: Jump,
    pub free_fly: bool,
}
#[derive(Debug)]
pub struct Jump {
    pub is_requested: bool,
    pub jump_buffer: u32,
    pub jump_buffer_limit: u32,
    pub cayote_time: u32,
    pub cayote_time_limit: u32,
}
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct CameraUniform {
    pub view_proj: [[f32; 4]; 4],
    pub view_pos: [f32; 4],
    pub view: [[f32; 4]; 4],
    pub inv_proj: [[f32; 4]; 4],
    pub inv_view: [[f32; 4]; 4],
}
pub struct CameraController {
    speed: f32,
    move_forward: bool,
    move_backward: bool,
    move_left: bool,
    move_right: bool,
    move_down: bool,
    rotation_h: f32,
    rotation_v: f32,
    sensitivity: f32,
    prev_mouse: (f32, f32),
    is_jump_requested: bool,
}
pub const OPENGL_TO_WGPU_MATRIX: cgmath::Matrix4<f32> = cgmath::Matrix4::new(
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 1.0,
);
impl CameraController {
    pub fn new(window: &glfw::Window, speed: f32, sensitivity: f32) -> Self {
        let (width, height) = window.get_size();
        Self {
            speed,
            move_forward: false,
            move_backward: false,
            move_left: false,
            move_right: false,
            move_down: false,
            rotation_h: 0.0,
            rotation_v: 0.0,
            sensitivity,
            prev_mouse: (width as f32 / 2.0, height as f32 / 2.0),
            is_jump_requested: false,
        }
    }
    pub fn process_camera_events(&mut self, window: &glfw::Window) -> bool {
        if window.get_cursor_mode() == glfw::CursorMode::Disabled {
            self.move_forward = window.get_key(Key::W) == Action::Press;
            self.move_backward = window.get_key(Key::S) == Action::Press;
            self.move_left = window.get_key(Key::A) == Action::Press;
            self.move_right = window.get_key(Key::D) == Action::Press;
            self.is_jump_requested = window.get_key(Key::Space) == Action::Press;
            self.move_down = window.get_key(Key::LeftShift) == Action::Press;
            let (mouse_x, mouse_y) = window.get_cursor_pos();
            let (prev_x, prev_y) = self.prev_mouse;
            let dx = mouse_x as f32 - prev_x;
            let dy = mouse_y as f32 - prev_y;
            self.prev_mouse = (mouse_x as f32, mouse_y as f32);
            self.rotation_h = dx;
            self.rotation_v = dy;
        }
        return true;
    }
    pub fn update_camera(&mut self, camera: &mut Camera) {
        camera.yaw += Rad(self.rotation_h * self.sensitivity);
        let two_pi = 2.0 * std::f32::consts::PI;
        camera.yaw =
            Rad((camera.yaw.0 + std::f32::consts::PI).rem_euclid(two_pi) - std::f32::consts::PI);
        camera.pitch -= Rad(self.rotation_v * self.sensitivity);
        const SAFE_PITCH: f32 = std::f32::consts::FRAC_PI_2 * (89.8 / 90.0);
        if camera.pitch < -Rad(SAFE_PITCH) {
            camera.pitch = -Rad(SAFE_PITCH);
        } else if camera.pitch > Rad(SAFE_PITCH) {
            camera.pitch = Rad(SAFE_PITCH);
        }

        let forward: Vector3<f32>;
        if camera.free_fly {
            forward = Vector3::new(
                camera.pitch.0.cos() * camera.yaw.0.cos(),
                camera.pitch.0.sin(),
                camera.pitch.0.cos() * camera.yaw.0.sin(),
            )
            .normalize();
        } else {
            forward = Vector3::new(camera.yaw.0.cos(), 0.0, camera.yaw.0.sin()).normalize();
        }
        let adjusted_forward = forward;
        let right = adjusted_forward.cross(Vector3::unit_y()).normalize();
        let mut velocity: Vector3<f32> = Vector3::zero();
        if self.move_forward {
            velocity += forward * self.speed;
        }
        if self.move_backward {
            velocity -= forward * self.speed;
        }
        if self.move_right {
            velocity += right * self.speed;
        }
        if self.move_left {
            velocity -= right * self.speed;
        }
        if self.is_jump_requested {
            velocity.y += self.speed;
            camera.jump.is_requested = true;
            camera.jump.jump_buffer = 0;
        } else {
            if camera.jump.jump_buffer > 50 {
                camera.jump.jump_buffer = 50;
            } else {
                camera.jump.jump_buffer += 1;
            }
        }
        if self.move_down {
            velocity.y -= self.speed;
        }
        camera.velocity = velocity;
    }
}
impl CameraUniform {
    pub fn new() -> Self {
        Self {
            view_proj: Matrix4::identity().into(),
            view_pos: [0.0; 4],
            view: Matrix4::identity().into(),
            inv_proj: Matrix4::identity().into(),
            inv_view: Matrix4::identity().into(),
        }
    }
    pub fn update_view_proj(&mut self, camera: &Camera, proj: Proj) {
        let forward = Vector3::new(
            camera.pitch.0.cos() * camera.yaw.0.cos(),
            camera.pitch.0.sin(),
            camera.pitch.0.cos() * camera.yaw.0.sin(),
        );
        let view_matrix = Matrix4::look_at_rh(
            camera.position,
            camera.position + forward,
            Vector3::unit_y(),
        );
        let proj_matrix = proj.calc_matrix();
        self.view_proj = (OPENGL_TO_WGPU_MATRIX * proj_matrix * view_matrix).into();
        self.view_pos = camera.position.to_homogeneous().into();
        self.view = Matrix4::look_at_rh(
            camera.position,
            camera.position + forward,
            Vector3::unit_y(),
        )
        .into();
        self.inv_proj = proj_matrix.invert().unwrap().into();
        self.inv_view = view_matrix.invert().unwrap().into();
    }
    pub fn from_mats(view: Matrix4<f32>, proj: Matrix4<f32>, eye: Point3<f32>) -> Self {
        let view_proj: [[f32;4];4] = (OPENGL_TO_WGPU_MATRIX * proj * view).into();
        Self {
            view_proj: view_proj,
            view_pos: [eye.x, eye.y, eye.z, 1.0],
            view: view.into(),
            inv_proj: proj.invert().unwrap().into(),
            inv_view: view.invert().unwrap().into(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Proj {
    pub aspect: f32,
    pub fov: f32,
    pub znear: f32,
    pub zfar: f32,
}
impl Proj {
    pub fn new(width: u32, height: u32, fov: f32, znear: f32, zfar: f32) -> Self {
        Self {
            aspect: width as f32 / height as f32,
            fov,
            znear,
            zfar,
        }
    }
    pub fn resize(&mut self, width: u32, height: u32) {
        self.aspect = width as f32 / height as f32;
    }
    pub fn calc_matrix(&self) -> Matrix4<f32> {
        perspective(
            Rad(self.fov.to_radians()),
            self.aspect,
            self.znear,
            self.zfar,
        )
    }
}
