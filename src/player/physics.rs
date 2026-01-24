use cgmath::{Deg, Point3, Quaternion, Vector3};
use rapier3d::{
    na::{Isometry3, Quaternion as RapierQuat, Translation3, UnitQuaternion, Vector3 as RapVec3},
    parry::query::ShapeCastOptions,
    prelude::*,
};

use crate::{model::models::MetaData, ColliderType};

use super::camera::Camera;

pub struct Physics {
    pub rigid_bodies: RigidBodySet,
    pub colliders: ColliderSet,
    pub pipeline: PhysicsPipeline,
    pub gravity: RapVec3<f32>,
    pub params: IntegrationParameters,
    pub broad_phase: DefaultBroadPhase,
    pub narrow_phase: NarrowPhase,
    pub impulse_joints: ImpulseJointSet,
    pub multi_joints: MultibodyJointSet,
    pub ccd: CCDSolver,
    pub islands: IslandManager,
    pub query_pipeline: QueryPipeline,
}
// Todo!! Configure custom params
// Todo!! Configure custom event handler
impl Physics {
    pub fn new() -> Self {
        Self {
            rigid_bodies: RigidBodySet::new(),
            colliders: ColliderSet::new(),
            pipeline: PhysicsPipeline::new(),
            gravity: vector![0.0, -9.81, 0.0],
            params: IntegrationParameters::default(),
            broad_phase: DefaultBroadPhase::new(),
            narrow_phase: NarrowPhase::new(),
            impulse_joints: ImpulseJointSet::new(),
            multi_joints: MultibodyJointSet::new(),
            ccd: CCDSolver::new(),
            islands: IslandManager::new(),
            query_pipeline: QueryPipeline::new(),
        }
    }
    pub fn step(&mut self, dt: f32) {
        self.params.dt = dt;
        self.pipeline.step(
            &self.gravity,
            &self.params,
            &mut self.islands,
            &mut self.broad_phase,
            &mut self.narrow_phase,
            &mut self.rigid_bodies,
            &mut self.colliders,
            &mut self.impulse_joints,
            &mut self.multi_joints,
            &mut self.ccd,
            Some(&mut self.query_pipeline),
            &(),
            &(),
            // Todo!! Configure custom event handler
            // Todo!! Configure custom event handler
        );
    }
    pub fn create_dynamic_camera(
        &mut self,
        position: RapVec3<f32>,
        free_fly: bool,
    ) -> (RigidBodyHandle, ColliderHandle) {
        let camera_body = RigidBodyBuilder::dynamic()
            .translation(position)
            .lock_rotations()
            //.linear_damping(5.0)
            .gravity_scale(if free_fly {0.0} else {3.0})
            .ccd_enabled(true)
            .build();
        let camera_collider = ColliderBuilder::capsule_y(0.5, 0.5).mass(70.0).build();
        let handle = self.rigid_bodies.insert(camera_body);
        let collider_handle =
            self.colliders
                .insert_with_parent(camera_collider, handle, &mut self.rigid_bodies);
        (handle, collider_handle)
    }

    pub fn create_object(
        &mut self,
        position: RapVec3<f32>,
        rotation: Quaternion<f32>,
        meta: &MetaData,
        collider_type: &ColliderType,
        dynamic: bool,
        friction: f32,
        mass: f32,
    ) -> (RigidBodyHandle, ColliderHandle) {
        let iso = Isometry3::from_parts(
            Translation3::new(position.x, position.y, position.z),
            UnitQuaternion::from_quaternion(RapierQuat::new(
                rotation.s,
                rotation.v.x,
                rotation.v.y,
                rotation.v.z,
            )),
        );
        match collider_type {
            ColliderType::ConvexHull => {
                let body = (if dynamic {
                    RigidBodyBuilder::dynamic()
                } else {
                    RigidBodyBuilder::fixed()
                })
                .position(iso)
                .gravity_scale(1.0)
                .ccd_enabled(true)
                .build();
                println!("{} has {} triangles", meta._name, meta.indicies.len()/3);
                let camera_collider = ColliderBuilder::convex_hull(&meta.verticies)
                    .unwrap()
                    .friction(friction)
                    .mass(mass)
                    .build();
                let handle = self.rigid_bodies.insert(body);
                let collider_handle = self.colliders.insert_with_parent(
                    camera_collider,
                    handle,
                    &mut self.rigid_bodies,
                );
                (handle, collider_handle)
            }

            ColliderType::TriMesh => {
                let body = (if dynamic {
                    RigidBodyBuilder::dynamic()
                } else {
                    RigidBodyBuilder::fixed()
                })
                .position(iso)
                .gravity_scale(1.0)
                .ccd_enabled(true)
                .build();
                let triangle_indices: Vec<[u32; 3]> = meta
                    .indicies
                    .chunks(3)
                    .map(|chunk| [chunk[0], chunk[1], chunk[2]])
                    .collect();
                let camera_collider =
                    ColliderBuilder::trimesh(meta.verticies.clone(), triangle_indices)
                        .unwrap()
                        .mass(mass)
                        .build();
                let handle = self.rigid_bodies.insert(body);
                let collider_handle = self.colliders.insert_with_parent(
                    camera_collider,
                    handle,
                    &mut self.rigid_bodies,
                );
                (handle, collider_handle)
            }
            ColliderType::Cuboid => {
                let body = (if dynamic {
                    RigidBodyBuilder::dynamic()
                } else {
                    RigidBodyBuilder::fixed()
                })
                .position(iso)
                .gravity_scale(1.0)
                .ccd_enabled(true)
                .build();
                let (min, max) = meta.verticies.iter().fold(
                    ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
                    |(min, max), v| {
                        (
                            [min[0].min(v[0]), min[1].min(v[1]), min[2].min(v[2])],
                            [max[0].max(v[0]), max[1].max(v[1]), max[2].max(v[2])],
                        )
                    },
                );
                let half_extents = [
                    (max[0] - min[0]) * 0.5,
                    (max[1] - min[1]) * 0.5,
                    (max[2] - min[2]) * 0.5,
                ];
                let collider_center = [
                    (min[0] + max[0]) * 0.5,
                    min[1] + half_extents[1],
                    (min[2] + max[2]) * 0.5,
                ];
                let camera_collider =
                    ColliderBuilder::cuboid(half_extents[0], half_extents[1], half_extents[2])
                        .translation(vector![
                            collider_center[0],
                            collider_center[1],
                            collider_center[2]
                        ])
                        .mass(mass)
                        .build();
                let handle = self.rigid_bodies.insert(body);
                let collider_handle = self.colliders.insert_with_parent(
                    camera_collider,
                    handle,
                    &mut self.rigid_bodies,
                );
                (handle, collider_handle)
            }
        }
    }
    pub fn update_physics(
        &mut self,
        handle: RigidBodyHandle,
        velocity: Vector3<f32>,
        dt: f32,
        camera: &mut Camera,
    ) {
        if camera.free_fly {
            let camera_body = self.rigid_bodies.get_mut(handle).unwrap();
            camera_body.set_linvel(RapVec3::new(velocity.x, velocity.y, velocity.z), true);
            camera.jump.is_requested = false;
            camera.jump.cayote_time = 0;
            camera.jump.jump_buffer = 0;
        } else {
            let jump = &mut camera.jump;
            let grounded = self.is_grounded(handle);

            let camera_body = self.rigid_bodies.get_mut(handle).unwrap();
            let (linvel_x, linvel_y, linvel_z) = (
                camera_body.linvel().x,
                camera_body.linvel().y,
                camera_body.linvel().z,
            );
            let velocity = RapVec3::new(velocity.x, linvel_y, velocity.z);
            camera_body.set_linvel(velocity, true);

            if grounded {
                jump.cayote_time = 0;
            } else {
                if !(jump.cayote_time > (jump.cayote_time_limit + 2)) {
                    jump.cayote_time += 1;
                }
            }
            if jump.is_requested {
                jump.jump_buffer += 1;
                if jump.jump_buffer > jump.jump_buffer_limit {
                    jump.is_requested = false;
                }
            }
            if (grounded || jump.cayote_time <= jump.cayote_time_limit) && jump.is_requested {
                camera_body.set_linvel(vector![linvel_x, 10.5, linvel_z], true);
                jump.is_requested = false;
                jump.jump_buffer = 0;
            }
        }

        self.step(dt);

        let position = {
            let camera_body = self.rigid_bodies.get(handle).unwrap();
            camera_body.translation().clone()
        };

        camera.position = Point3::new(position.x, position.y, position.z);
    }

    pub fn _update_friction(&mut self, friction: f32, handle: ColliderHandle) {
        let collider = self.colliders.get_mut(handle).unwrap();
        collider.set_friction(friction);
    }
    fn is_grounded(&mut self, handle: RigidBodyHandle) -> bool {
        let body = self.rigid_bodies.get(handle).unwrap();
        let position = body.translation();
        let shape = SharedShape::capsule_y(0.5, 0.5);
        let shape_pos = Isometry3::new(
            vector![position.x, position.y, position.z],
            vector![0.0, 0.0, 0.0],
        );
        let shape_vel = vector![0.0, -0.01, 0.0];
        let filter = QueryFilter::default().exclude_rigid_body(handle);
        let shape_cast_options = ShapeCastOptions {
            target_distance: 0.01,
            stop_at_penetration: true,
            ..Default::default()
        };

        if let Some((_, hit)) = self.query_pipeline.cast_shape(
            &self.rigid_bodies,
            &self.colliders,
            &shape_pos,
            &shape_vel,
            shape.as_ref(),
            shape_cast_options,
            filter,
        ) {
            if hit.time_of_impact <= 0.1 {
                let normal = hit.normal1;
                let up = vector![0.0, 1.0, 0.0];
                let dot = normal.dot(&up);
                dot > cgmath::Angle::cos(Deg(45.0f32))
            } else {
                false
            }
        } else {
            false
        }
    }
}
