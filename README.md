# RT Game Engine

A from-scratch game engine written in **Rust** using **wgpu**, featuring real-time Ray Tracing and Physically Based Rendering (PBR),
built in a year as a computer graphics learning project.

![Rust_Cube](docs/media/rust_cube.png)

## Tech
- **Language:** Rust
- **Graphics:** wgpu
- **Shaders:** WGSL

## Ray-Traced Shadows
Shadows are generated via a **shadow-mask approach**:
- A per-pixel shadow ray is evaluated to determine if the visible point is occluded relative to the light.
- The shadow mask is computed at **half resolution** for performance.
- The half-res mask is **bilaterally blurred** and **upscaled** back to full resolution to preserve edges.

**Soft Shadows**
- Soft shadows are currently approximated by filtering rather than true multi-ray sampling.<br>

**Acceleration:**
- The world is partitioned into spatial chunks
- Each frame, the engine determines which chunks are needed/visible and streams only their child geometry into GPU buffers.
- This keeps VRAM usage under control in large scenes and avoids irrelevant geometry.
- BVH intersection tests are then used to efficiently rule out unneeded triangles for each ray.<br>

Currently, BVH rebuilds are required for object rotation because the AABB bounds change. This can be expensive for dense geometry, making translation-only updates favourable.

### Example:
This is an example of the shadows. In the bottom-left corner is a debug view of the shadow mask.<br>
- **Red:** Shadow visibility (0 = Occluded, 1 = Fully lit)
- **Green:** Distance from the surface to the blocker divided by the distance to the light source, used for blur effects
- **Blue:** Currently unused, but used to be mapped to a 0-1 importance value.

![Shadows](docs/media/shadow.png)


## Render Pipeline (Overview)
1. **Scene updates:** Instance and collision updates
2. **Acceleration updates:** Chunks have their child objects updated and BVHs are refit when needed.
3. **Ray Tracing Pass:** Half-res shadow mask is computed on the GPU
4. **Upscale/Blur Pass:** Bilateral blur is used to upscale the shadow mask to full-res
5. **Raster Pass:** Objects are drawn and shaded using PBR lighting and the upscaled shadow mask
6. **Post-Processing:** Tone mapping + Colour Grading

## Physically Based Rendering (PBR)
The renderer uses a standard metallic/roughness workflow:
- **Cook-Torrance BRDF**
  - **Normal Distribution Function**: GGX
  - **Fresnel:** Schlick approximation
  - **Geometry term:** Smith masking-shadowing (Schlick-GGX)
- Image-based lighting (IBL):
  - **Diffuse irradiance map**
  - **Prefiltered environment map** using mip levels for roughness-based reflection blur

## PBR Screenshots:  

These are screenshots of the same model shown with different PBR values

---

### Mirror Finish - Metallic: 1.0, Roughness: 0.0

![Mirror Finish](docs/media/m1,r0.png)

---

### Matte Metal - Metallic: 1.0, Roughness: 0.1

![Matte Metal](docs/media/m1,r0.1.png)

---

### Plastic - Metallic: 0.0, Roughness: 0.0

![Plastic](docs/media/m0,r0.png)

---

### Different normal map

![Bead blasted metal](docs/media/bead_blasted_normalMap.png)

---

## Benchmarks

**Multiple stress tests were performed using duplicate instances of a high-poly sphere (~1.015M triangles per instance).** <br>

![High-poly_sphere](docs/media/sphere.png)

- **Test Device:** Apple MacBook Pro (M2 Pro)
- **Resolution:** 1440p (external monitor)
- **Note:** Benchmarks use compute-based ray tracing (no hardware RT acceleration such as MetalRT).

| Instances | Approx. Triangles In Frame| FPS |
|----------:|--------------------------:|----:|
| 1         | ~1.0M                     | ~30 |
| 4         | ~4.0M                     | ~27 |
| 9         | ~9.1M                     | ~25 |
| 16        | ~16.2M                    | ~20 |

Performance degrades sub-linearly relative to triangle count, indicating effective chunk culling and BVH traversal.

## Known Limitations
- No Global Illumination
- No true area-light soft shadows
- BVH rebuild cost when objects rotate
- Real transparency and Refraction not supported
- No Volumetrics (e.g. fog)
- Models are rendered in full detail; no LOD
- Reflections use Skybox; no World-Space or SSR
- Compute-based ray tracing only (no hardware RT such as MetalRT/DXR)

## Attribution
This project started from the [Learn WGPU](https://sotrh.github.io/learn-wgpu/) tutorial (MIT licensed) as a starting point for wgpu setup and basic rendering. Credit to the Learn WGPU authors.

The codebase has since been substantially reworked and expanded; the ray tracing pipeline, PBR/IBL implementation, Chunk Streaming, BVH acceleration, and engine architecture are original work.

## Third-Party Assets

Some assets (e.g. HDRI skyboxes) are from [Poly Haven](https://polyhaven.com/) and are licensed under CC0.

## License

This project is licensed under the MIT License
