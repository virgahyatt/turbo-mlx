# TRELLIS.2 port

Status: builds and runs on the Mac Studio, from the MCP server's `image_to_3d` (`model="trellis2"`, the default once
downloaded). A plain 832 × 1216 photo → textured GLB in 120 s (cutout 0.6 s, DINOv3 0.6 s, the four flows 72 s,
decoders 2.7 s, export 44 s), 17.2 GB MLX peak. trellis2-mlx (the Python port it follows) takes 181 s for the same
picture.

## What it is

`trellis2` in the catalog, family `trellis2`: Microsoft's TRELLIS.2-4B (MIT), one picture of one object → a mesh
with PBR textures (base colour, metallic-roughness), as `Trellis2ImageTo3DPipeline.run` with the README's settings
(1024 cascade, 12 steps, guidance 7.5 for structure and shape, 1.0 for texture, 200k faces, 2048² textures):

1. The picture's cutout (BiRefNet, Idol's Swift port, with `ZhengPeng7/BiRefNet`'s MIT weights in place of
   RMBG-2.0, which is the same network under a non-commercial licence), or the picture's own alpha; the square crop
   around alpha > 0.8, premultiplied on black.
2. DINOv3 ViT-L/16's tokens at 512 and 1024 (Idol's DINOv3, which now takes the plain-MLP variant), float32, then a
   non-affine LayerNorm.
3. The sparse structure: the 16³ flow transformer, TRELLIS v1's dense decoder (`ss_dec_conv3d_16l8`) to 64³ logits,
   max-pooled to 32³.
4. The shape latent at 512 on those voxels; the shape decoder's first four stages to find the 512³ voxels, which,
   quantized to 64³, carry the shape latent at 1024.
5. The texture latent beside the normalized shape latent (no guidance).
6. The shape decoder (sparse ConvNeXt blocks, channel-to-space subdivisions it predicts) to the flexible dual grid's
   vertices, flags and split weights at 1024³; the texture decoder along the same subdivisions to 6 attributes.
7. The export (`Trellis2Mesh.swift`), as trellis2-mlx's macOS `postprocess_cpu.to_glb` with Fast Repair: the dual
   grid's quads, faces turned to agree and face out, Fast Quadric Mesh Simplification to 200k faces (pyvista's copy,
   what fast_simplification runs), fragments under 64 faces dropped (components split at non-manifold edges, as
   trimesh's face adjacency does), small holes closed, xatlas, every texel's position sampled trilinearly from the
   texture voxels, the gaps grown and push-pulled (for cv2.inpaint), the GLB.

Pipelines: `1024_cascade` (default), `512`, `1024`, `1536_cascade` (`resolution` in `image_to_3d`).

Weights (≈ 17.5 GB): `microsoft/TRELLIS.2-4B` (the four flows used and both decoders; the encoders are left out),
`microsoft/TRELLIS-image-large` (the structure decoder only), `facebook/dinov3-vitl16-pretrain-lvd1689m` (gated),
`ZhengPeng7/BiRefNet`. The catalog gained several companions per model (`Companion.role`); the engine gets them as
`companion_paths` (roles without underscores: the wire's snake case would rename dictionary keys).

C++ in the engine (`Engine/Sources/TurboMesh`, MIT): xatlas, Fast Quadric Mesh Simplification, meshoptimizer's
simplifier (kept for `simplifyPreservingTopology`; on the dual grid it locks every non-manifold vertex and leaves
fans xatlas cannot get through in reasonable time).

## Checked

`Engine/Reference/trellis2_reference.py` records trellis2-mlx's run (its noises, conditionings, latents, one call of
each flow model); `turbo-engine verify-trellis2` compares (swimmer picture, seed 42):

| | cosine | relative |
|---|---|---|
| DINOv3 at 512 / 1024 | 1.000000 | 1.4e-6 / 1.5e-6 |
| one structure / shape-512 / texture flow call | 0.99998 / 0.99997 / 0.99997 | 0.7–0.8 % |
| structure latent after 12 steps | 0.9958 | 9 % |
| shape latent at 512 / 1024 | 0.99962 / 0.9979 | 2.7 % / 6.5 % |
| texture latent | 0.9981 | 6.1 % |

(with `TRELLIS2_EXACT_GELU=1`: trellis2-mlx runs the exact GELU where TRELLIS.2 has the tanh one, which the port
keeps.) One call agrees to bfloat16's precision; over 12 steps at guidance 7.5 it grows, and the voxels follow:
851 structure voxels against the recording's 848, 3518 against 3516 in the cascade (`coordsOverride` puts the
recording's in so the comparison goes on). The GLB renders like trellis2-mlx's, same extent to 0.1 %.

The export against the reference's own (trellis2-mlx's `postprocess_cpu` steps run on the port's saved decoding):
200,000 faces after decimation in both; after Fast Repair 114,130 faces, 57,207 vertices, 2,347 non-manifold edges
here against 113,832, 56,860 and 2,377 there. How many faces survive the repair depends on the object (fins on
non-manifold edges are dropped): 110–160k from a 200k budget.

Through MCP (`image_to_3d`, a server run as a launchd job like the installed one): the swimmer photo → a 10.7 MB GLB,
135k faces, in 115 s. The server must be able to read the weights' volume: with the cache on an external drive, its
Python and turbo-engine need Full Disk Access.

Beyond the reference: TRELLIS.2 models what is under clothing (a leg under trousers) as a second surface a voxel
or two inside the first. Decimating 4M faces to 200k lets it cross the outer one, and it shows through as
skin-coloured shards (the reference's own GLBs have them, e.g. on the swimmer's shorts). The export now drops the
faces no outside view sees before decimating (`removeHidden`: 64 orthographic depth renders at 1024², 1.2 s): on a
shirtless figure in trousers that is half the mesh, the shards are gone, the decimation budget goes to visible
surface (smoother anatomy, 170k faces kept instead of 115k), and xatlas runs in 11 s instead of 114.
`TRELLIS2_KEEP_HIDDEN=1` turns it off. Texels that land off the voxels' shell after decimation are first moved to the
nearest dual vertex of the full mesh, as the reference's GPU export projects them (`TRELLIS2_NO_PROJECTION=1`).

Tools for the export alone: `TRELLIS2_DUMP=<folder>` saves the decoders' output next to a run,
`turbo-engine trellis2-export <dump> out.glb [faces] [texture]` exports it again; `TRELLIS2_STOP_BEFORE_UV=1` stops
after the repair, with topology counts logged at each step.

## Not done / next

- Save memory loads each network for its step; not measured.
- xatlas is a third of the time (30–50 s); a coarser chart setting or splitting by component would cut it.
