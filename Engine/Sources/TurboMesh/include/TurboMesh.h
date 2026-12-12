// The engine's mesh tools from C++ libraries, behind a C interface Swift calls directly: meshoptimizer's quadric
// simplifier (MIT, zeux/meshoptimizer) and xatlas' chart and pack (MIT, jpcy/xatlas). TRELLIS.2's GLB export uses
// them where the reference uses fast_simplification and python-xatlas.
#ifndef TURBO_MESH_H
#define TURBO_MESH_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// meshopt_simplify: `indices` (triangles) over `positions` (xyz floats) cut to at most `target_index_count` indices,
/// never moving a surface more than `target_error` (relative to the mesh's extent). Writes into `destination`, which
/// holds `index_count` entries, and returns how many it wrote. `lock_border`: keep open edges where they are.
size_t turbo_mesh_simplify(uint32_t *destination, const uint32_t *indices, size_t index_count, const float *positions,
                           size_t vertex_count, size_t target_index_count, float target_error, int lock_border,
                           float *result_error);

/// Fast Quadric Mesh Simplification (fast-simplification's): edge collapses by quadric error regardless of topology,
/// down to `target_faces`, `aggressiveness` 7 as its default. Gives the result's counts; turbo_mesh_quadric_read must
/// follow (it copies the result out and lets the next call in).
void turbo_mesh_quadric(const float *positions, size_t vertex_count, const uint32_t *indices, size_t face_count,
                        size_t target_faces, double aggressiveness, size_t *out_vertex_count, size_t *out_face_count);
void turbo_mesh_quadric_read(float *positions, uint32_t *indices);

/// An unwrapped mesh: xatlas' charts packed into one atlas.
typedef struct TurboMeshAtlas TurboMeshAtlas;

/// Charts and packs the mesh (xatlas defaults, `padding` texels between charts, sized for `resolution`, 0: xatlas'
/// own estimate). Returns NULL when xatlas refuses the mesh; `error` then holds its AddMeshError code.
TurboMeshAtlas *turbo_mesh_atlas_create(const float *positions, size_t vertex_count, const uint32_t *indices,
                                        size_t index_count, uint32_t resolution, uint32_t padding, int *error);
/// The unwrapped mesh's vertices (seams split them) and indices.
size_t turbo_mesh_atlas_vertex_count(const TurboMeshAtlas *atlas);
size_t turbo_mesh_atlas_index_count(const TurboMeshAtlas *atlas);
/// Fills `xref` (each new vertex's original), `uv` (2 floats each, in [0, 1]) and `indices`.
void turbo_mesh_atlas_read(const TurboMeshAtlas *atlas, uint32_t *xref, float *uv, uint32_t *indices);
void turbo_mesh_atlas_destroy(TurboMeshAtlas *atlas);

#ifdef __cplusplus
}
#endif

#endif
