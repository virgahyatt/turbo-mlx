#include "TurboMesh.h"
#include "meshoptimizer.h"
#include "xatlas.h"

#include <algorithm>
#include <vector>

extern "C" size_t turbo_mesh_simplify(uint32_t *destination, const uint32_t *indices, size_t index_count,
                                      const float *positions, size_t vertex_count, size_t target_index_count,
                                      float target_error, int lock_border, float *result_error) {
    unsigned int options = lock_border ? meshopt_SimplifyLockBorder : 0;
    return meshopt_simplify(destination, indices, index_count, positions, vertex_count, sizeof(float) * 3,
                            target_index_count, target_error, options, result_error);
}

struct TurboMeshAtlas {
    std::vector<uint32_t> xref;
    std::vector<float> uv;
    std::vector<uint32_t> indices;
};

extern "C" TurboMeshAtlas *turbo_mesh_atlas_create(const float *positions, size_t vertex_count, const uint32_t *indices,
                                                   size_t index_count, uint32_t resolution, uint32_t padding, int *error) {
    xatlas::Atlas *atlas = xatlas::Create();
    xatlas::MeshDecl mesh;
    mesh.vertexCount = (uint32_t)vertex_count;
    mesh.vertexPositionData = positions;
    mesh.vertexPositionStride = sizeof(float) * 3;
    mesh.indexCount = (uint32_t)index_count;
    mesh.indexData = indices;
    mesh.indexFormat = xatlas::IndexFormat::UInt32;
    xatlas::AddMeshError result = xatlas::AddMesh(atlas, mesh, 1);
    if (result != xatlas::AddMeshError::Success) {
        if (error) *error = (int)result;
        xatlas::Destroy(atlas);
        return nullptr;
    }
    xatlas::ChartOptions chart;
    xatlas::PackOptions pack;
    pack.padding = padding;
    pack.resolution = resolution;
    xatlas::Generate(atlas, chart, pack);
    if (atlas->atlasCount > 1 && resolution != 0) {
        // Did not fit one atlas of that size: let xatlas choose the size, so there is a single one.
        pack.resolution = 0;
        xatlas::PackCharts(atlas, pack);
    }
    auto *out = new TurboMeshAtlas();
    const xatlas::Mesh &m = atlas->meshes[0];
    const float width = atlas->width > 0 ? (float)atlas->width : 1.0f;
    const float height = atlas->height > 0 ? (float)atlas->height : 1.0f;
    out->xref.resize(m.vertexCount);
    out->uv.resize(2 * (size_t)m.vertexCount);
    for (uint32_t i = 0; i < m.vertexCount; i++) {
        out->xref[i] = m.vertexArray[i].xref;
        out->uv[2 * i] = m.vertexArray[i].uv[0] / width;
        out->uv[2 * i + 1] = m.vertexArray[i].uv[1] / height;
    }
    out->indices.assign(m.indexArray, m.indexArray + m.indexCount);
    xatlas::Destroy(atlas);
    if (error) *error = 0;
    return out;
}

extern "C" size_t turbo_mesh_atlas_vertex_count(const TurboMeshAtlas *atlas) { return atlas->xref.size(); }
extern "C" size_t turbo_mesh_atlas_index_count(const TurboMeshAtlas *atlas) { return atlas->indices.size(); }

extern "C" void turbo_mesh_atlas_read(const TurboMeshAtlas *atlas, uint32_t *xref, float *uv, uint32_t *indices) {
    std::copy(atlas->xref.begin(), atlas->xref.end(), xref);
    std::copy(atlas->uv.begin(), atlas->uv.end(), uv);
    std::copy(atlas->indices.begin(), atlas->indices.end(), indices);
}

extern "C" void turbo_mesh_atlas_destroy(TurboMeshAtlas *atlas) { delete atlas; }
