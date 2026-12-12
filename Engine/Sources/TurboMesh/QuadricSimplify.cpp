// Sven Forstmann's Fast Quadric Mesh Simplification (MIT), as pyvista's fast-simplification ships it: what the
// reference's macOS export decimates with. Its state is global, so calls are serialized.
#include "TurboMesh.h"
#include "FastQuadricSimplify.h"

#include <mutex>

static std::mutex quadric_lock;

extern "C" void turbo_mesh_quadric(const float *positions, size_t vertex_count, const uint32_t *indices, size_t face_count,
                                   size_t target_faces, double aggressiveness, size_t *out_vertex_count, size_t *out_face_count) {
    quadric_lock.lock();
    Simplify::vertices.clear();
    Simplify::triangles.clear();
    Simplify::vertices.reserve(vertex_count);
    for (size_t i = 0; i < vertex_count; i++) {
        Simplify::Vertex v;
        v.p.x = positions[3 * i];
        v.p.y = positions[3 * i + 1];
        v.p.z = positions[3 * i + 2];
        Simplify::vertices.push_back(v);
    }
    Simplify::triangles.reserve(face_count);
    for (size_t i = 0; i < face_count; i++) {
        Simplify::Triangle t;
        t.attr = 0;
        t.material = -1;
        t.v[0] = (int)indices[3 * i];
        t.v[1] = (int)indices[3 * i + 1];
        t.v[2] = (int)indices[3 * i + 2];
        Simplify::triangles.push_back(t);
    }
    Simplify::simplify_mesh((int)target_faces, aggressiveness, false);
    Simplify::collapses.clear();
    Simplify::collapses.shrink_to_fit();
    *out_vertex_count = Simplify::vertices.size();
    *out_face_count = Simplify::triangles.size();
    // The lock stays held until turbo_mesh_quadric_read takes the result.
}

extern "C" void turbo_mesh_quadric_read(float *positions, uint32_t *indices) {
    for (size_t i = 0; i < Simplify::vertices.size(); i++) {
        positions[3 * i] = (float)Simplify::vertices[i].p.x;
        positions[3 * i + 1] = (float)Simplify::vertices[i].p.y;
        positions[3 * i + 2] = (float)Simplify::vertices[i].p.z;
    }
    for (size_t i = 0; i < Simplify::triangles.size(); i++) {
        for (int k = 0; k < 3; k++) indices[3 * i + k] = (uint32_t)Simplify::triangles[i].v[k];
    }
    Simplify::vertices.clear();
    Simplify::vertices.shrink_to_fit();
    Simplify::triangles.clear();
    Simplify::triangles.shrink_to_fit();
    Simplify::refs.clear();
    Simplify::refs.shrink_to_fit();
    quadric_lock.unlock();
}
