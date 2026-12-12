import CoreGraphics
import Foundation
import ImageIO
import TurboMesh
import UniformTypeIdentifiers

// TRELLIS.2's object from its decoded voxels to a textured GLB, as trellis2-mlx's macOS export does it
// (`o_voxel.postprocess_cpu.to_glb` with Fast Repair): the flexible dual grid's quads, decimation (meshoptimizer here,
// fast_simplification there), the conservative repair (small fragments dropped, faces turned to agree and to face
// out, small holes closed), an xatlas unwrap, each texel's position sampled trilinearly from the texture voxels,
// the gaps between charts filled, PBR textures (base colour, metallic-roughness) in the GLB.

/// A triangle mesh on the CPU.
public struct Trellis2TriangleMesh {
    public var positions: [Float]
    public var faces: [UInt32]
    public var vertexCount: Int { positions.count / 3 }
    public var faceCount: Int { faces.count / 3 }
}

/// The texture voxels: their coordinates on the finest grid and their 6 attributes (base colour, metallic,
/// roughness, alpha), in [0, 1].
public struct Trellis2AttributeVoxels {
    public var coords: [Int32]
    public var attributes: [Float]
    public var channels: Int
    public var resolution: Int
    /// The full-resolution surface: each voxel's dual vertex, in grid units (`coords + dual`). When given, every
    /// texel is first moved to the nearest of them, as the reference's GPU export projects texels back onto the
    /// undecimated mesh: decimation sinks the surface a voxel or two in places, and the shell's inner voxels hold
    /// what lies under it (a leg's skin under trousers).
    public var surface: [Float]? = nil
}

public enum Trellis2MeshBuilder {
    /// `flexible_dual_grid_to_mesh` (inference): one vertex per voxel at `coords + dual`, a quad across each
    /// intersected edge whose four voxels are all present, split along the diagonal with the larger product of
    /// split weights. The box is [-0.5, 0.5]³ on `resolution` voxels a side.
    public static func dualGrid(coords: [Int32], dual: [Float], intersected: [UInt8], splitWeight: [Float], resolution: Int)
        -> Trellis2TriangleMesh
    {
        let n = coords.count / 3
        let size = 1 / Float(resolution)
        var positions = [Float](repeating: 0, count: 3 * n)
        for i in 0 ..< 3 * n { positions[i] = (Float(coords[i]) + dual[i]) * size - 0.5 }
        var table = Trellis2VoxelTable(capacity: n)
        for i in 0 ..< n { table.insert(coords[3 * i], coords[3 * i + 1], coords[3 * i + 2], Int32(i)) }
        let offsets: [[(Int32, Int32, Int32)]] = [
            [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
            [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
            [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)],
        ]
        var faces = [UInt32]()
        faces.reserveCapacity(n * 6)
        for i in 0 ..< n {
            let (x, y, z) = (coords[3 * i], coords[3 * i + 1], coords[3 * i + 2])
            for axis in 0 ..< 3 where intersected[3 * i + axis] != 0 {
                var q: (UInt32, UInt32, UInt32, UInt32) = (0, 0, 0, 0)
                var ok = true
                for k in 0 ..< 4 {
                    let o = offsets[axis][k]
                    guard let j = table.find(x + o.0, y + o.1, z + o.2) else { ok = false; break }
                    switch k {
                    case 0: q.0 = UInt32(j)
                    case 1: q.1 = UInt32(j)
                    case 2: q.2 = UInt32(j)
                    default: q.3 = UInt32(j)
                    }
                }
                guard ok else { continue }
                if splitWeight[Int(q.0)] * splitWeight[Int(q.2)] > splitWeight[Int(q.1)] * splitWeight[Int(q.3)] {
                    faces.append(q.0); faces.append(q.1); faces.append(q.2)
                    faces.append(q.0); faces.append(q.2); faces.append(q.3)
                } else {
                    faces.append(q.0); faces.append(q.1); faces.append(q.3)
                    faces.append(q.3); faces.append(q.1); faces.append(q.2)
                }
            }
        }
        return Trellis2TriangleMesh(positions: positions, faces: faces)
    }

    // MARK: Hidden surfaces

    /// Drops the faces no outside view sees. TRELLIS.2 models what is under clothing (a leg's skin under trousers)
    /// as a second surface a voxel or two inside; decimation lets it cross the outer one, and it shows through as
    /// skin-coloured shards. The mesh is depth-rendered orthographically from `views` directions spread over the
    /// sphere at `side`² pixels; a face is kept when its centre is within `epsilon` (in the box's units) of the
    /// nearest depth at its pixel in at least one view.
    public static func removeHidden(_ mesh: Trellis2TriangleMesh, views: Int = 64, side: Int = 1024, epsilon: Float = 0.0015)
        -> Trellis2TriangleMesh
    {
        let count = mesh.faceCount
        var visible = [UInt8](repeating: 0, count: count)
        let half: Float = 0.87  // the box's half diagonal: every point projects inside
        let scale = Float(side) / (2 * half)
        mesh.positions.withUnsafeBufferPointer { p in
            mesh.faces.withUnsafeBufferPointer { f in
                visible.withUnsafeMutableBufferPointer { seen in
                    DispatchQueue.concurrentPerform(iterations: views) { view in
                        // Fibonacci directions, and two axes across each.
                        let y = 1 - 2 * (Float(view) + 0.5) / Float(views)
                        let r = (1 - y * y).squareRoot()
                        let phi = Float(view) * Float.pi * (3 - Float(5).squareRoot())
                        let d = (r * cos(phi), y, r * sin(phi))
                        let helper: (Float, Float, Float) = abs(d.1) < 0.9 ? (0, 1, 0) : (1, 0, 0)
                        var u = cross(helper, d)
                        let ul = (u.0 * u.0 + u.1 * u.1 + u.2 * u.2).squareRoot()
                        u = (u.0 / ul, u.1 / ul, u.2 / ul)
                        let v = cross(d, u)
                        func project(_ i: Int) -> (Float, Float, Float) {
                            let (x, yy, z) = (p[3 * i], p[3 * i + 1], p[3 * i + 2])
                            return ((x * u.0 + yy * u.1 + z * u.2 + half) * scale, (x * v.0 + yy * v.1 + z * v.2 + half) * scale,
                                    x * d.0 + yy * d.1 + z * d.2)
                        }
                        var depth = [Float](repeating: .infinity, count: side * side)
                        for face in 0 ..< count {
                            let a = project(Int(f[3 * face])), b = project(Int(f[3 * face + 1])), c = project(Int(f[3 * face + 2]))
                            let x0 = max(0, Int(min(a.0, b.0, c.0).rounded(.up))), x1 = min(side - 1, Int(max(a.0, b.0, c.0).rounded(.down)))
                            let y0 = max(0, Int(min(a.1, b.1, c.1).rounded(.up))), y1 = min(side - 1, Int(max(a.1, b.1, c.1).rounded(.down)))
                            guard x0 <= x1, y0 <= y1 else { continue }
                            let area = (b.0 - a.0) * (c.1 - a.1) - (c.0 - a.0) * (b.1 - a.1)
                            guard abs(area) > 1e-12 else { continue }
                            for py in y0 ... y1 {
                                for px in x0 ... x1 {
                                    let (fx, fy) = (Float(px), Float(py))
                                    let w1 = ((fx - a.0) * (c.1 - a.1) - (c.0 - a.0) * (fy - a.1)) / area
                                    let w2 = ((b.0 - a.0) * (fy - a.1) - (fx - a.0) * (b.1 - a.1)) / area
                                    let w0 = 1 - w1 - w2
                                    guard w0 >= 0, w1 >= 0, w2 >= 0 else { continue }
                                    let z = w0 * a.2 + w1 * b.2 + w2 * c.2
                                    if z < depth[py * side + px] { depth[py * side + px] = z }
                                }
                            }
                        }
                        for face in 0 ..< count {
                            let a = project(Int(f[3 * face])), b = project(Int(f[3 * face + 1])), c = project(Int(f[3 * face + 2]))
                            let cx = Int((a.0 + b.0 + c.0) / 3), cy = Int((a.1 + b.1 + c.1) / 3)
                            guard cx >= 0, cy >= 0, cx < side, cy < side else { continue }
                            // The nearest depth in the centre's pixel and its neighbours (thin slivers cover none).
                            var nearest = Float.infinity
                            for oy in max(0, cy - 1) ... min(side - 1, cy + 1) {
                                for ox in max(0, cx - 1) ... min(side - 1, cx + 1) { nearest = min(nearest, depth[oy * side + ox]) }
                            }
                            if (a.2 + b.2 + c.2) / 3 <= nearest + epsilon { seen[face] = 1 }
                        }
                    }
                }
            }
        }
        var faces = [UInt32]()
        faces.reserveCapacity(mesh.faces.count)
        for face in 0 ..< count where visible[face] != 0 { faces += mesh.faces[3 * face ..< 3 * face + 3] }
        return compacted(Trellis2TriangleMesh(positions: mesh.positions, faces: faces))
    }

    // MARK: Decimation and repair

    /// `fast_simplification.simplify`: Fast Quadric Mesh Simplification to `target` faces, aggressiveness 7. It
    /// collapses across the dual grid's non-manifold edges, where meshoptimizer locks them and leaves fans no
    /// unwrapper gets through.
    public static func simplify(_ mesh: Trellis2TriangleMesh, target: Int) -> Trellis2TriangleMesh {
        guard mesh.faceCount > target else { return mesh }
        var vertices = 0, faces = 0
        mesh.positions.withUnsafeBufferPointer { p in
            mesh.faces.withUnsafeBufferPointer { f in
                turbo_mesh_quadric(p.baseAddress, mesh.vertexCount, f.baseAddress, mesh.faceCount, target, 7, &vertices, &faces)
            }
        }
        var positions = [Float](repeating: 0, count: 3 * vertices)
        var indices = [UInt32](repeating: 0, count: 3 * faces)
        positions.withUnsafeMutableBufferPointer { p in
            indices.withUnsafeMutableBufferPointer { f in turbo_mesh_quadric_read(p.baseAddress, f.baseAddress) }
        }
        return compacted(Trellis2TriangleMesh(positions: positions, faces: indices))
    }

    /// Quadric decimation to at most `target` faces with meshoptimizer (topology kept; the error bound left open).
    public static func simplifyPreservingTopology(_ mesh: Trellis2TriangleMesh, target: Int) -> Trellis2TriangleMesh {
        guard mesh.faceCount > target else { return mesh }
        var out = [UInt32](repeating: 0, count: mesh.faces.count)
        let written = mesh.faces.withUnsafeBufferPointer { f in
            mesh.positions.withUnsafeBufferPointer { p in
                out.withUnsafeMutableBufferPointer { o in
                    turbo_mesh_simplify(o.baseAddress, f.baseAddress, f.count, p.baseAddress, mesh.vertexCount, 3 * target, 1, 0, nil)
                }
            }
        }
        return compacted(Trellis2TriangleMesh(positions: mesh.positions, faces: Array(out[0 ..< written])))
    }

    /// Drops unreferenced vertices.
    static func compacted(_ mesh: Trellis2TriangleMesh) -> Trellis2TriangleMesh {
        var map = [Int32](repeating: -1, count: mesh.vertexCount)
        var positions = [Float]()
        positions.reserveCapacity(mesh.positions.count)
        var faces = mesh.faces
        for i in 0 ..< faces.count {
            let v = Int(faces[i])
            if map[v] < 0 {
                map[v] = Int32(positions.count / 3)
                positions += [mesh.positions[3 * v], mesh.positions[3 * v + 1], mesh.positions[3 * v + 2]]
            }
            faces[i] = UInt32(map[v])
        }
        return Trellis2TriangleMesh(positions: positions, faces: faces)
    }

    /// Degenerate faces (a repeated vertex, or no area) and repeated faces (the same three vertices) removed.
    static func removeDegenerateAndDuplicateFaces(_ mesh: Trellis2TriangleMesh) -> Trellis2TriangleMesh {
        var seen = Set<[UInt32]>()
        var faces = [UInt32]()
        faces.reserveCapacity(mesh.faces.count)
        let p = mesh.positions
        for f in 0 ..< mesh.faceCount {
            let (a, b, c) = (mesh.faces[3 * f], mesh.faces[3 * f + 1], mesh.faces[3 * f + 2])
            if a == b || b == c || a == c { continue }
            let n = cross(sub(p, Int(b), Int(a)), sub(p, Int(c), Int(a)))
            if n.0 == 0 && n.1 == 0 && n.2 == 0 { continue }
            let key = [a, b, c].sorted()
            if !seen.insert(key).inserted { continue }
            faces += [a, b, c]
        }
        return compacted(Trellis2TriangleMesh(positions: mesh.positions, faces: faces))
    }

    /// Each undirected edge with the faces using it, sorted by edge.
    static func edgeFaces(_ faces: [UInt32]) -> [(key: UInt64, face: Int32)] {
        var edges = [(key: UInt64, face: Int32)]()
        edges.reserveCapacity(faces.count)
        for f in 0 ..< faces.count / 3 {
            for k in 0 ..< 3 {
                let a = UInt64(faces[3 * f + k]), b = UInt64(faces[3 * f + (k + 1) % 3])
                edges.append((min(a, b) << 32 | max(a, b), Int32(f)))
            }
        }
        edges.sort { $0.key < $1.key }
        return edges
    }

    /// `_mesh_topology_diagnostics`, in part: edges on one face, edges on more than two, components.
    public static func topology(_ mesh: Trellis2TriangleMesh) -> String {
        let edges = edgeFaces(mesh.faces)
        var (boundary, nonManifold, unique) = (0, 0, 0)
        var i = 0
        while i < edges.count {
            var j = i + 1
            while j < edges.count && edges[j].key == edges[i].key { j += 1 }
            unique += 1
            if j - i == 1 { boundary += 1 } else if j - i > 2 { nonManifold += 1 }
            i = j
        }
        let bodies = Set(components(mesh)).count
        return "\(unique) edges, \(boundary) open, \(nonManifold) non-manifold, \(bodies) bodies"
    }

    /// Connected components of faces sharing an edge (`trimesh.graph.connected_component_labels`).
    static func components(_ mesh: Trellis2TriangleMesh) -> [Int32] {
        var parent = Array(0 ..< Int32(mesh.faceCount))
        func find(_ x: Int32) -> Int32 {
            var x = x
            while parent[Int(x)] != x { parent[Int(x)] = parent[Int(parent[Int(x)])]; x = parent[Int(x)] }
            return x
        }
        // As trimesh's `face_adjacency`: only edges with exactly two faces join them, so fins on non-manifold edges
        // come out as components of their own.
        let edges = edgeFaces(mesh.faces)
        var i = 0
        while i < edges.count {
            var j = i + 1
            while j < edges.count && edges[j].key == edges[i].key { j += 1 }
            if j - i == 2 {
                let (a, b) = (find(edges[i].face), find(edges[i + 1].face))
                if a != b { parent[Int(a)] = b }
            }
            i = j
        }
        return (0 ..< Int32(mesh.faceCount)).map { find($0) }
    }

    /// `_remove_small_face_components`: components under `minimum` faces dropped, the largest always kept.
    static func removeSmallComponents(_ mesh: Trellis2TriangleMesh, minimum: Int) -> Trellis2TriangleMesh {
        let labels = components(mesh)
        var sizes: [Int32: Int] = [:]
        for l in labels { sizes[l, default: 0] += 1 }
        let largest = sizes.max { $0.value < $1.value }?.key
        var faces = [UInt32]()
        faces.reserveCapacity(mesh.faces.count)
        for f in 0 ..< mesh.faceCount where sizes[labels[f]]! >= minimum || labels[f] == largest {
            faces += mesh.faces[3 * f ..< 3 * f + 3]
        }
        return compacted(Trellis2TriangleMesh(positions: mesh.positions, faces: faces))
    }

    /// `fix_winding` then `fix_normals`: faces across each two-face edge turned to agree (breadth first from a seed
    /// per component), then each component turned outward when its signed volume is negative.
    static func orient(_ mesh: Trellis2TriangleMesh) -> Trellis2TriangleMesh {
        var faces = mesh.faces
        let count = mesh.faceCount
        let edges = edgeFaces(faces)
        // Neighbours across manifold edges: at most three a face, −1 for none.
        var neighbours = [Int32](repeating: -1, count: 3 * count)
        func link(_ f: Int32, _ g: Int32) {
            for k in 0 ..< 3 where neighbours[3 * Int(f) + k] < 0 {
                neighbours[3 * Int(f) + k] = g
                return
            }
        }
        var i = 0
        while i < edges.count {
            var j = i + 1
            while j < edges.count && edges[j].key == edges[i].key { j += 1 }
            if j - i == 2 && edges[i].face != edges[i + 1].face {
                link(edges[i].face, edges[i + 1].face)
                link(edges[i + 1].face, edges[i].face)
            }
            i = j
        }
        func directed(_ f: Int, _ a: UInt32, _ b: UInt32) -> Bool {
            for k in 0 ..< 3 where faces[3 * f + k] == a && faces[3 * f + (k + 1) % 3] == b { return true }
            return false
        }
        var visited = [Bool](repeating: false, count: count)
        var component = [Int32](repeating: -1, count: count)
        var componentCount: Int32 = 0
        var queue = [Int]()
        for seed in 0 ..< count where !visited[seed] {
            visited[seed] = true
            component[seed] = componentCount
            queue.removeAll(keepingCapacity: true)
            queue.append(seed)
            var head = 0
            while head < queue.count {
                let f = queue[head]; head += 1
                for slot in 0 ..< 3 {
                    let g = Int(neighbours[3 * f + slot])
                    if g < 0 || visited[g] { continue }
                    // The shared edge must run opposite ways in the two faces.
                    var flip = false
                    for k in 0 ..< 3 {
                        let a = faces[3 * f + k], b = faces[3 * f + (k + 1) % 3]
                        let shared = (0 ..< 3).contains { faces[3 * g + $0] == a } && (0 ..< 3).contains { faces[3 * g + $0] == b }
                        if shared { flip = directed(g, a, b); break }
                    }
                    if flip { faces.swapAt(3 * g + 1, 3 * g + 2) }
                    visited[g] = true
                    component[g] = componentCount
                    queue.append(g)
                }
            }
            componentCount += 1
        }
        // Outward: the signed volume of each component.
        var volume = [Double](repeating: 0, count: Int(componentCount))
        let p = mesh.positions
        for f in 0 ..< count {
            let (a, b, c) = (Int(faces[3 * f]), Int(faces[3 * f + 1]), Int(faces[3 * f + 2]))
            let ax = Double(p[3 * a]), ay = Double(p[3 * a + 1]), az = Double(p[3 * a + 2])
            let bx = Double(p[3 * b]), by = Double(p[3 * b + 1]), bz = Double(p[3 * b + 2])
            let cx = Double(p[3 * c]), cy = Double(p[3 * c + 1]), cz = Double(p[3 * c + 2])
            volume[Int(component[f])] += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)
        }
        for f in 0 ..< count where volume[Int(component[f])] < 0 { faces.swapAt(3 * f + 1, 3 * f + 2) }
        return Trellis2TriangleMesh(positions: mesh.positions, faces: faces)
    }

    /// `trimesh.repair.fill_holes`: boundary loops of three or four edges closed, against their faces' direction.
    static func fillSmallHoles(_ mesh: Trellis2TriangleMesh) -> Trellis2TriangleMesh {
        // Directed boundary edges: a → b in a face with no face holding b → a or a → b again.
        var directedCount: [UInt64: Int] = [:]
        var undirectedCount: [UInt64: Int] = [:]
        for f in 0 ..< mesh.faceCount {
            for k in 0 ..< 3 {
                let a = UInt64(mesh.faces[3 * f + k]), b = UInt64(mesh.faces[3 * f + (k + 1) % 3])
                directedCount[a << 32 | b, default: 0] += 1
                undirectedCount[min(a, b) << 32 | max(a, b), default: 0] += 1
            }
        }
        var next: [UInt32: [UInt32]] = [:]
        for (key, _) in directedCount {
            let a = UInt32(key >> 32), b = UInt32(key & 0xFFFF_FFFF)
            if undirectedCount[UInt64(min(a, b)) << 32 | UInt64(max(a, b))] == 1 { next[a, default: []].append(b) }
        }
        var used = Set<UInt64>()
        var faces = mesh.faces
        for (start, targets) in next where targets.count == 1 {
            let first = UInt64(start) << 32 | UInt64(targets[0])
            if used.contains(first) { continue }
            var loop = [start]
            var current = targets[0]
            var closed = false
            while loop.count <= 4 {
                if current == start { closed = true; break }
                guard let onward = next[current], onward.count == 1 else { break }
                loop.append(current)
                current = onward[0]
            }
            guard closed, loop.count == 3 || loop.count == 4 else { continue }
            for k in 0 ..< loop.count { used.insert(UInt64(loop[k]) << 32 | UInt64(loop[(k + 1) % loop.count])) }
            // The boundary runs a → b in the existing faces, so the patch runs b → a.
            if loop.count == 3 {
                faces += [loop[2], loop[1], loop[0]]
            } else {
                faces += [loop[3], loop[2], loop[1], loop[3], loop[1], loop[0]]
            }
        }
        return Trellis2TriangleMesh(positions: mesh.positions, faces: faces)
    }

    /// `merge_vertices(digits_vertex=7)`: vertices at the same position (to 1e-7) made one.
    static func weld(_ mesh: Trellis2TriangleMesh) -> Trellis2TriangleMesh {
        var index: [SIMD3<Int64>: UInt32] = [:]
        var map = [UInt32](repeating: 0, count: mesh.vertexCount)
        var positions = [Float]()
        for v in 0 ..< mesh.vertexCount {
            let key = SIMD3<Int64>((0 ..< 3).map { Int64((Double(mesh.positions[3 * v + $0]) * 1e7).rounded()) })
            if let existing = index[key] {
                map[v] = existing
            } else {
                let new = UInt32(positions.count / 3)
                index[key] = new
                map[v] = new
                positions += mesh.positions[3 * v ..< 3 * v + 3]
            }
        }
        return Trellis2TriangleMesh(positions: positions, faces: mesh.faces.map { map[Int($0)] })
    }

    /// The reference's Fast Repair after decimation.
    public static func repair(_ mesh: Trellis2TriangleMesh, minimumComponentFaces: Int = 64) -> Trellis2TriangleMesh {
        var m = removeDegenerateAndDuplicateFaces(weld(mesh))
        m = removeSmallComponents(m, minimum: minimumComponentFaces)
        m = orient(m)
        m = fillSmallHoles(m)
        return orient(m)
    }

    /// Area-weighted vertex normals.
    static func vertexNormals(_ mesh: Trellis2TriangleMesh) -> [Float] {
        var normals = [Float](repeating: 0, count: mesh.positions.count)
        for f in 0 ..< mesh.faceCount {
            let (a, b, c) = (Int(mesh.faces[3 * f]), Int(mesh.faces[3 * f + 1]), Int(mesh.faces[3 * f + 2]))
            let n = cross(sub(mesh.positions, b, a), sub(mesh.positions, c, a))
            for v in [a, b, c] { normals[3 * v] += n.0; normals[3 * v + 1] += n.1; normals[3 * v + 2] += n.2 }
        }
        for v in 0 ..< mesh.vertexCount {
            let l = (normals[3 * v] * normals[3 * v] + normals[3 * v + 1] * normals[3 * v + 1] + normals[3 * v + 2] * normals[3 * v + 2]).squareRoot()
            if l > 0 { for k in 0 ..< 3 { normals[3 * v + k] /= l } } else { normals[3 * v + 2] = 1 }
        }
        return normals
    }

    @inline(__always) static func sub(_ p: [Float], _ a: Int, _ b: Int) -> (Float, Float, Float) {
        (p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2])
    }

    @inline(__always) static func cross(_ u: (Float, Float, Float), _ v: (Float, Float, Float)) -> (Float, Float, Float) {
        (u.1 * v.2 - u.2 * v.1, u.2 * v.0 - u.0 * v.2, u.0 * v.1 - u.1 * v.0)
    }

    // MARK: Unwrap and bake

    public struct Unwrapped {
        public var positions: [Float]
        public var normals: [Float]
        public var uv: [Float]
        public var faces: [UInt32]
    }

    public enum UnwrapError: LocalizedError {
        case xatlas(Int32)
        public var errorDescription: String? {
            switch self { case .xatlas(let code): "xatlas could not unwrap the mesh (error \(code))." }
        }
    }

    /// xatlas: the charts packed in one atlas; seams split vertices.
    public static func unwrap(_ mesh: Trellis2TriangleMesh, resolution: Int) throws -> Unwrapped {
        var error: Int32 = 0
        let atlas = mesh.positions.withUnsafeBufferPointer { p in
            mesh.faces.withUnsafeBufferPointer { f in
                turbo_mesh_atlas_create(p.baseAddress, mesh.vertexCount, f.baseAddress, f.count, UInt32(resolution), 4, &error)
            }
        }
        guard let atlas else { throw UnwrapError.xatlas(error) }
        defer { turbo_mesh_atlas_destroy(atlas) }
        let vertices = turbo_mesh_atlas_vertex_count(atlas), indices = turbo_mesh_atlas_index_count(atlas)
        var xref = [UInt32](repeating: 0, count: vertices)
        var uv = [Float](repeating: 0, count: 2 * vertices)
        var faces = [UInt32](repeating: 0, count: indices)
        xref.withUnsafeMutableBufferPointer { x in
            uv.withUnsafeMutableBufferPointer { u in
                faces.withUnsafeMutableBufferPointer { f in turbo_mesh_atlas_read(atlas, x.baseAddress, u.baseAddress, f.baseAddress) }
            }
        }
        let normals = vertexNormals(mesh)
        var positions = [Float](repeating: 0, count: 3 * vertices)
        var outNormals = [Float](repeating: 0, count: 3 * vertices)
        for i in 0 ..< vertices {
            let v = Int(xref[i])
            for k in 0 ..< 3 {
                positions[3 * i + k] = mesh.positions[3 * v + k]
                outNormals[3 * i + k] = normals[3 * v + k]
            }
        }
        return Unwrapped(positions: positions, normals: outNormals, uv: uv, faces: faces)
    }

    /// `_rasterize_uv_gpu`: each texel inside a face (in pixel space, `uv × (size − 1)`) gets the face's position
    /// there; the last face written wins. Returns positions [size² × 3] and the mask of texels written.
    static func rasterize(_ m: Unwrapped, size: Int) -> (positions: [Float], mask: [Bool]) {
        var positions = [Float](repeating: 0, count: size * size * 3)
        var mask = [Bool](repeating: false, count: size * size)
        let scale = Float(size - 1)
        for f in 0 ..< m.faces.count / 3 {
            let i0 = Int(m.faces[3 * f]), i1 = Int(m.faces[3 * f + 1]), i2 = Int(m.faces[3 * f + 2])
            let (u0, v0) = (m.uv[2 * i0] * scale, m.uv[2 * i0 + 1] * scale)
            let (u1, v1) = (m.uv[2 * i1] * scale, m.uv[2 * i1 + 1] * scale)
            let (u2, v2) = (m.uv[2 * i2] * scale, m.uv[2 * i2 + 1] * scale)
            let x0 = max(0, Int(min(u0, u1, u2).rounded(.down))), x1 = min(size - 1, Int(max(u0, u1, u2).rounded(.up)))
            let y0 = max(0, Int(min(v0, v1, v2).rounded(.down))), y1 = min(size - 1, Int(max(v0, v1, v2).rounded(.up)))
            guard x0 <= x1, y0 <= y1 else { continue }
            let (e0x, e0y) = (u1 - u0, v1 - v0), (e1x, e1y) = (u2 - u0, v2 - v0)
            let d00 = e0x * e0x + e0y * e0y, d01 = e0x * e1x + e0y * e1y, d11 = e1x * e1x + e1y * e1y
            let denominator = d00 * d11 - d01 * d01
            guard abs(denominator) > 1e-10 else { continue }
            let inverse = 1 / denominator
            for y in y0 ... y1 {
                for x in x0 ... x1 {
                    let (px, py) = (Float(x) - u0, Float(y) - v0)
                    let d02 = px * e0x + py * e0y, d12 = px * e1x + py * e1y
                    let b1 = (d11 * d02 - d01 * d12) * inverse
                    let b2 = (d00 * d12 - d01 * d02) * inverse
                    let eps: Float = -1e-4
                    guard b1 >= eps, b2 >= eps, b1 + b2 <= 1 - eps else { continue }
                    let b0 = 1 - b1 - b2
                    let t = (y * size + x) * 3
                    for k in 0 ..< 3 {
                        positions[t + k] = b0 * m.positions[3 * i0 + k] + b1 * m.positions[3 * i1 + k] + b2 * m.positions[3 * i2 + k]
                    }
                    mask[y * size + x] = true
                }
            }
        }
        return (positions, mask)
    }

    /// `_grid_sample_3d_sparse_batched`: trilinear over the eight voxel centres around each position, weights of
    /// missing voxels left out and the rest renormalized. Returns [count × channels].
    static func sample(_ voxels: Trellis2AttributeVoxels, at points: [Float]) -> [Float] {
        let n = voxels.coords.count / 3
        var table = Trellis2VoxelTable(capacity: n)
        for i in 0 ..< n { table.insert(voxels.coords[3 * i], voxels.coords[3 * i + 1], voxels.coords[3 * i + 2], Int32(i)) }
        let count = points.count / 3
        let c = voxels.channels
        var out = [Float](repeating: 0, count: count * c)
        let res = Float(voxels.resolution)
        let surface = voxels.surface
        // Per part: texels with no voxel among their eight, and of those, how many the wider search found.
        var misses = [Int](repeating: 0, count: 64)
        let fallback = ProcessInfo.processInfo.environment["TRELLIS2_NO_FALLBACK"] == nil
        misses.withUnsafeMutableBufferPointer { m in
        out.withUnsafeMutableBufferPointer { o in
            voxels.attributes.withUnsafeBufferPointer { attrs in
                points.withUnsafeBufferPointer { p in
                    DispatchQueue.concurrentPerform(iterations: 32) { part in
                        var acc = [Float](repeating: 0, count: c)
                        for i in count * part / 32 ..< count * (part + 1) / 32 {
                            var g = ((p[3 * i] + 0.5) * res, (p[3 * i + 1] + 0.5) * res, (p[3 * i + 2] + 0.5) * res)
                            if let surface {
                                // The nearest dual vertex among the voxels within two cells.
                                let cell = (Int32(g.0.rounded(.down)), Int32(g.1.rounded(.down)), Int32(g.2.rounded(.down)))
                                var best: (Float, Float, Float)? = nil
                                var bestDistance = Float.infinity
                                for dx: Int32 in -2 ... 2 {
                                    for dy: Int32 in -2 ... 2 {
                                        for dz: Int32 in -2 ... 2 {
                                            guard let j = table.find(cell.0 + dx, cell.1 + dy, cell.2 + dz) else { continue }
                                            let q = (surface[3 * Int(j)], surface[3 * Int(j) + 1], surface[3 * Int(j) + 2])
                                            let d = (q.0 - g.0) * (q.0 - g.0) + (q.1 - g.1) * (q.1 - g.1) + (q.2 - g.2) * (q.2 - g.2)
                                            if d < bestDistance { bestDistance = d; best = q }
                                        }
                                    }
                                }
                                if let best { g = best }
                            }
                            let lo = (Int32((g.0 - 0.5).rounded(.down)), Int32((g.1 - 0.5).rounded(.down)), Int32((g.2 - 0.5).rounded(.down)))
                            for k in 0 ..< c { acc[k] = 0 }
                            var total: Float = 0
                            for dx: Int32 in 0 ... 1 {
                                let wx = max(0, 1 - abs(Float(lo.0 + dx) + 0.5 - g.0))
                                for dy: Int32 in 0 ... 1 {
                                    let wy = max(0, 1 - abs(Float(lo.1 + dy) + 0.5 - g.1))
                                    for dz: Int32 in 0 ... 1 {
                                        let wz = max(0, 1 - abs(Float(lo.2 + dz) + 0.5 - g.2))
                                        guard let j = table.find(lo.0 + dx, lo.1 + dy, lo.2 + dz) else { continue }
                                        let w = wx * wy * wz
                                        total += w
                                        for k in 0 ..< c { acc[k] += w * attrs[Int(j) * c + k] }
                                    }
                                }
                            }
                            if total > 1e-12 {
                                for k in 0 ..< c { o[i * c + k] = acc[k] / total }
                                continue
                            }
                            m[2 * part] += 1
                            guard fallback else { continue }
                            // Decimation moved the surface off the voxels' shell: take the nearest voxel within
                            // four cells (the reference's GPU path projects back onto the full mesh instead).
                            let cell = (Int32(g.0.rounded(.down)), Int32(g.1.rounded(.down)), Int32(g.2.rounded(.down)))
                            var best: (Int32, Float)? = nil
                            search: for r: Int32 in 1 ... 4 {
                                for dx in -r ... r {
                                    for dy in -r ... r {
                                        for dz in -r ... r where max(abs(dx), abs(dy), abs(dz)) == r {
                                            guard let j = table.find(cell.0 + dx, cell.1 + dy, cell.2 + dz) else { continue }
                                            let d = pow(Float(cell.0 + dx) + 0.5 - g.0, 2) + pow(Float(cell.1 + dy) + 0.5 - g.1, 2)
                                                + pow(Float(cell.2 + dz) + 0.5 - g.2, 2)
                                            if best == nil || d < best!.1 { best = (j, d) }
                                        }
                                    }
                                }
                                if best != nil { break search }
                            }
                            if let (j, _) = best {
                                for k in 0 ..< c { o[i * c + k] = attrs[Int(j) * c + k] }
                                m[2 * part + 1] += 1
                            }
                        }
                    }
                }
            }
        }
        }
        let missed = stride(from: 0, to: 64, by: 2).reduce(0) { $0 + misses[$1] }
        let found = stride(from: 1, to: 64, by: 2).reduce(0) { $0 + misses[$1] }
        Emitter.shared.log("[trellis2] texels off the voxels: \(missed) of \(count) (\(found) filled from the nearest voxel)")
        return out
    }

    /// Fills the texels outside the charts (cv2.inpaint's job in the reference): a few rings grown from the charts'
    /// edges, then push-pull for the rest. `image` [size² × channels].
    static func fillGaps(_ image: inout [Float], mask: [Bool], size: Int, channels c: Int) {
        var known = mask
        // Rings: each empty texel next to known ones takes their mean.
        for _ in 0 ..< 8 {
            var grown = known
            var values = image
            var changed = false
            var sum = [Float](repeating: 0, count: c)
            for y in 0 ..< size {
                for x in 0 ..< size where !known[y * size + x] {
                    for k in 0 ..< c { sum[k] = 0 }
                    var n: Float = 0
                    for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, 1), (-1, 1), (1, -1)] {
                        let (xx, yy) = (x + dx, y + dy)
                        guard xx >= 0, yy >= 0, xx < size, yy < size, known[yy * size + xx] else { continue }
                        for k in 0 ..< c { sum[k] += image[(yy * size + xx) * c + k] }
                        n += 1
                    }
                    if n > 0 {
                        for k in 0 ..< c { values[(y * size + x) * c + k] = sum[k] / n }
                        grown[y * size + x] = true
                        changed = true
                    }
                }
            }
            image = values
            known = grown
            if !changed { break }
        }
        // Push-pull: averages of known texels down a pyramid, then each unknown texel from the level above.
        var levels: [(values: [Float], weight: [Float], size: Int)] = []
        var values = image
        var weight = known.map { $0 ? Float(1) : 0 }
        var s = size
        for i in 0 ..< s * s where weight[i] == 0 { for k in 0 ..< c { values[i * c + k] = 0 } }
        levels.append((values, weight, s))
        while s > 1 {
            let h = (s + 1) / 2
            var v2 = [Float](repeating: 0, count: h * h * c)
            var w2 = [Float](repeating: 0, count: h * h)
            for y in 0 ..< s {
                for x in 0 ..< s {
                    let w = weight[y * s + x]
                    guard w > 0 else { continue }
                    let t = (y / 2) * h + x / 2
                    w2[t] += w
                    for k in 0 ..< c { v2[t * c + k] += values[(y * s + x) * c + k] * w }
                }
            }
            for t in 0 ..< h * h where w2[t] > 0 {
                for k in 0 ..< c { v2[t * c + k] /= w2[t] }
                w2[t] = 1
            }
            values = v2; weight = w2; s = h
            levels.append((values, weight, s))
        }
        for level in stride(from: levels.count - 2, through: 0, by: -1) {
            let upper = levels[level + 1]
            var current = levels[level]
            for y in 0 ..< current.size {
                for x in 0 ..< current.size where current.weight[y * current.size + x] == 0 {
                    let t = (y / 2) * upper.size + x / 2
                    for k in 0 ..< c { current.values[(y * current.size + x) * c + k] = upper.values[t * c + k] }
                    current.weight[y * current.size + x] = 1
                }
            }
            levels[level] = current
        }
        let filled = levels[0].values
        for i in 0 ..< size * size where !known[i] { for k in 0 ..< c { image[i * c + k] = filled[i * c + k] } }
    }

    // MARK: GLB

    public struct Written {
        public let vertices: Int
        public let faces: Int
        public let bytes: Int
    }

    /// Bakes the attributes into `textureSize`² textures and writes the GLB (turned as the reference turns it: x, z, −y).
    /// Texel row r holds v = r / (size − 1), and glTF's v runs down the image, so the UVs go in as they are (the
    /// reference flips v and trimesh's exporter flips it back).
    public static func writeGLB(_ m: Unwrapped, voxels: Trellis2AttributeVoxels, textureSize: Int, to url: URL) throws -> Written {
        let size = textureSize
        let (texelPositions, mask) = rasterize(m, size: size)
        var points = [Float]()
        var where_ = [Int]()
        for i in 0 ..< size * size where mask[i] {
            points += texelPositions[3 * i ..< 3 * i + 3]
            where_.append(i)
        }
        let c = voxels.channels
        let sampled = sample(voxels, at: points)
        var image = [Float](repeating: 0, count: size * size * c)
        for (n, i) in where_.enumerated() { for k in 0 ..< c { image[i * c + k] = sampled[n * c + k] } }
        fillGaps(&image, mask: mask, size: size, channels: c)

        func byte(_ v: Float) -> UInt8 { UInt8(max(0, min(255, v * 255))) }
        var baseColour = [UInt8](repeating: 0, count: size * size * 3)
        var metallicRoughness = [UInt8](repeating: 0, count: size * size * 3)
        for i in 0 ..< size * size {
            for k in 0 ..< 3 { baseColour[3 * i + k] = byte(image[i * c + k]) }
            metallicRoughness[3 * i + 1] = byte(image[i * c + 4])
            metallicRoughness[3 * i + 2] = byte(image[i * c + 3])
        }
        let colourPNG = try png(rgb: baseColour, side: size)
        let materialPNG = try png(rgb: metallicRoughness, side: size)

        let vertices = m.positions.count / 3
        var positions = [Float](repeating: 0, count: 3 * vertices)
        var normals = [Float](repeating: 0, count: 3 * vertices)
        var uv = [Float](repeating: 0, count: 2 * vertices)
        var low: [Float] = [.infinity, .infinity, .infinity], high: [Float] = [-.infinity, -.infinity, -.infinity]
        for i in 0 ..< vertices {
            let p = [m.positions[3 * i], m.positions[3 * i + 2], -m.positions[3 * i + 1]]
            for k in 0 ..< 3 { positions[3 * i + k] = p[k]; low[k] = min(low[k], p[k]); high[k] = max(high[k], p[k]) }
            normals[3 * i] = m.normals[3 * i]
            normals[3 * i + 1] = m.normals[3 * i + 2]
            normals[3 * i + 2] = -m.normals[3 * i + 1]
            uv[2 * i] = m.uv[2 * i]
            uv[2 * i + 1] = m.uv[2 * i + 1]
        }
        let glb = container(positions: positions, normals: normals, uv: uv, indices: m.faces, colour: colourPNG,
                            material: materialPNG, vertices: vertices, low: low, high: high)
        let staging = url.deletingLastPathComponent().appending(path: ".\(url.lastPathComponent).partial")
        try glb.write(to: staging)
        if FileManager.default.fileExists(atPath: url.path) { try FileManager.default.removeItem(at: url) }
        try FileManager.default.moveItem(at: staging, to: url)
        return Written(vertices: vertices, faces: m.faces.count / 3, bytes: glb.count)
    }

    static func png(rgb: [UInt8], side: Int) throws -> Data {
        let data = NSMutableData()
        guard let provider = CGDataProvider(data: Data(rgb) as CFData),
              let image = CGImage(width: side, height: side, bitsPerComponent: 8, bitsPerPixel: 24, bytesPerRow: side * 3,
                                  space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
              let destination = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil)
        else { throw CocoaError(.fileWriteUnknown) }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw CocoaError(.fileWriteUnknown) }
        return data as Data
    }

    static func container(positions: [Float], normals: [Float], uv: [Float], indices: [UInt32], colour: Data, material: Data,
                          vertices: Int, low: [Float], high: [Float]) -> Data {
        var binary = Data()
        var views: [[String: Int]] = []
        func append(_ blob: Data) {
            binary.append(Data(repeating: 0, count: (4 - binary.count % 4) % 4))
            views.append(["buffer": 0, "byteOffset": binary.count, "byteLength": blob.count])
            binary.append(blob)
        }
        append(positions.withUnsafeBufferPointer { Data(buffer: $0) })
        append(normals.withUnsafeBufferPointer { Data(buffer: $0) })
        append(uv.withUnsafeBufferPointer { Data(buffer: $0) })
        append(indices.withUnsafeBufferPointer { Data(buffer: $0) })
        append(colour)
        append(material)
        binary.append(Data(repeating: 0, count: (4 - binary.count % 4) % 4))
        let gltf: [String: Any] = [
            "asset": ["version": "2.0", "generator": "turbo-engine \(Engine.version) trellis2"],
            "scene": 0, "scenes": [["nodes": [0]]], "nodes": [["mesh": 0]],
            "meshes": [["primitives": [["mode": 4, "attributes": ["POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2], "indices": 3, "material": 0]]]],
            "materials": [[
                "pbrMetallicRoughness": [
                    "baseColorTexture": ["index": 0], "metallicRoughnessTexture": ["index": 1],
                    "baseColorFactor": [1, 1, 1, 1], "metallicFactor": 1, "roughnessFactor": 1,
                ],
                "alphaMode": "OPAQUE", "doubleSided": true,
            ]],
            "textures": [["source": 0, "sampler": 0], ["source": 1, "sampler": 0]],
            "images": [["bufferView": 4, "mimeType": "image/png"], ["bufferView": 5, "mimeType": "image/png"]],
            "samplers": [["magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497]],
            "buffers": [["byteLength": binary.count]],
            "bufferViews": views,
            "accessors": [
                ["bufferView": 0, "componentType": 5126, "count": vertices, "type": "VEC3", "min": low, "max": high],
                ["bufferView": 1, "componentType": 5126, "count": vertices, "type": "VEC3"],
                ["bufferView": 2, "componentType": 5126, "count": vertices, "type": "VEC2"],
                ["bufferView": 3, "componentType": 5125, "count": indices.count, "type": "SCALAR"],
            ],
        ]
        var text = (try? JSONSerialization.data(withJSONObject: gltf, options: [.sortedKeys, .withoutEscapingSlashes])) ?? Data()
        text.append(Data(repeating: 0x20, count: (4 - text.count % 4) % 4))
        var out = Data()
        func u32(_ value: Int) { withUnsafeBytes(of: UInt32(value).littleEndian) { out.append(contentsOf: $0) } }
        u32(0x4654_6C67); u32(2); u32(12 + 8 + text.count + 8 + binary.count)
        u32(text.count); u32(0x4E4F_534A); out.append(text)
        u32(binary.count); u32(0x004E_4942); out.append(binary)
        return out
    }
}
