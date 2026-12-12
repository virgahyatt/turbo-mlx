import Foundation
import MLX
import MLXNN

// TRELLIS.2's sparse voxels (`trellis2.modules.sparse`, one object, so the batch column is left out): the active
// voxels' coordinates live on the CPU, their features in MLX. A grid keeps what the reference caches on a
// SparseTensor's spatial cache: the submanifold convolution's neighbour map, and the children a subdivision made.

/// The active voxels of one level: `coords` x, y, z for each, in order.
public final class Trellis2Grid {
    public let coords: [Int32]
    public var count: Int { coords.count / 3 }
    private var neighbours: MLXArray?
    /// The level below, made by `subdivided(_:)`: its grid and, for each child, `parent * 8 + subindex`.
    public private(set) var child: (grid: Trellis2Grid, source: MLXArray)?

    public init(coords: [Int32]) { self.coords = coords }

    /// The coordinates [count, 3] as int32.
    public var coordsArray: MLXArray { MLXArray(coords).reshaped([count, 3]) }

    /// For a 3×3×3 submanifold convolution: [count, 27] indices of each voxel's neighbours, offsets in (dx, dy, dz)
    /// order with dz fastest; a missing neighbour is `count` (a zero row appended to the features).
    public func neighbourMap() -> MLXArray {
        if let neighbours { return neighbours }
        let n = count
        var table = Trellis2VoxelTable(capacity: n)
        coords.withUnsafeBufferPointer { c in
            for i in 0 ..< n { table.insert(c[3 * i], c[3 * i + 1], c[3 * i + 2], Int32(i)) }
        }
        var map = [Int32](repeating: Int32(n), count: n * 27)
        coords.withUnsafeBufferPointer { c in
            map.withUnsafeMutableBufferPointer { m in
                DispatchQueue.concurrentPerform(iterations: 16) { part in
                    let lo = n * part / 16, hi = n * (part + 1) / 16
                    for i in lo ..< hi {
                        let (x, y, z) = (c[3 * i], c[3 * i + 1], c[3 * i + 2])
                        var k = 0
                        for dx: Int32 in -1 ... 1 {
                            for dy: Int32 in -1 ... 1 {
                                for dz: Int32 in -1 ... 1 {
                                    if let j = table.find(x + dx, y + dy, z + dz) { m[27 * i + k] = j }
                                    k += 1
                                }
                            }
                        }
                    }
                }
            }
        }
        let result = MLXArray(map).reshaped([n, 27])
        neighbours = result
        return result
    }

    /// `SparseChannel2Spatial` with a subdivision: each voxel splits into the children its `mask` [count × 8] (as
    /// bytes, 0 or 1) keeps, child k at `2 * coords + (k & 1, k >> 1 & 1, k >> 2 & 1)`, in voxel then child order.
    /// The result is kept, so later layers (and the texture decoder, guided by the same mask) reuse it.
    @discardableResult
    public func subdivided(_ mask: [UInt8]) -> (grid: Trellis2Grid, source: MLXArray) {
        var coords = [Int32]()
        var source = [Int32]()
        coords.reserveCapacity(mask.count * 3)
        source.reserveCapacity(mask.count)
        for i in 0 ..< count {
            let (x, y, z) = (self.coords[3 * i] * 2, self.coords[3 * i + 1] * 2, self.coords[3 * i + 2] * 2)
            for k in 0 ..< 8 where mask[8 * i + k] != 0 {
                coords.append(x + Int32(k & 1))
                coords.append(y + Int32(k >> 1 & 1))
                coords.append(z + Int32(k >> 2 & 1))
                source.append(Int32(8 * i + k))
            }
        }
        let result = (Trellis2Grid(coords: coords), MLXArray(source))
        child = result
        return result
    }

    /// Drops the neighbour maps of this grid and the levels below (memory between uses).
    public func releaseMaps() {
        neighbours = nil
        child?.grid.releaseMaps()
    }
}

/// An open-addressing hash of voxel coordinates → index, for building neighbour maps.
struct Trellis2VoxelTable {
    private var keys: [UInt64]
    private var values: [Int32]
    private let mask: Int
    private static let empty = UInt64.max

    init(capacity: Int) {
        var size = 16
        while size < 2 * max(capacity, 1) { size <<= 1 }
        keys = [UInt64](repeating: Self.empty, count: size)
        values = [Int32](repeating: -1, count: size)
        mask = size - 1
    }

    @inline(__always) static func key(_ x: Int32, _ y: Int32, _ z: Int32) -> UInt64? {
        guard x >= 0, y >= 0, z >= 0, x < 1 << 20, y < 1 << 20, z < 1 << 20 else { return nil }
        return UInt64(x) << 40 | UInt64(y) << 20 | UInt64(z)
    }

    @inline(__always) static func slot(_ key: UInt64, _ mask: Int) -> Int {
        Int(truncatingIfNeeded: (key &* 0x9E37_79B9_7F4A_7C15) >> 20) & mask
    }

    mutating func insert(_ x: Int32, _ y: Int32, _ z: Int32, _ value: Int32) {
        guard let key = Self.key(x, y, z) else { return }
        var s = Self.slot(key, mask)
        while keys[s] != Self.empty && keys[s] != key { s = (s + 1) & mask }
        keys[s] = key
        values[s] = value
    }

    @inline(__always) func find(_ x: Int32, _ y: Int32, _ z: Int32) -> Int32? {
        guard let key = Self.key(x, y, z) else { return nil }
        var s = Self.slot(key, mask)
        while true {
            let k = keys[s]
            if k == key { return values[s] }
            if k == Self.empty { return nil }
            s = (s + 1) & mask
        }
    }
}

/// Features on a grid.
public struct Trellis2SparseTensor {
    public var feats: MLXArray
    public let grid: Trellis2Grid

    public init(feats: MLXArray, grid: Trellis2Grid) {
        self.feats = feats
        self.grid = grid
    }

    public func replacing(_ feats: MLXArray) -> Trellis2SparseTensor { Trellis2SparseTensor(feats: feats, grid: grid) }
}

/// `LayerNorm32`: in float32, back to the input's type; `weight` and `bias` optional (affine or not).
func trellis2LayerNorm(_ x: MLXArray, weight: MLXArray?, bias: MLXArray?, eps: Float) -> MLXArray {
    let h = x.asType(.float32)
    let centred = h - h.mean(axis: -1, keepDims: true)
    var y = centred * rsqrt((centred * centred).mean(axis: -1, keepDims: true) + eps)
    if let weight { y = y * weight.asType(.float32) }
    if let bias { y = y + bias.asType(.float32) }
    return y.asType(x.dtype)
}

final class Trellis2LayerNorm: Module {
    let weight: MLXArray?
    let bias: MLXArray?
    let eps: Float

    init(_ dims: Int, affine: Bool, eps: Float) {
        self.eps = eps
        weight = affine ? MLXArray.ones([dims]) : nil
        bias = affine ? MLXArray.zeros([dims]) : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { trellis2LayerNorm(x, weight: weight, bias: bias, eps: eps) }
}

/// `SparseConv3d` (3×3×3, submanifold, stride 1): the checkpoint's weight [out, 3, 3, 3, in].
final class Trellis2SparseConv: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "bias") var bias: MLXArray
    let input: Int, output: Int

    init(_ input: Int, _ output: Int) {
        (self.input, self.output) = (input, output)
        _weight.wrappedValue = MLXArray.zeros([output, 3, 3, 3, input])
        _bias.wrappedValue = MLXArray.zeros([output])
        super.init()
    }

    /// Each voxel's 27 neighbours gathered into one row [27 × in], times the weight as [27 × in, out]: in chunks
    /// of voxels, so the gathered rows stay under ~256 MB.
    func callAsFunction(_ x: Trellis2SparseTensor) -> Trellis2SparseTensor {
        let n = x.grid.count
        let map = x.grid.neighbourMap()
        let w = weight.reshaped([output, 27 * input]).transposed(1, 0).asType(x.feats.dtype)
        let padded = concatenated([x.feats, MLXArray.zeros([1, input], dtype: x.feats.dtype)], axis: 0)
        let rowBytes = 27 * input * 2
        let chunk = max(1024, (256 << 20) / rowBytes)
        if n <= chunk {
            let gathered = padded[map].reshaped([n, 27 * input])
            return x.replacing(matmul(gathered, w) + bias.asType(x.feats.dtype))
        }
        var parts: [MLXArray] = []
        var start = 0
        while start < n {
            let end = min(n, start + chunk)
            let gathered = padded[map[start ..< end]].reshaped([end - start, 27 * input])
            let part = matmul(gathered, w) + bias.asType(x.feats.dtype)
            eval(part)
            parts.append(part)
            start = end
        }
        return x.replacing(concatenated(parts, axis: 0))
    }
}
