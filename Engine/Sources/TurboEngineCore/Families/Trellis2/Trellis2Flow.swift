import Foundation
import MLX
import MLXNN

// TRELLIS.2's flow transformers: `SparseStructureFlowModel` (the 16³ structure latent, dense) and `SLatFlowModel`
// (the structured latents for shape and texture, on sparse voxels). Both are the same stack, 30 modulated
// cross-attention blocks of 1536 channels in bfloat16 with a shared adaLN modulation, QK RMS norms and a 3D rotary
// embedding on the voxels' coordinates; on one object the sparse one is the dense one over a list of tokens.
// Guidance runs the conditional and the unconditional pass as a batch of two.

/// A flow checkpoint's `args`.
public struct Trellis2FlowConfig: Equatable, Sendable {
    public var resolution = 16
    public var inChannels = 8
    public var outChannels = 8
    public var modelChannels = 1536
    public var condChannels = 1024
    public var blocks = 30
    public var heads = 12
    public var mlpRatio = 5.3334
    public var headDim: Int { modelChannels / heads }
    public var mlpChannels: Int { Int(Double(modelChannels) * mlpRatio) }

    static func read(_ url: URL) throws -> Trellis2FlowConfig {
        guard let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let args = json["args"] as? [String: Any]
        else { throw Trellis2Error.unreadable(url) }
        func int(_ key: String) -> Int? { (args[key] as? NSNumber)?.intValue }
        if let pe = args["pe_mode"] as? String, pe != "rope" { throw Trellis2Error.unsupported("the position embedding \(pe)") }
        if (args["share_mod"] as? Bool) == false { throw Trellis2Error.unsupported("a flow model without shared modulation") }
        var c = Trellis2FlowConfig()
        c.resolution = int("resolution") ?? c.resolution
        c.inChannels = int("in_channels") ?? c.inChannels
        c.outChannels = int("out_channels") ?? c.outChannels
        c.modelChannels = int("model_channels") ?? c.modelChannels
        c.condChannels = int("cond_channels") ?? c.condChannels
        c.blocks = int("num_blocks") ?? c.blocks
        c.heads = int("num_heads") ?? c.heads
        c.mlpRatio = (args["mlp_ratio"] as? NSNumber)?.doubleValue ?? c.mlpRatio
        return c
    }
}

/// `MultiHeadRMSNorm`: each head's vector L2-normalized (in float32), times gamma and √D.
final class Trellis2HeadNorm: Module {
    let gamma: MLXArray

    init(heads: Int, dim: Int) {
        gamma = MLXArray.ones([heads, dim])
        super.init()
    }

    /// x [..., heads, dim].
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = x.asType(.float32)
        let norm = maximum(sqrt((h * h).sum(axis: -1, keepDims: true)), MLXArray(Float(1e-12)))
        let scale = Float(x.dim(-1)).squareRoot()
        return (h / norm * gamma.asType(.float32) * scale).asType(x.dtype)
    }
}

/// The rotary table for voxel coordinates: per axis `headDim / 6` frequencies 1 / 10000^(i/n), the three axes'
/// phases side by side and padded with zero phases to `headDim / 2`. cos and sin [N, headDim / 2], float32.
public func trellis2Rope(coords: [Int32], headDim: Int) -> (cos: MLXArray, sin: MLXArray) {
    let n = coords.count / 3
    let perAxis = headDim / 2 / 3
    let half = headDim / 2
    let freqs = (0 ..< perAxis).map { 1 / pow(10000, Double($0) / Double(perAxis)) }
    var phases = [Float](repeating: 0, count: n * half)
    for i in 0 ..< n {
        for axis in 0 ..< 3 {
            let c = Double(coords[3 * i + axis])
            for f in 0 ..< perAxis { phases[i * half + axis * perAxis + f] = Float(c * freqs[f]) }
        }
    }
    let table = MLXArray(phases).reshaped([n, half])
    return (MLX.cos(table), MLX.sin(table))
}

/// Rotates pairs (x[2i], x[2i+1]) as complex numbers, in float32: x [B, N, H, D], cos/sin [N, D/2].
func trellis2ApplyRope(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
    let shape = x.shape
    let pairs = x.asType(.float32).reshaped(Array(shape.dropLast()) + [shape.last! / 2, 2])
    let x1 = pairs[.ellipsis, 0], x2 = pairs[.ellipsis, 1]
    let c = cos.expandedDimensions(axis: 1), s = sin.expandedDimensions(axis: 1)
    let rotated = stacked([x1 * c - x2 * s, x1 * s + x2 * c], axis: -1)
    return rotated.reshaped(shape).asType(x.dtype)
}

final class Trellis2SelfAttention: Module {
    @ModuleInfo(key: "to_qkv") var toQKV: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear
    @ModuleInfo(key: "q_rms_norm") var qNorm: Trellis2HeadNorm
    @ModuleInfo(key: "k_rms_norm") var kNorm: Trellis2HeadNorm
    let heads: Int

    init(_ c: Trellis2FlowConfig) {
        heads = c.heads
        _toQKV.wrappedValue = Linear(c.modelChannels, 3 * c.modelChannels)
        _toOut.wrappedValue = Linear(c.modelChannels, c.modelChannels)
        _qNorm.wrappedValue = Trellis2HeadNorm(heads: c.heads, dim: c.headDim)
        _kNorm.wrappedValue = Trellis2HeadNorm(heads: c.heads, dim: c.headDim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let (b, n, dim) = (x.dim(0), x.dim(1), x.dim(2))
        let d = dim / heads
        let qkv = toQKV(x).reshaped([b, n, 3, heads, d])
        let q = trellis2ApplyRope(qNorm(qkv[0..., 0..., 0]), cos: cos, sin: sin)
        let k = trellis2ApplyRope(kNorm(qkv[0..., 0..., 1]), cos: cos, sin: sin)
        let v = qkv[0..., 0..., 2]
        let out = MLXFast.scaledDotProductAttention(
            queries: q.transposed(0, 2, 1, 3), keys: k.transposed(0, 2, 1, 3), values: v.transposed(0, 2, 1, 3),
            scale: 1 / Float(d).squareRoot(), mask: nil)
        return toOut(out.transposed(0, 2, 1, 3).reshaped([b, n, dim]))
    }
}

final class Trellis2CrossAttention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_kv") var toKV: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear
    @ModuleInfo(key: "q_rms_norm") var qNorm: Trellis2HeadNorm
    @ModuleInfo(key: "k_rms_norm") var kNorm: Trellis2HeadNorm
    let heads: Int

    init(_ c: Trellis2FlowConfig) {
        heads = c.heads
        _toQ.wrappedValue = Linear(c.modelChannels, c.modelChannels)
        _toKV.wrappedValue = Linear(c.condChannels, 2 * c.modelChannels)
        _toOut.wrappedValue = Linear(c.modelChannels, c.modelChannels)
        _qNorm.wrappedValue = Trellis2HeadNorm(heads: c.heads, dim: c.headDim)
        _kNorm.wrappedValue = Trellis2HeadNorm(heads: c.heads, dim: c.headDim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray) -> MLXArray {
        let (b, n, dim) = (x.dim(0), x.dim(1), x.dim(2))
        let d = dim / heads
        let m = context.dim(1)
        let q = qNorm(toQ(x).reshaped([b, n, heads, d]))
        let kv = toKV(context).reshaped([b, m, 2, heads, d])
        let k = kNorm(kv[0..., 0..., 0])
        let v = kv[0..., 0..., 1]
        let out = MLXFast.scaledDotProductAttention(
            queries: q.transposed(0, 2, 1, 3), keys: k.transposed(0, 2, 1, 3), values: v.transposed(0, 2, 1, 3),
            scale: 1 / Float(d).squareRoot(), mask: nil)
        return toOut(out.transposed(0, 2, 1, 3).reshaped([b, n, dim]))
    }
}

final class Trellis2FeedForward: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ c: Trellis2FlowConfig) {
        _fc1.wrappedValue = Linear(c.modelChannels, c.mlpChannels)
        _fc2.wrappedValue = Linear(c.mlpChannels, c.modelChannels)
        super.init()
    }

    /// GELU with the tanh approximation, as TRELLIS.2's `nn.GELU(approximate="tanh")`; trellis2-mlx runs the exact
    /// one, which `TRELLIS2_EXACT_GELU=1` selects for comparing with its recordings.
    static let exact = ProcessInfo.processInfo.environment["TRELLIS2_EXACT_GELU"] == "1"
    func callAsFunction(_ x: MLXArray) -> MLXArray { fc2(Self.exact ? gelu(fc1(x)) : geluApproximate(fc1(x))) }
}

final class Trellis2FlowBlock: Module {
    let modulation: MLXArray
    @ModuleInfo(key: "norm2") var norm2: Trellis2LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: Trellis2SelfAttention
    @ModuleInfo(key: "cross_attn") var crossAttn: Trellis2CrossAttention
    @ModuleInfo(key: "mlp") var mlp: Trellis2FeedForward

    init(_ c: Trellis2FlowConfig) {
        modulation = MLXArray.zeros([6 * c.modelChannels])
        _norm2.wrappedValue = Trellis2LayerNorm(c.modelChannels, affine: true, eps: 1e-6)
        _selfAttn.wrappedValue = Trellis2SelfAttention(c)
        _crossAttn.wrappedValue = Trellis2CrossAttention(c)
        _mlp.wrappedValue = Trellis2FeedForward(c)
        super.init()
    }

    /// x [B, N, C], mod [B, 6C], context [B, M, cond] (all bfloat16).
    func callAsFunction(_ x: MLXArray, mod: MLXArray, context: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let mods = (modulation.asType(mod.dtype) + mod).expandedDimensions(axis: 1).split(parts: 6, axis: -1)
        let (shiftMSA, scaleMSA, gateMSA, shiftMLP, scaleMLP, gateMLP) = (mods[0], mods[1], mods[2], mods[3], mods[4], mods[5])
        var h = trellis2LayerNorm(x, weight: nil, bias: nil, eps: 1e-6)
        h = h * (1 + scaleMSA) + shiftMSA
        var x = x + selfAttn(h, cos: cos, sin: sin) * gateMSA
        x = x + crossAttn(norm2(x), context: context)
        h = trellis2LayerNorm(x, weight: nil, bias: nil, eps: 1e-6)
        h = h * (1 + scaleMLP) + shiftMLP
        return x + mlp(h) * gateMLP
    }
}

final class Trellis2TimestepEmbedder: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ channels: Int) {
        _fc1.wrappedValue = Linear(256, channels)
        _fc2.wrappedValue = Linear(channels, channels)
        super.init()
    }

    /// t (already × 1000) → [1, C]: cos then sin of t / 10000^(i/128), through the MLP.
    func callAsFunction(_ t: Float) -> MLXArray {
        let half = 128
        let freqs = (0 ..< half).map { Float(exp(-log(10000.0) * Double($0) / Double(half))) }
        let args = MLXArray(freqs.map { t * $0 }).reshaped([1, half])
        let embedding = concatenated([MLX.cos(args), MLX.sin(args)], axis: -1)
        return fc2(silu(fc1(embedding)))
    }
}

/// `SparseStructureFlowModel` and `SLatFlowModel`.
public final class Trellis2FlowModel: Module {
    public let config: Trellis2FlowConfig
    @ModuleInfo(key: "input_layer") var inputLayer: Linear
    @ModuleInfo(key: "t_embedder") var tEmbedder: Trellis2TimestepEmbedder
    @ModuleInfo(key: "adaLN_modulation") var adaLNModulation: Linear
    @ModuleInfo(key: "blocks") var blocks: [Trellis2FlowBlock]
    @ModuleInfo(key: "out_layer") var outLayer: Linear

    init(_ c: Trellis2FlowConfig) {
        config = c
        _inputLayer.wrappedValue = Linear(c.inChannels, c.modelChannels)
        _tEmbedder.wrappedValue = Trellis2TimestepEmbedder(c.modelChannels)
        _adaLNModulation.wrappedValue = Linear(c.modelChannels, 6 * c.modelChannels)
        _blocks.wrappedValue = (0 ..< c.blocks).map { _ in Trellis2FlowBlock(c) }
        _outLayer.wrappedValue = Linear(c.modelChannels, c.outChannels)
        super.init()
    }

    /// `name.safetensors` and `name.json` (bfloat16 as stored).
    public static func load(_ base: URL) throws -> Trellis2FlowModel {
        let config = try Trellis2FlowConfig.read(base.appendingPathExtension("json"))
        let model = Trellis2FlowModel(config)
        var tensors: [String: MLXArray] = [:]
        for (key, value) in try loadArrays(url: base.appendingPathExtension("safetensors")) {
            let name = key.replacingOccurrences(of: "t_embedder.mlp.0.", with: "t_embedder.fc1.")
                .replacingOccurrences(of: "t_embedder.mlp.2.", with: "t_embedder.fc2.")
                .replacingOccurrences(of: "adaLN_modulation.1.", with: "adaLN_modulation.")
                .replacingOccurrences(of: ".mlp.mlp.0.", with: ".mlp.fc1.")
                .replacingOccurrences(of: ".mlp.mlp.2.", with: ".mlp.fc2.")
            tensors[name] = value.asType(.bfloat16)
        }
        try WeightLoading.apply(tensors, to: model)
        eval(model)
        return model
    }

    /// The velocity for tokens x [B, N, in] (float32) at time `t` (in [0, 1]) with the image's tokens `cond`
    /// [B, M, 1024]; `rope` the coordinates' rotary table. Returns [B, N, out] in float32.
    public func callAsFunction(_ x: MLXArray, t: Float, cond: MLXArray, rope: (cos: MLXArray, sin: MLXArray)) -> MLXArray {
        var h = inputLayer(x.asType(.float32)).asType(.bfloat16)
        let mod = adaLNModulation(silu(tEmbedder(1000 * t).asType(.float32))).asType(.bfloat16)
        let context = cond.asType(.bfloat16)
        for block in blocks {
            h = block(h, mod: mod, context: context, cos: rope.cos, sin: rope.sin)
        }
        let normed = trellis2LayerNorm(h.asType(.float32), weight: nil, bias: nil, eps: 1e-5)
        return outLayer(normed).asType(.float32)
    }
}

/// `FlowEulerGuidanceIntervalSampler`: Euler steps on t from 1 to 0 rescaled by `rescaleT`, classifier-free
/// guidance inside `interval` with the reference's x₀ std rescale.
public struct Trellis2Sampler {
    public var steps: Int
    public var guidance: Float
    public var rescale: Float
    public var interval: (Float, Float)
    public var rescaleT: Float
    public var sigmaMin: Float = 1e-5

    public init(steps: Int, guidance: Float, rescale: Float, interval: (Float, Float), rescaleT: Float) {
        (self.steps, self.guidance, self.rescale, self.interval, self.rescaleT) = (steps, guidance, rescale, interval, rescaleT)
    }

    /// The times, from 1 to 0.
    public var times: [Float] {
        (0 ... steps).map { i in
            let t = 1 - Double(i) / Double(steps)
            return Float(Double(rescaleT) * t / (1 + Double(rescaleT - 1) * t))
        }
    }

    /// `model(x, t, cond)` for a batch: `x` [1, N, C] noise → the sample. `cond` [1, M, D]; the unconditional
    /// context is zeros.
    public func run(noise: MLXArray, cond: MLXArray, model: (MLXArray, Float, MLXArray) -> MLXArray,
                    progress: (Int, Int) -> Void, isCancelled: () -> Bool) throws -> MLXArray {
        var x = noise
        let both = concatenated([cond, zeros(like: cond)], axis: 0)
        let ts = times
        for i in 0 ..< steps {
            if isCancelled() { throw GenerationError.cancelled }
            let (t, previous) = (ts[i], ts[i + 1])
            let guided = guidance != 1 && interval.0 <= t && t <= interval.1
            var v: MLXArray
            if guided {
                let out = model(concatenated([x, x], axis: 0), t, both)
                let positive = out[0 ..< 1], negative = out[1 ..< 2]
                v = guidance * positive + (1 - guidance) * negative
                if rescale > 0 {
                    let scale = sigmaMin + (1 - sigmaMin) * t
                    let x0Positive = (1 - sigmaMin) * x - scale * positive
                    let x0Guided = (1 - sigmaMin) * x - scale * v
                    func std(_ a: MLXArray) -> MLXArray {
                        let centred = a - a.mean()
                        return sqrt((centred * centred).sum() / Float(a.size - 1))
                    }
                    let rescaled = x0Guided * (std(x0Positive) / std(x0Guided))
                    let x0 = rescale * rescaled + (1 - rescale) * x0Guided
                    v = ((1 - sigmaMin) * x - x0) / scale
                }
            } else {
                v = model(x, t, cond)
            }
            x = x - (t - previous) * v
            eval(x)
            progress(i + 1, steps)
        }
        return x
    }
}
