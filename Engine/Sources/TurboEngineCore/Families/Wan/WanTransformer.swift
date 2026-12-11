import Foundation
import MLX
import MLXNN

// Wan 2.x's diffusion transformer (diffusers' `WanTransformer3DModel`, the official `WanModel`), as the official code
// runs it under its autocast: the latents patched 1 × 2 × 2 into tokens, 40 blocks of modulated self-attention with
// a 3-axis rotary embedding (frames, rows, columns), cross-attention to the umT5 text and a modulated GELU
// feed-forward, then the modulated head. The residual stream, every layer norm, the time embedding and the modulation
// stay in float32; the projections and the attention run in the weights' dtype (bf16, or quantized). Latents are
// channels-last [F, H, W, C]. `keys(_:)` maps the diffusers checkpoint onto this tree.

/// `torch.nn.RMSNorm` over the whole width (q and k before the heads split, `rms_norm_across_heads`).
final class WanRMSNorm: Module {
    @ParameterInfo var weight: MLXArray
    let eps: Float

    init(_ dimensions: Int, eps: Float) {
        self.eps = eps
        _weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

/// The affine layer norm before the cross-attention (`norm2` in diffusers, `norm3` in the official code), in float32.
final class WanAffineLayerNorm: Module {
    @ParameterInfo var weight: MLXArray
    @ParameterInfo var bias: MLXArray
    let eps: Float

    init(_ dimensions: Int, eps: Float) {
        self.eps = eps
        _weight.wrappedValue = MLXArray.ones([dimensions])
        _bias.wrappedValue = MLXArray.zeros([dimensions])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.layerNorm(x.asType(.float32), weight: weight.asType(.float32), bias: bias.asType(.float32), eps: eps)
    }
}

/// `nn.LayerNorm(elementwise_affine=False)` in float32.
func wanLayerNorm(_ x: MLXArray, eps: Float) -> MLXArray {
    MLXFast.layerNorm(x.asType(.float32), weight: nil, bias: nil, eps: eps)
}

/// The rotary phases of a grid of `frames` × `rows` × `columns` tokens: cos and sin [L, 1, D/2] in float32. Each
/// head's D/2 pairs are split 22 / 21 / 21 (for D = 128) between the frame, row and column indices, each axis with its
/// own frequencies `1 / 10000^(2i / d)` over its own width d (44, 42, 42), worked out in float64 as `rope_params` does.
public struct WanRotary {
    public let cos: MLXArray
    public let sin: MLXArray

    public init(frames: Int, rows: Int, columns: Int, headDim: Int, theta: Double = 10_000) {
        let half = headDim / 2
        let axisWidth = 2 * (headDim / 6)
        let frameWidth = headDim - 2 * axisWidth
        // Each axis's pairs: (offset in the half, count, width the frequencies are spread over).
        let axes = [(0, frameWidth / 2, frameWidth), (frameWidth / 2, axisWidth / 2, axisWidth),
                    (frameWidth / 2 + axisWidth / 2, axisWidth / 2, axisWidth)]
        func frequencies(count: Int, width: Int) -> [Double] {
            (0 ..< count).map { 1 / pow(theta, Double(2 * $0) / Double(width)) }
        }
        let tables = axes.map { frequencies(count: $0.1, width: $0.2) }
        let length = frames * rows * columns
        var cosines = [Float](repeating: 0, count: length * half)
        var sines = [Float](repeating: 0, count: length * half)
        var token = 0
        for f in 0 ..< frames {
            for r in 0 ..< rows {
                for c in 0 ..< columns {
                    let positions = [f, r, c]
                    for (axis, (offset, count, _)) in axes.enumerated() {
                        for i in 0 ..< count {
                            let angle = Double(positions[axis]) * tables[axis][i]
                            cosines[token * half + offset + i] = Float(Foundation.cos(angle))
                            sines[token * half + offset + i] = Float(Foundation.sin(angle))
                        }
                    }
                    token += 1
                }
            }
        }
        cos = MLXArray(cosines, [length, 1, half])
        sin = MLXArray(sines, [length, 1, half])
    }

    /// `rope_apply` on [B, L, heads·D]: each head's (even, odd) pairs rotated, in float32; back in `dtype`.
    func apply(_ x: MLXArray, heads: Int, dtype: DType) -> MLXArray {
        let (batch, length, width) = (x.dim(0), x.dim(1), x.dim(2))
        let pairs = x.asType(.float32).reshaped([batch, length, heads, width / heads / 2, 2])
        let even = pairs[.ellipsis, 0]
        let odd = pairs[.ellipsis, 1]
        let rotated = stacked([even * cos - odd * sin, even * sin + odd * cos], axis: -1)
        return rotated.reshaped([batch, length, width]).asType(dtype)
    }
}

/// `WanAttention` (self or cross): biased projections, q and k RMS-normalized over the whole width, the rotary
/// phases on the self-attention only, attention unmasked (the text is padded with zeros, which the official code
/// attends to as well).
final class WanAttention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: [Linear]
    @ModuleInfo(key: "norm_q") var normQ: WanRMSNorm
    @ModuleInfo(key: "norm_k") var normK: WanRMSNorm

    let heads: Int

    init(dim: Int, heads: Int, eps: Float) {
        self.heads = heads
        _toQ.wrappedValue = Linear(dim, dim)
        _toK.wrappedValue = Linear(dim, dim)
        _toV.wrappedValue = Linear(dim, dim)
        _toOut.wrappedValue = [Linear(dim, dim)]
        _normQ.wrappedValue = WanRMSNorm(dim, eps: eps)
        _normK.wrappedValue = WanRMSNorm(dim, eps: eps)
        super.init()
    }

    private func split(_ t: MLXArray) -> MLXArray {
        t.reshaped([t.dim(0), t.dim(1), heads, t.dim(2) / heads]).transposed(0, 2, 1, 3)
    }

    /// The keys and values of a context [B, S, dim] (in the weights' dtype), heads split: [B, heads, S, D] each. The
    /// text's are the same at every step, so the cross-attention's are worked out once per prompt.
    func keysValues(_ context: MLXArray) -> (MLXArray, MLXArray) {
        (split(normK(toK(context))), split(toV(context)))
    }

    /// Self-attention of `x` [B, L, dim] (in `dtype`) with `rotary`.
    func callAsFunction(_ x: MLXArray, rotary: WanRotary, dtype: DType) -> MLXArray {
        let queries = rotary.apply(normQ(toQ(x)), heads: heads, dtype: dtype)
        let keys = rotary.apply(normK(toK(x)), heads: heads, dtype: dtype)
        let values = toV(x).asType(dtype)
        return attend(split(queries), split(keys), split(values), length: x.dim(1), dtype: dtype)
    }

    /// Cross-attention of `x` [B, L, dim] (in `dtype`) to cached keys and values.
    func callAsFunction(_ x: MLXArray, keysValues: (MLXArray, MLXArray), dtype: DType) -> MLXArray {
        let queries = split(normQ(toQ(x)).asType(dtype))
        return attend(queries, keysValues.0.asType(dtype), keysValues.1.asType(dtype), length: x.dim(1), dtype: dtype)
    }

    private func attend(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray, length: Int, dtype: DType) -> MLXArray {
        let headDim = q.dim(3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: .none)
        return toOut[0](attended.transposed(0, 2, 1, 3).reshaped([q.dim(0), length, heads * headDim]))
    }
}

/// `FeedForward(activation_fn="gelu-approximate")`: fc2(gelu_tanh(fc1(x))) (`ffn.net.0.proj`, `ffn.net.2`).
final class WanFeedForward: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(dim: Int, ffnDim: Int) {
        _fc1.wrappedValue = Linear(dim, ffnDim)
        _fc2.wrappedValue = Linear(ffnDim, dim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        fc2(geluApproximate(fc1(x)))
    }
}

/// `WanTransformerBlock`: modulated self-attention, plain cross-attention on the affine norm, modulated feed-forward.
final class WanBlock: Module {
    @ModuleInfo(key: "attn1") var attn1: WanAttention
    @ModuleInfo(key: "attn2") var attn2: WanAttention
    @ModuleInfo(key: "norm2") var norm2: WanAffineLayerNorm
    @ModuleInfo(key: "ffn") var ffn: WanFeedForward
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray

    let eps: Float

    init(config: WanConfig) {
        eps = config.eps
        _attn1.wrappedValue = WanAttention(dim: config.dim, heads: config.heads, eps: config.eps)
        _attn2.wrappedValue = WanAttention(dim: config.dim, heads: config.heads, eps: config.eps)
        _norm2.wrappedValue = WanAffineLayerNorm(config.dim, eps: config.eps)
        _ffn.wrappedValue = WanFeedForward(dim: config.dim, ffnDim: config.ffnDim)
        _scaleShiftTable.wrappedValue = MLXArray.zeros([1, 6, config.dim])
        super.init()
    }

    /// `x` [B, L, dim] float32; `modulation` [B, 6, dim] float32 (the timestep's projection); the text's cached keys
    /// and values for the cross-attention.
    func callAsFunction(
        _ x: MLXArray, modulation: MLXArray, text: (MLXArray, MLXArray), rotary: WanRotary, dtype: DType
    ) -> MLXArray {
        let table = scaleShiftTable.asType(.float32) + modulation
        func part(_ index: Int) -> MLXArray { table[0..., index ..< index + 1] }
        let attended = attn1((wanLayerNorm(x, eps: eps) * (1 + part(1)) + part(0)).asType(dtype), rotary: rotary, dtype: dtype)
        var h = x + attended.asType(.float32) * part(2)
        h = h + attn2(norm2(h).asType(dtype), keysValues: text, dtype: dtype).asType(.float32)
        let y = (wanLayerNorm(h, eps: eps) * (1 + part(4)) + part(3)).asType(dtype)
        return h + ffn(y).asType(.float32) * part(5)
    }
}

public final class WanTransformer: Module {
    /// The 1 × 2 × 2 patch embedding (a Conv3d in the checkpoint) as the linear map of a flattened patch.
    @ModuleInfo(key: "patch_embedding") var patchEmbedding: Linear
    @ModuleInfo(key: "text_in") var textIn: Linear
    @ModuleInfo(key: "text_out") var textOut: Linear
    @ModuleInfo(key: "time_in") var timeIn: Linear
    @ModuleInfo(key: "time_out") var timeOut: Linear
    @ModuleInfo(key: "time_proj") var timeProj: Linear
    @ModuleInfo(key: "blocks") var blocks: [WanBlock]
    @ModuleInfo(key: "proj_out") var projOut: Linear
    @ParameterInfo(key: "scale_shift_table") var scaleShiftTable: MLXArray

    public let config: WanConfig

    public init(config: WanConfig) {
        self.config = config
        let patchSize = config.patch.t * config.patch.h * config.patch.w
        _patchEmbedding.wrappedValue = Linear(config.inChannels * patchSize, config.dim)
        _textIn.wrappedValue = Linear(config.textDim, config.dim)
        _textOut.wrappedValue = Linear(config.dim, config.dim)
        _timeIn.wrappedValue = Linear(config.freqDim, config.dim)
        _timeOut.wrappedValue = Linear(config.dim, config.dim)
        _timeProj.wrappedValue = Linear(config.dim, 6 * config.dim)
        _blocks.wrappedValue = (0 ..< config.layers).map { _ in WanBlock(config: config) }
        _projOut.wrappedValue = Linear(config.dim, config.outChannels * patchSize)
        _scaleShiftTable.wrappedValue = MLXArray.zeros([1, 2, config.dim])
        super.init()
    }

    /// A checkpoint's keys in this tree, from either naming: diffusers' (`condition_embedder.*` flattened to
    /// `text_in`, …, `ffn.net.0.proj` / `ffn.net.2` as `ffn.fc1` / `ffn.fc2`) or the official `WanModel`'s, which
    /// Comfy-Org's repack keeps (`self_attn` / `cross_attn` with `q k v o` as `attn1` / `attn2` with `to_*`, `norm3` as
    /// `norm2`, `modulation` as `scale_shift_table`, `ffn.0` / `ffn.2`, `head.head` as `proj_out`, the embeddings'
    /// `Sequential` indices). The patch embedding's [dim, C, 1, 2, 2] weight becomes a linear's [dim, C·1·2·2]
    /// (channels slowest, as the convolution reads a patch). Floating-point tensors are cast to `dtype` (bf16, the
    /// official code's compute type: an fp16 or float32 checkpoint is read as bf16).
    public static func keys(_ tensors: [String: MLXArray], dtype: DType = .bfloat16) -> [String: MLXArray] {
        let prefixes = [
            "condition_embedder.text_embedder.linear_1.": "text_in.",
            "condition_embedder.text_embedder.linear_2.": "text_out.",
            "condition_embedder.time_embedder.linear_1.": "time_in.",
            "condition_embedder.time_embedder.linear_2.": "time_out.",
            "condition_embedder.time_proj.": "time_proj.",
            "text_embedding.0.": "text_in.",
            "text_embedding.2.": "text_out.",
            "time_embedding.0.": "time_in.",
            "time_embedding.2.": "time_out.",
            "time_projection.1.": "time_proj.",
            "head.head.": "proj_out.",
            "head.modulation": "scale_shift_table",
        ]
        let parts = [
            ".ffn.net.0.proj.": ".ffn.fc1.", ".ffn.net.2.": ".ffn.fc2.", ".ffn.0.": ".ffn.fc1.", ".ffn.2.": ".ffn.fc2.",
            ".self_attn.": ".attn1.", ".cross_attn.": ".attn2.", ".norm3.": ".norm2.",
            ".attn1.q.": ".attn1.to_q.", ".attn1.k.": ".attn1.to_k.", ".attn1.v.": ".attn1.to_v.", ".attn1.o.": ".attn1.to_out.0.",
            ".attn2.q.": ".attn2.to_q.", ".attn2.k.": ".attn2.to_k.", ".attn2.v.": ".attn2.to_v.", ".attn2.o.": ".attn2.to_out.0.",
        ]
        // The official renames apply in this order (the attention modules first, then their projections).
        let order = [".ffn.net.0.proj.", ".ffn.net.2.", ".ffn.0.", ".ffn.2.", ".self_attn.", ".cross_attn.", ".norm3.",
                     ".attn1.q.", ".attn1.k.", ".attn1.v.", ".attn1.o.", ".attn2.q.", ".attn2.k.", ".attn2.v.", ".attn2.o."]
        var renamed: [String: MLXArray] = [:]
        for (key, value) in tensors {
            var name = key
            for (old, new) in prefixes where name.hasPrefix(old) { name = new + name.dropFirst(old.count) }
            for old in order { name = name.replacingOccurrences(of: old, with: parts[old]!) }
            if name.hasPrefix("blocks."), name.hasSuffix(".modulation") {
                name = String(name.dropLast("modulation".count)) + "scale_shift_table"
            }
            var tensor = value
            if name == "patch_embedding.weight", tensor.ndim == 5 { tensor = tensor.reshaped([tensor.dim(0), -1]) }
            if tensor.dtype.isFloatingPoint, tensor.dtype != dtype { tensor = tensor.asType(dtype) }
            renamed[name] = tensor
        }
        return renamed
    }

    /// Every linear of the blocks quantized (groups of 64); the embeddings, the time path and the head stay as they
    /// are, small and in float32's path.
    public func quantizeBlocks(bits: Int) {
        for block in blocks {
            MLXNN.quantize(model: block, groupSize: 64, bits: bits) { _, layer in layer is Linear }
        }
    }

    /// The dtype the projections run in: the checkpoint's floating-point dtype as `keys` cast it (bf16), read off the
    /// output modulation, which neither quantization nor a LoRA ever replaces (a LoRA-wrapped quantized layer's
    /// `weight` is its packed uint32).
    public var computeType: DType {
        scaleShiftTable.dtype.isFloatingPoint ? scaleShiftTable.dtype : .bfloat16
    }

    /// `text_embedder` on the umT5 states [B, 512, 4096] (zeros past the prompt): [B, 512, dim] in the weights' dtype.
    public func embedText(_ states: MLXArray) -> MLXArray {
        textOut(geluApproximate(textIn(states.asType(computeType)))).asType(computeType)
    }

    /// The text's keys and values for every block's cross-attention, from `embedText`'s output.
    public func crossAttentionCache(_ text: MLXArray) -> [(MLXArray, MLXArray)] {
        blocks.map { $0.attn2.keysValues(text) }
    }

    /// The timestep's embedding [1, dim] and its projection [1, 6, dim], in float32 (the official code's autocast):
    /// `[cos, sin]` of t · 10000^(−i/128), the time MLP, then SiLU and the projection.
    public func timeEmbedding(_ timestep: Double) -> (MLXArray, MLXArray) {
        let half = config.freqDim / 2
        let angles = (0 ..< half).map { i -> Float in
            Float(timestep * Foundation.exp(-Foundation.log(10_000.0) * Double(i) / Double(half)))
        }
        let a = MLXArray(angles, [1, half])
        let sinusoid = concatenated([MLX.cos(a), MLX.sin(a)], axis: -1)
        let embedding = timeOut(silu(timeIn(sinusoid))).asType(.float32)
        let projection = timeProj(silu(embedding)).asType(.float32).reshaped([1, 6, config.dim])
        return (embedding, projection)
    }

    /// Channels-last latents [F, H, W, C] (C = 36: the noisy 16, the mask's 4, the first frame's 16) → tokens
    /// [1, F·H/2·W/2, C·4], each patch flattened channels first as the convolution's weight reads it.
    func patchify(_ x: MLXArray) -> MLXArray {
        let (frames, height, width, channels) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let (ph, pw) = (config.patch.h, config.patch.w)
        return x.reshaped([frames, height / ph, ph, width / pw, pw, channels])
            .transposed(0, 1, 3, 5, 2, 4)
            .reshaped([1, frames * (height / ph) * (width / pw), channels * ph * pw])
    }

    /// Tokens [1, L, 16·4] → latents [F, H, W, 16]: each token's outputs are (row in the patch, column, channel).
    func unpatchify(_ x: MLXArray, frames: Int, rows: Int, columns: Int) -> MLXArray {
        let (ph, pw, c) = (config.patch.h, config.patch.w, config.outChannels)
        return x.reshaped([frames, rows, columns, ph, pw, c])
            .transposed(0, 1, 3, 2, 4, 5)
            .reshaped([frames, rows * ph, columns * pw, c])
    }

    /// The velocity [F, H, W, 16] in float32 for latents [F, H, W, 36] at a timestep (`timeEmbedding`'s output), with
    /// the text's cross-attention cache and the grid's rotary phases.
    public func callAsFunction(
        _ latents: MLXArray, time: (MLXArray, MLXArray), text: [(MLXArray, MLXArray)], rotary: WanRotary
    ) -> MLXArray {
        let dtype = computeType
        let (frames, rows, columns) = (latents.dim(0), latents.dim(1) / config.patch.h, latents.dim(2) / config.patch.w)
        var h = patchEmbedding(patchify(latents).asType(dtype)).asType(.float32)
        for (block, cache) in zip(blocks, text) {
            h = block(h, modulation: time.1, text: cache, rotary: rotary, dtype: dtype)
        }
        // The head: modulated by the time embedding itself (not its projection), in float32.
        let table = scaleShiftTable.asType(.float32) + time.0.expandedDimensions(axis: 1)
        let shift = table[0..., 0 ..< 1], scale = table[0..., 1 ..< 2]
        let out = projOut(wanLayerNorm(h, eps: config.eps) * (1 + scale) + shift).asType(.float32)
        return unpatchify(out, frames: frames, rows: rows, columns: columns)
    }
}
