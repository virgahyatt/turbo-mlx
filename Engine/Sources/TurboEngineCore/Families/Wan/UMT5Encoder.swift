import Foundation
import MLX
import MLXNN

// umT5-XXL's encoder (`transformers`' `UMT5EncoderModel`, the `text_encoder` of the Wan 2.x diffusers releases): 24
// blocks of unscaled self-attention with a relative position bias of their own (umT5's difference from T5, which
// shares the first block's) and a gated-GELU feed-forward, T5's RMS norm (no mean, no bias) before each and at the
// end. The norm runs in float32 and returns to the weights' dtype, the scores and their softmax are in float32 (the
// logits are unscaled, so bf16 would cost them precision), the rest in the weights' dtype (bf16). Keys are renamed
// from `encoder.block.N.layer.*` to this module tree by `keys(_:)`.

/// `UMT5LayerNorm`: x · rsqrt(mean(x²) + eps) in float32, back in the weight's dtype, times the weight.
final class UMT5LayerNorm: Module {
    @ParameterInfo var weight: MLXArray
    let eps: Float

    init(_ dimensions: Int, eps: Float) {
        self.eps = eps
        _weight.wrappedValue = MLXArray.ones([dimensions])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let x32 = x.asType(.float32)
        let normed = x32 * rsqrt((x32 * x32).mean(axis: -1, keepDims: true) + eps)
        return weight * normed.asType(weight.dtype)
    }
}

final class UMT5Attention: Module {
    @ModuleInfo(key: "q") var q: Linear
    @ModuleInfo(key: "k") var k: Linear
    @ModuleInfo(key: "v") var v: Linear
    @ModuleInfo(key: "o") var o: Linear
    @ModuleInfo(key: "relative_attention_bias") var relativeAttentionBias: Embedding

    let heads: Int
    let headDim: Int

    init(config: UMT5Config) {
        heads = config.heads
        headDim = config.headDim
        let inner = config.heads * config.headDim
        _q.wrappedValue = Linear(config.dim, inner, bias: false)
        _k.wrappedValue = Linear(config.dim, inner, bias: false)
        _v.wrappedValue = Linear(config.dim, inner, bias: false)
        _o.wrappedValue = Linear(inner, config.dim, bias: false)
        _relativeAttentionBias.wrappedValue = Embedding(embeddingCount: config.buckets, dimensions: config.heads)
        super.init()
    }

    /// `x` [B, L, dim]; `buckets` [L, L] int32, the relative position bucket of each (query, key).
    func callAsFunction(_ x: MLXArray, buckets: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        func split(_ t: MLXArray) -> MLXArray { t.reshaped([batch, length, heads, headDim]).transposed(0, 2, 1, 3) }
        let queries = split(q(x)).asType(.float32)
        let keys = split(k(x)).asType(.float32)
        let values = split(v(x))
        // [L, L, heads] → [1, heads, L, L].
        let bias = relativeAttentionBias(buckets).transposed(2, 0, 1).expandedDimensions(axis: 0).asType(.float32)
        let scores = matmul(queries, keys.transposed(0, 1, 3, 2)) + bias
        let weights = softmax(scores, axis: -1).asType(values.dtype)
        let attended = matmul(weights, values).transposed(0, 2, 1, 3).reshaped([batch, length, heads * headDim])
        return o(attended)
    }
}

/// `UMT5DenseGatedActDense`: wo(gelu_tanh(wi_0(x)) · wi_1(x)).
final class UMT5FeedForward: Module {
    @ModuleInfo(key: "wi_0") var wi0: Linear
    @ModuleInfo(key: "wi_1") var wi1: Linear
    @ModuleInfo(key: "wo") var wo: Linear

    init(config: UMT5Config) {
        _wi0.wrappedValue = Linear(config.dim, config.ffnDim, bias: false)
        _wi1.wrappedValue = Linear(config.dim, config.ffnDim, bias: false)
        _wo.wrappedValue = Linear(config.ffnDim, config.dim, bias: false)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        wo(geluApproximate(wi0(x)) * wi1(x))
    }
}

final class UMT5Block: Module {
    @ModuleInfo(key: "attention_norm") var attentionNorm: UMT5LayerNorm
    @ModuleInfo(key: "attention") var attention: UMT5Attention
    @ModuleInfo(key: "ffn_norm") var ffnNorm: UMT5LayerNorm
    @ModuleInfo(key: "ffn") var ffn: UMT5FeedForward

    init(config: UMT5Config) {
        _attentionNorm.wrappedValue = UMT5LayerNorm(config.dim, eps: config.eps)
        _attention.wrappedValue = UMT5Attention(config: config)
        _ffnNorm.wrappedValue = UMT5LayerNorm(config.dim, eps: config.eps)
        _ffn.wrappedValue = UMT5FeedForward(config: config)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, buckets: MLXArray) -> MLXArray {
        let h = x + attention(attentionNorm(x), buckets: buckets)
        return h + ffn(ffnNorm(h))
    }
}

public struct UMT5Config: Sendable {
    public var vocabSize = 256_384
    public var dim = 4096
    public var heads = 64
    public var headDim = 64
    public var ffnDim = 10240
    public var layers = 24
    public var buckets = 32
    public var maxDistance = 128
    public var eps: Float = 1e-6

    public init() {}

    /// `text_encoder/config.json` (umT5-XXL's defaults where a field is missing).
    public static func read(_ url: URL) -> UMT5Config {
        var config = UMT5Config()
        guard let data = try? Data(contentsOf: url), let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return config }
        if let v = json["vocab_size"] as? Int { config.vocabSize = v }
        if let v = json["d_model"] as? Int { config.dim = v }
        if let v = json["num_heads"] as? Int { config.heads = v }
        if let v = json["d_kv"] as? Int { config.headDim = v }
        if let v = json["d_ff"] as? Int { config.ffnDim = v }
        if let v = json["num_layers"] as? Int { config.layers = v }
        if let v = json["relative_attention_num_buckets"] as? Int { config.buckets = v }
        if let v = json["relative_attention_max_distance"] as? Int { config.maxDistance = v }
        if let v = (json["layer_norm_epsilon"] as? NSNumber)?.floatValue { config.eps = v }
        return config
    }
}

public final class UMT5Encoder: Module {
    @ModuleInfo(key: "shared") var shared: Embedding
    @ModuleInfo(key: "blocks") var blocks: [UMT5Block]
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: UMT5LayerNorm

    public let config: UMT5Config

    public init(config: UMT5Config) {
        self.config = config
        _shared.wrappedValue = Embedding(embeddingCount: config.vocabSize, dimensions: config.dim)
        _blocks.wrappedValue = (0 ..< config.layers).map { _ in UMT5Block(config: config) }
        _finalLayerNorm.wrappedValue = UMT5LayerNorm(config.dim, eps: config.eps)
        super.init()
    }

    /// The checkpoint's keys in this module's tree: `encoder.block.N.layer.0.SelfAttention.q` → `blocks.N.attention.q`,
    /// `layer.0.layer_norm` → `attention_norm`, `layer.1.DenseReluDense.wi_0` → `ffn.wi_0`, `layer.1.layer_norm` →
    /// `ffn_norm`, `encoder.final_layer_norm` → `final_layer_norm`; `shared` stays (`encoder.embed_tokens`, the same
    /// tensor tied, is dropped).
    public static func keys(_ tensors: [String: MLXArray]) -> [String: MLXArray] {
        var renamed: [String: MLXArray] = [:]
        for (key, value) in tensors {
            var name = key
            if name.hasPrefix("encoder.embed_tokens.") { continue }
            if name.hasPrefix("encoder.") { name = String(name.dropFirst("encoder.".count)) }
            name = name.replacingOccurrences(of: "block.", with: "blocks.")
                .replacingOccurrences(of: ".layer.0.SelfAttention.", with: ".attention.")
                .replacingOccurrences(of: ".layer.0.layer_norm.", with: ".attention_norm.")
                .replacingOccurrences(of: ".layer.1.DenseReluDense.", with: ".ffn.")
                .replacingOccurrences(of: ".layer.1.layer_norm.", with: ".ffn_norm.")
            renamed[name] = value
        }
        return renamed
    }

    /// `_relative_position_bucket(key − query, bidirectional=True)` for every (query, key) of `length` tokens:
    /// [length, length] int32.
    static func buckets(length: Int, buckets: Int, maxDistance: Int) -> MLXArray {
        let half = buckets / 2
        let maxExact = half / 2
        // `math.log(max_distance / max_exact)`: a Python float, rounded to float32 when it meets the tensor.
        let span = Float(Foundation.log(Double(maxDistance) / Double(maxExact)))
        var table = [Int32](repeating: 0, count: length * length)
        for query in 0 ..< length {
            for key in 0 ..< length {
                let relative = key - query
                var bucket = relative > 0 ? half : 0
                let distance = abs(relative)
                if distance < maxExact {
                    bucket += distance
                } else {
                    // In float32 as torch computes it, truncated toward zero by `.long()`.
                    let scaled = Float(maxExact) + (Foundation.log(Float(distance) / Float(maxExact)) / span * Float(half - maxExact))
                    bucket += min(Int(scaled), half - 1)
                }
                table[query * length + key] = Int32(bucket)
            }
        }
        return MLXArray(table, [length, length])
    }

    /// The last hidden state after the final norm [1, L, dim] for token ids (no padding: a padded encoding masks the
    /// padding out, and the relative bias depends on distances only, so the real tokens' states are the same).
    public func callAsFunction(_ ids: [Int]) -> MLXArray {
        let input = MLXArray(ids.map { Int32($0) }, [1, ids.count])
        let buckets = Self.buckets(length: ids.count, buckets: config.buckets, maxDistance: config.maxDistance)
        var h = shared(input)
        for block in blocks { h = block(h, buckets: buckets) }
        return finalLayerNorm(h)
    }
}
