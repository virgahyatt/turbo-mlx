import Foundation
import MLX
import MLXNN

// CLIP's text transformer, after transformers' `CLIPTextModel` / `CLIPTextModelWithProjection`:
// token and position embeddings, pre-norm layers under a causal mask, the final norm, and the
// pooled state at the first end-of-text token (projected for the second SDXL encoder). Run in
// float32: the weights are cast on loading.

public struct CLIPTextConfig: Equatable, Sendable {
    public var hiddenSize: Int
    public var intermediateSize: Int
    public var layers: Int
    public var heads: Int
    public var quickGELU: Bool
    public var projectionDim: Int?

    /// Read from a transformers `config.json`.
    public static func read(_ url: URL, projected: Bool) throws -> CLIPTextConfig {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CocoaError(.fileReadCorruptFile, userInfo: [NSFilePathErrorKey: url.path])
        }
        func int(_ key: String) -> Int? { (json[key] as? NSNumber)?.intValue }
        return CLIPTextConfig(
            hiddenSize: int("hidden_size") ?? 768,
            intermediateSize: int("intermediate_size") ?? 3072,
            layers: int("num_hidden_layers") ?? 12,
            heads: int("num_attention_heads") ?? 12,
            quickGELU: (json["hidden_act"] as? String ?? "quick_gelu") == "quick_gelu",
            projectionDim: projected ? int("projection_dim") ?? int("hidden_size") : nil
        )
    }
}

final class CLIPAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear
    let heads: Int

    init(dim: Int, heads: Int) {
        self.heads = heads
        _qProj.wrappedValue = Linear(dim, dim)
        _kProj.wrappedValue = Linear(dim, dim)
        _vProj.wrappedValue = Linear(dim, dim)
        _outProj.wrappedValue = Linear(dim, dim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let (batch, length, dim) = (x.shape[0], x.shape[1], x.shape[2])
        let headDim = dim / heads
        func split(_ t: MLXArray) -> MLXArray { t.reshaped([batch, length, heads, headDim]).transposed(0, 2, 1, 3) }
        let attended = MLXFast.scaledDotProductAttention(
            queries: split(qProj(x)), keys: split(kProj(x)), values: split(vProj(x)),
            scale: 1 / Float(headDim).squareRoot(), mask: mask
        )
        return outProj(attended.transposed(0, 2, 1, 3).reshaped([batch, length, dim]))
    }
}

final class CLIPMLP: Module {
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear
    let quickGELU: Bool

    init(dim: Int, hidden: Int, quickGELU: Bool) {
        self.quickGELU = quickGELU
        _fc1.wrappedValue = Linear(dim, hidden)
        _fc2.wrappedValue = Linear(hidden, dim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = fc1(x)
        return fc2(quickGELU ? h * sigmoid(1.702 * h) : gelu(h))
    }
}

final class CLIPEncoderLayer: Module {
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: CLIPAttention
    @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
    @ModuleInfo(key: "mlp") var mlp: CLIPMLP

    init(config: CLIPTextConfig) {
        _layerNorm1.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: 1e-5)
        _selfAttn.wrappedValue = CLIPAttention(dim: config.hiddenSize, heads: config.heads)
        _layerNorm2.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: 1e-5)
        _mlp.wrappedValue = CLIPMLP(dim: config.hiddenSize, hidden: config.intermediateSize, quickGELU: config.quickGELU)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let h = x + selfAttn(layerNorm1(x), mask: mask)
        return h + mlp(layerNorm2(h))
    }
}

final class CLIPEmbeddings: Module {
    @ModuleInfo(key: "token_embedding") var tokenEmbedding: Embedding
    @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

    init(dim: Int, vocabSize: Int = 49408, positions: Int = 77) {
        _tokenEmbedding.wrappedValue = Embedding(embeddingCount: vocabSize, dimensions: dim)
        _positionEmbedding.wrappedValue = Embedding(embeddingCount: positions, dimensions: dim)
        super.init()
    }
}

final class CLIPEncoder: Module {
    @ModuleInfo(key: "layers") var layers: [CLIPEncoderLayer]

    init(config: CLIPTextConfig) {
        _layers.wrappedValue = (0 ..< config.layers).map { _ in CLIPEncoderLayer(config: config) }
        super.init()
    }
}

final class CLIPTextTransformer: Module {
    @ModuleInfo(key: "embeddings") var embeddings: CLIPEmbeddings
    @ModuleInfo(key: "encoder") var encoder: CLIPEncoder
    @ModuleInfo(key: "final_layer_norm") var finalLayerNorm: LayerNorm

    init(config: CLIPTextConfig) {
        _embeddings.wrappedValue = CLIPEmbeddings(dim: config.hiddenSize)
        _encoder.wrappedValue = CLIPEncoder(config: config)
        _finalLayerNorm.wrappedValue = LayerNorm(dimensions: config.hiddenSize, eps: 1e-5)
        super.init()
    }
}

public final class CLIPTextEncoder: Module {
    public let config: CLIPTextConfig
    @ModuleInfo(key: "text_model") var textModel: CLIPTextTransformer
    @ModuleInfo(key: "text_projection") var textProjection: Linear?

    public init(config: CLIPTextConfig) {
        self.config = config
        _textModel.wrappedValue = CLIPTextTransformer(config: config)
        _textProjection.wrappedValue = config.projectionDim.map { Linear(config.hiddenSize, $0, bias: false) }
        super.init()
    }

    public struct Output {
        /// [B, 77, hidden]: the state SDXL reads, the output of the second-to-last layer
        /// (`hidden_states[-2]`), or of an earlier one with a deeper `skip`.
        public let hidden: MLXArray
        /// [B, projection] (the projected encoder) or [B, hidden]: the final norm's state at the
        /// first end-of-text token, projected when the encoder has a projection; nil unless asked.
        public let pooled: MLXArray?
    }

    /// `ids` [B, 77] int32. `skip` 1 reads `hidden_states[-2]` (SDXL's own), 2 `hidden_states[-3]`.
    /// `pooled` runs the remaining layers and the final norm for the pooled state.
    public func callAsFunction(_ ids: MLXArray, skip: Int = 1, pooled wantsPooled: Bool) -> Output {
        let length = ids.shape[1]
        var x = textModel.embeddings.tokenEmbedding(ids)
            + textModel.embeddings.positionEmbedding.weight[0 ..< length]
        let mask = MultiHeadAttention.createAdditiveCausalMask(length, dtype: x.dtype)
        let layers = textModel.encoder.layers
        let readAt = layers.count - skip    // hidden_states[i] is the output of i layers
        var hidden: MLXArray?
        for (index, layer) in layers.enumerated() {
            if index == readAt { hidden = x }
            if index >= readAt, !wantsPooled { break }
            x = layer(x, mask: mask)
        }
        if hidden == nil { hidden = x }
        guard wantsPooled else { return Output(hidden: hidden!, pooled: nil) }
        let final = textModel.finalLayerNorm(x)
        // transformers (eos_token_id 2, the legacy configs): the position of the largest id,
        // the first end-of-text token.
        let positions = argMax(ids, axis: -1)
        let rows = (0 ..< ids.shape[0]).map { b in final[b, positions[b].item(Int.self)] }
        var pooled = stacked(rows, axis: 0)
        if let textProjection { pooled = textProjection(pooled) }
        return Output(hidden: hidden!, pooled: pooled)
    }

    /// The checkpoint's tensors in float32; `position_ids` is a buffer transformers may store.
    public static func prepared(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var out: [String: MLXArray] = [:]
        for (key, value) in weights where !key.hasSuffix("position_ids") {
            out[key] = value.dtype.isFloatingPoint ? value.asType(.float32) : value
        }
        return out
    }
}
