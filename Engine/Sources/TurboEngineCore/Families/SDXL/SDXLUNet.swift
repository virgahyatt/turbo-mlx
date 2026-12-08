import Foundation
import MLX
import MLXNN

// SDXL's UNet, after diffusers' `UNet2DConditionModel` with the configuration SDXL checkpoints
// ship (`addition_embed_type: text_time`, linear projections in the transformers): channels-last
// activations and weights in float16 (diffusers' own precision for SDXL) or float32; group and
// layer norms in float32. Modules are
// named as diffusers names them, except `to_out.0` → `to_out` and the feed-forward's
// `net.0.proj` / `net.2` → `proj_in` / `proj_out` (`SDXLUNet.keys`).

public struct SDXLUNetConfig: Equatable, Sendable {
    public var inChannels = 4
    public var outChannels = 4
    public var blockOutChannels = [320, 640, 1280]
    public var layersPerBlock = 2
    /// Transformer depth per block (down side; the mid block uses the last).
    public var transformerLayers = [0, 2, 10]
    /// Heads per block (`attention_head_dim` in SDXL's config means the head count).
    public var heads = [5, 10, 20]
    public var crossAttentionDim = 2048
    public var additionTimeEmbedDim = 256
    public var projectionClassEmbeddingsInputDim = 2816
    public var crossAttentionBlocks = [false, true, true]
    public var normGroups = 32

    public init() {}

    /// Read from diffusers' `unet/config.json`.
    public static func read(_ url: URL) throws -> SDXLUNetConfig {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw CocoaError(.fileReadCorruptFile, userInfo: [NSFilePathErrorKey: url.path])
        }
        func ints(_ key: String) -> [Int]? { (json[key] as? [NSNumber])?.map(\.intValue) }
        func int(_ key: String) -> Int? { (json[key] as? NSNumber)?.intValue }
        var config = SDXLUNetConfig()
        config.inChannels = int("in_channels") ?? 4
        config.outChannels = int("out_channels") ?? 4
        config.blockOutChannels = ints("block_out_channels") ?? config.blockOutChannels
        config.layersPerBlock = int("layers_per_block") ?? 2
        let blocks = config.blockOutChannels.count
        let types = (json["down_block_types"] as? [String]) ?? []
        config.crossAttentionBlocks = types.isEmpty ? config.crossAttentionBlocks : types.map { $0.hasPrefix("CrossAttn") }
        let depth = ints("transformer_layers_per_block") ?? int("transformer_layers_per_block").map { Array(repeating: $0, count: blocks) }
            ?? [1, 2, 10]
        config.transformerLayers = zip(depth, config.crossAttentionBlocks).map { $1 ? $0 : 0 }
        config.heads = ints("attention_head_dim") ?? int("attention_head_dim").map { Array(repeating: $0, count: blocks) } ?? [5, 10, 20]
        config.crossAttentionDim = int("cross_attention_dim") ?? 2048
        config.additionTimeEmbedDim = int("addition_time_embed_dim") ?? 256
        config.projectionClassEmbeddingsInputDim = int("projection_class_embeddings_input_dim") ?? 2816
        config.normGroups = int("norm_num_groups") ?? 32
        return config
    }
}

/// A group norm computed in float32, the result back in the activations' dtype.
final class SDXLGroupNorm: Module, UnaryLayer {
    @ModuleInfo(key: "weight") var weight: MLXArray
    @ModuleInfo(key: "bias") var bias: MLXArray
    let groups: Int
    let eps: Float

    init(groups: Int, channels: Int, eps: Float) {
        self.groups = groups
        self.eps = eps
        _weight.wrappedValue = MLXArray.ones([channels])
        _bias.wrappedValue = MLXArray.zeros([channels])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let shape = x.shape
        let channels = shape[shape.count - 1]
        let batch = shape[0]
        let grouped = x.asType(.float32).reshaped([batch, -1, groups, channels / groups])
        let mean = grouped.mean(axes: [1, 3], keepDims: true)
        let variance = grouped.variance(axes: [1, 3], keepDims: true)
        let normed = ((grouped - mean) * rsqrt(variance + eps)).reshaped(shape)
        return (normed * weight.asType(.float32) + bias.asType(.float32)).asType(x.dtype)
    }
}

/// A layer norm computed in float32.
final class SDXLLayerNorm: Module, UnaryLayer {
    @ModuleInfo(key: "weight") var weight: MLXArray
    @ModuleInfo(key: "bias") var bias: MLXArray
    let eps: Float

    init(dimensions: Int, eps: Float = 1e-5) {
        self.eps = eps
        _weight.wrappedValue = MLXArray.ones([dimensions])
        _bias.wrappedValue = MLXArray.zeros([dimensions])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.layerNorm(x.asType(.float32), weight: weight.asType(.float32), bias: bias.asType(.float32), eps: eps)
            .asType(x.dtype)
    }
}

final class SDXLTimestepEmbedding: Module {
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear

    init(inChannels: Int, dim: Int) {
        _linear1.wrappedValue = Linear(inChannels, dim)
        _linear2.wrappedValue = Linear(dim, dim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { linear2(silu(linear1(x))) }
}

/// diffusers' `get_timestep_embedding` with `flip_sin_to_cos` and no shift: [N] → [N, dim] float32.
func sinusoidalEmbedding(_ values: MLXArray, dim: Int) -> MLXArray {
    let half = dim / 2
    let exponent = MLXArray(0 ..< half).asType(.float32) * Float(-log(10000.0)) / Float(half)
    let arguments = values.asType(.float32).expandedDimensions(axis: -1) * exp(exponent)
    return concatenated([cos(arguments), sin(arguments)], axis: -1)
}

final class SDXLResnetBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: SDXLGroupNorm
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "time_emb_proj") var timeEmbProj: Linear
    @ModuleInfo(key: "norm2") var norm2: SDXLGroupNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "conv_shortcut") var convShortcut: Conv2d?

    init(inChannels: Int, outChannels: Int, temb: Int = 1280, groups: Int = 32) {
        _norm1.wrappedValue = SDXLGroupNorm(groups: groups, channels: inChannels, eps: 1e-5)
        _conv1.wrappedValue = Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 3, padding: 1)
        _timeEmbProj.wrappedValue = Linear(temb, outChannels)
        _norm2.wrappedValue = SDXLGroupNorm(groups: groups, channels: outChannels, eps: 1e-5)
        _conv2.wrappedValue = Conv2d(inputChannels: outChannels, outputChannels: outChannels, kernelSize: 3, padding: 1)
        _convShortcut.wrappedValue = inChannels != outChannels
            ? Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 1) : nil
        super.init()
    }

    /// `temb` [B, 1280], already through SiLU.
    func callAsFunction(_ x: MLXArray, temb: MLXArray) -> MLXArray {
        var h = conv1(silu(norm1(x)))
        h = h + timeEmbProj(temb).expandedDimensions(axes: [1, 2])
        h = conv2(silu(norm2(h)))
        return (convShortcut.map { $0(x) } ?? x) + h
    }
}

final class SDXLAttention: Module {
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear
    let heads: Int

    init(dim: Int, contextDim: Int, heads: Int) {
        self.heads = heads
        _toQ.wrappedValue = Linear(dim, dim, bias: false)
        _toK.wrappedValue = Linear(contextDim, dim, bias: false)
        _toV.wrappedValue = Linear(contextDim, dim, bias: false)
        _toOut.wrappedValue = Linear(dim, dim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray? = nil) -> MLXArray {
        let source = context ?? x
        let (batch, length, dim) = (x.shape[0], x.shape[1], x.shape[2])
        let headDim = dim / heads
        func split(_ t: MLXArray) -> MLXArray { t.reshaped([batch, t.shape[1], heads, headDim]).transposed(0, 2, 1, 3) }
        let attended = MLXFast.scaledDotProductAttention(
            queries: split(toQ(x)), keys: split(toK(source)), values: split(toV(source)),
            scale: 1 / Float(headDim).squareRoot(), mask: nil
        )
        return toOut(attended.transposed(0, 2, 1, 3).reshaped([batch, length, dim]))
    }
}

final class SDXLFeedForward: Module {
    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "proj_out") var projOut: Linear

    init(dim: Int) {
        _projIn.wrappedValue = Linear(dim, dim * 8)
        _projOut.wrappedValue = Linear(dim * 4, dim)
        super.init()
    }

    /// GEGLU: the projection's first half times the exact GELU of its second.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let parts = split(projIn(x), parts: 2, axis: -1)
        return projOut(parts[0] * gelu(parts[1]))
    }
}

final class SDXLTransformerBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: SDXLLayerNorm
    @ModuleInfo(key: "attn1") var attn1: SDXLAttention
    @ModuleInfo(key: "norm2") var norm2: SDXLLayerNorm
    @ModuleInfo(key: "attn2") var attn2: SDXLAttention
    @ModuleInfo(key: "norm3") var norm3: SDXLLayerNorm
    @ModuleInfo(key: "ff") var ff: SDXLFeedForward

    init(dim: Int, contextDim: Int, heads: Int) {
        _norm1.wrappedValue = SDXLLayerNorm(dimensions: dim)
        _attn1.wrappedValue = SDXLAttention(dim: dim, contextDim: dim, heads: heads)
        _norm2.wrappedValue = SDXLLayerNorm(dimensions: dim)
        _attn2.wrappedValue = SDXLAttention(dim: dim, contextDim: contextDim, heads: heads)
        _norm3.wrappedValue = SDXLLayerNorm(dimensions: dim)
        _ff.wrappedValue = SDXLFeedForward(dim: dim)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray) -> MLXArray {
        var h = x + attn1(norm1(x))
        h = h + attn2(norm2(h), context: context)
        return h + ff(norm3(h))
    }
}

final class SDXLTransformer2D: Module {
    @ModuleInfo(key: "norm") var norm: SDXLGroupNorm
    @ModuleInfo(key: "proj_in") var projIn: Linear
    @ModuleInfo(key: "transformer_blocks") var blocks: [SDXLTransformerBlock]
    @ModuleInfo(key: "proj_out") var projOut: Linear

    init(channels: Int, depth: Int, contextDim: Int, heads: Int, groups: Int) {
        _norm.wrappedValue = SDXLGroupNorm(groups: groups, channels: channels, eps: 1e-6)
        _projIn.wrappedValue = Linear(channels, channels)
        _blocks.wrappedValue = (0 ..< depth).map { _ in SDXLTransformerBlock(dim: channels, contextDim: contextDim, heads: heads) }
        _projOut.wrappedValue = Linear(channels, channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, context: MLXArray) -> MLXArray {
        let (batch, height, width, channels) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        var h = projIn(norm(x).reshaped([batch, height * width, channels]))
        for block in blocks { h = block(h, context: context) }
        return projOut(h).reshaped([batch, height, width, channels]) + x
    }
}

final class SDXLDownsample: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d
    init(channels: Int) {
        _conv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, stride: 2, padding: 1)
        super.init()
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { conv(x) }
}

final class SDXLUpsample: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d
    init(channels: Int) {
        _conv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1)
        super.init()
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv(repeated(repeated(x, count: 2, axis: 1), count: 2, axis: 2))
    }
}

/// A down or up block: resnets, each followed by a transformer when the block attends, then the
/// resampler.
final class SDXLBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [SDXLResnetBlock]
    @ModuleInfo(key: "attentions") var attentions: [SDXLTransformer2D]
    @ModuleInfo(key: "downsamplers") var downsamplers: [SDXLDownsample]
    @ModuleInfo(key: "upsamplers") var upsamplers: [SDXLUpsample]

    init(resnets: [SDXLResnetBlock], attentions: [SDXLTransformer2D], down: SDXLDownsample?, up: SDXLUpsample?) {
        _resnets.wrappedValue = resnets
        _attentions.wrappedValue = attentions
        _downsamplers.wrappedValue = down.map { [$0] } ?? []
        _upsamplers.wrappedValue = up.map { [$0] } ?? []
        super.init()
    }
}

final class SDXLMidBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [SDXLResnetBlock]
    @ModuleInfo(key: "attentions") var attentions: [SDXLTransformer2D]

    init(resnets: [SDXLResnetBlock], attention: SDXLTransformer2D) {
        _resnets.wrappedValue = resnets
        _attentions.wrappedValue = [attention]
        super.init()
    }
}

public final class SDXLUNet: Module {
    public let config: SDXLUNetConfig
    /// The weights' and activations' precision.
    public let dtype: DType
    @ModuleInfo(key: "time_embedding") var timeEmbedding: SDXLTimestepEmbedding
    @ModuleInfo(key: "add_embedding") var addEmbedding: SDXLTimestepEmbedding
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "down_blocks") var downBlocks: [SDXLBlock]
    @ModuleInfo(key: "mid_block") var midBlock: SDXLMidBlock
    @ModuleInfo(key: "up_blocks") var upBlocks: [SDXLBlock]
    @ModuleInfo(key: "conv_norm_out") var convNormOut: SDXLGroupNorm
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    public init(config: SDXLUNetConfig, dtype: DType = .float16) {
        self.config = config
        self.dtype = dtype
        let channels = config.blockOutChannels
        let groups = config.normGroups
        let temb = channels[0] * 4
        let context = config.crossAttentionDim
        _timeEmbedding.wrappedValue = SDXLTimestepEmbedding(inChannels: channels[0], dim: temb)
        _addEmbedding.wrappedValue = SDXLTimestepEmbedding(inChannels: config.projectionClassEmbeddingsInputDim, dim: temb)
        _convIn.wrappedValue = Conv2d(inputChannels: config.inChannels, outputChannels: channels[0], kernelSize: 3, padding: 1)

        var down: [SDXLBlock] = []
        var output = channels[0]
        for (i, out) in channels.enumerated() {
            let input = output
            output = out
            let last = i == channels.count - 1
            let attends = config.crossAttentionBlocks[i]
            down.append(SDXLBlock(
                resnets: (0 ..< config.layersPerBlock).map { j in
                    SDXLResnetBlock(inChannels: j == 0 ? input : out, outChannels: out, temb: temb, groups: groups)
                },
                attentions: attends ? (0 ..< config.layersPerBlock).map { _ in
                    SDXLTransformer2D(channels: out, depth: config.transformerLayers[i], contextDim: context, heads: config.heads[i], groups: groups)
                } : [],
                down: last ? nil : SDXLDownsample(channels: out), up: nil
            ))
        }
        _downBlocks.wrappedValue = down

        let top = channels[channels.count - 1]
        _midBlock.wrappedValue = SDXLMidBlock(
            resnets: [SDXLResnetBlock(inChannels: top, outChannels: top, temb: temb, groups: groups),
                      SDXLResnetBlock(inChannels: top, outChannels: top, temb: temb, groups: groups)],
            attention: SDXLTransformer2D(channels: top, depth: config.transformerLayers.last ?? 1, contextDim: context,
                                         heads: config.heads.last ?? 20, groups: groups)
        )

        let reversed = Array(channels.reversed())
        let reversedDepth = Array(config.transformerLayers.reversed())
        let reversedHeads = Array(config.heads.reversed())
        let reversedAttends = Array(config.crossAttentionBlocks.reversed())
        var up: [SDXLBlock] = []
        output = reversed[0]
        for (i, out) in reversed.enumerated() {
            let previous = output
            output = out
            let input = reversed[min(i + 1, reversed.count - 1)]
            let layers = config.layersPerBlock + 1
            let last = i == reversed.count - 1
            up.append(SDXLBlock(
                resnets: (0 ..< layers).map { j in
                    let skip = j == layers - 1 ? input : out
                    return SDXLResnetBlock(inChannels: (j == 0 ? previous : out) + skip, outChannels: out, temb: temb, groups: groups)
                },
                attentions: reversedAttends[i] ? (0 ..< layers).map { _ in
                    SDXLTransformer2D(channels: out, depth: reversedDepth[i], contextDim: context, heads: reversedHeads[i], groups: groups)
                } : [],
                down: nil, up: last ? nil : SDXLUpsample(channels: out)
            ))
        }
        _upBlocks.wrappedValue = up
        _convNormOut.wrappedValue = SDXLGroupNorm(groups: groups, channels: channels[0], eps: 1e-5)
        _convOut.wrappedValue = Conv2d(inputChannels: channels[0], outputChannels: config.outChannels, kernelSize: 3, padding: 1)
        super.init()
    }

    /// One pass. `latents` [B, h, w, 4] channels-last (already scaled for the step), `timestep`
    /// [B], `context` [B, T, 2048], `textEmbeds` [B, 1280] (the second encoder's pooled state),
    /// `timeIds` [B, 6] (original size, crop corner, target size). Returns the predicted noise
    /// [B, h, w, 4] in float32.
    public func callAsFunction(_ latents: MLXArray, timestep: MLXArray, context: MLXArray, textEmbeds: MLXArray,
                               timeIds: MLXArray) -> MLXArray {
        let batch = latents.shape[0]
        let tEmb = timeEmbedding(sinusoidalEmbedding(timestep, dim: config.blockOutChannels[0]).asType(dtype))
        let timeEmbeds = sinusoidalEmbedding(timeIds.reshaped([-1]), dim: config.additionTimeEmbedDim).reshaped([batch, -1])
        let addEmbeds = concatenated([textEmbeds.asType(.float32), timeEmbeds], axis: -1).asType(dtype)
        let emb = silu(tEmb + addEmbedding(addEmbeds))
        let context = context.asType(dtype)

        var h = convIn(latents.asType(dtype))
        var skips = [h]
        for block in downBlocks {
            for (j, resnet) in block.resnets.enumerated() {
                h = resnet(h, temb: emb)
                if !block.attentions.isEmpty { h = block.attentions[j](h, context: context) }
                skips.append(h)
            }
            for downsampler in block.downsamplers {
                h = downsampler(h)
                skips.append(h)
            }
        }
        h = midBlock.resnets[0](h, temb: emb)
        h = midBlock.attentions[0](h, context: context)
        h = midBlock.resnets[1](h, temb: emb)
        for block in upBlocks {
            for (j, resnet) in block.resnets.enumerated() {
                h = resnet(concatenated([h, skips.removeLast()], axis: -1), temb: emb)
                if !block.attentions.isEmpty { h = block.attentions[j](h, context: context) }
            }
            for upsampler in block.upsamplers { h = upsampler(h) }
        }
        return convOut(silu(convNormOut(h))).asType(.float32)
    }

    /// diffusers' keys as this module tree names them: convolutions channels-last, `to_out.0` and
    /// the feed-forward's list flattened; tensors in `dtype`.
    public static func keys(_ weights: [String: MLXArray], dtype: DType) -> [String: MLXArray] {
        var mapped: [String: MLXArray] = [:]
        for (key, value) in weights {
            let name = key
                .replacingOccurrences(of: ".to_out.0.", with: ".to_out.")
                .replacingOccurrences(of: ".ff.net.0.proj.", with: ".ff.proj_in.")
                .replacingOccurrences(of: ".ff.net.2.", with: ".ff.proj_out.")
            var tensor = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            if tensor.dtype.isFloatingPoint { tensor = tensor.asType(dtype) }
            mapped[name] = tensor
        }
        return mapped
    }
}
