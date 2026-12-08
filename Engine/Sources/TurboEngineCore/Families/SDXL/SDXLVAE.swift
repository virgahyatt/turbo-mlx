import Foundation
import MLX
import MLXNN

// SDXL's autoencoder decoder (diffusers' `AutoencoderKL`, 4 latent channels), in float32: the
// stock SDXL VAE overflows in float16, so diffusers upcasts it (`force_upcast`) and so does this
// port. The encoder is not needed for text-to-image and its weights are skipped when loading.

final class SDXLVAEResnet: Module {
    @ModuleInfo(key: "norm1") var norm1: GroupNorm
    @ModuleInfo(key: "conv1") var conv1: Conv2d
    @ModuleInfo(key: "norm2") var norm2: GroupNorm
    @ModuleInfo(key: "conv2") var conv2: Conv2d
    @ModuleInfo(key: "conv_shortcut") var convShortcut: Conv2d?

    init(inChannels: Int, outChannels: Int) {
        _norm1.wrappedValue = GroupNorm(groupCount: 32, dimensions: inChannels, eps: 1e-6, pytorchCompatible: true)
        _conv1.wrappedValue = Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 3, padding: 1)
        _norm2.wrappedValue = GroupNorm(groupCount: 32, dimensions: outChannels, eps: 1e-6, pytorchCompatible: true)
        _conv2.wrappedValue = Conv2d(inputChannels: outChannels, outputChannels: outChannels, kernelSize: 3, padding: 1)
        _convShortcut.wrappedValue = inChannels != outChannels
            ? Conv2d(inputChannels: inChannels, outputChannels: outChannels, kernelSize: 1) : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = conv1(silu(norm1(x)))
        h = conv2(silu(norm2(h)))
        return (convShortcut.map { $0(x) } ?? x) + h
    }
}

final class SDXLVAEAttention: Module {
    @ModuleInfo(key: "group_norm") var groupNorm: GroupNorm
    @ModuleInfo(key: "to_q") var toQ: Linear
    @ModuleInfo(key: "to_k") var toK: Linear
    @ModuleInfo(key: "to_v") var toV: Linear
    @ModuleInfo(key: "to_out") var toOut: Linear

    init(channels: Int) {
        _groupNorm.wrappedValue = GroupNorm(groupCount: 32, dimensions: channels, eps: 1e-6, pytorchCompatible: true)
        _toQ.wrappedValue = Linear(channels, channels)
        _toK.wrappedValue = Linear(channels, channels)
        _toV.wrappedValue = Linear(channels, channels)
        _toOut.wrappedValue = Linear(channels, channels)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, height, width, channels) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3])
        let normed = groupNorm(x).reshaped([batch, height * width, channels])
        let attended = ChunkedAttention.attend(
            queries: toQ(normed), keys: toK(normed), values: toV(normed), scale: 1 / Float(channels).squareRoot()
        )
        return x + toOut(attended).reshaped([batch, height, width, channels])
    }
}

final class SDXLVAEMidBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [SDXLVAEResnet]
    @ModuleInfo(key: "attentions") var attentions: [SDXLVAEAttention]

    init(channels: Int) {
        _resnets.wrappedValue = [SDXLVAEResnet(inChannels: channels, outChannels: channels),
                                 SDXLVAEResnet(inChannels: channels, outChannels: channels)]
        _attentions.wrappedValue = [SDXLVAEAttention(channels: channels)]
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { resnets[1](attentions[0](resnets[0](x))) }
}

final class SDXLVAEUpBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [SDXLVAEResnet]
    @ModuleInfo(key: "upsamplers") var upsamplers: [SDXLUpsample]

    init(inChannels: Int, outChannels: Int, layers: Int, upsample: Bool) {
        _resnets.wrappedValue = (0 ..< layers).map { SDXLVAEResnet(inChannels: $0 == 0 ? inChannels : outChannels, outChannels: outChannels) }
        _upsamplers.wrappedValue = upsample ? [SDXLUpsample(channels: outChannels)] : []
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for resnet in resnets { h = resnet(h) }
        for upsampler in upsamplers { h = upsampler(h) }
        return h
    }
}

final class SDXLVAEDecoder: Module {
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "mid_block") var midBlock: SDXLVAEMidBlock
    @ModuleInfo(key: "up_blocks") var upBlocks: [SDXLVAEUpBlock]
    @ModuleInfo(key: "conv_norm_out") var convNormOut: GroupNorm
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    init(latentChannels: Int, blockOutChannels: [Int], layersPerBlock: Int) {
        let reversed = Array(blockOutChannels.reversed())
        _convIn.wrappedValue = Conv2d(inputChannels: latentChannels, outputChannels: reversed[0], kernelSize: 3, padding: 1)
        _midBlock.wrappedValue = SDXLVAEMidBlock(channels: reversed[0])
        _upBlocks.wrappedValue = reversed.enumerated().map { i, out in
            SDXLVAEUpBlock(inChannels: i == 0 ? out : reversed[i - 1], outChannels: out, layers: layersPerBlock + 1,
                           upsample: i != reversed.count - 1)
        }
        _convNormOut.wrappedValue = GroupNorm(groupCount: 32, dimensions: blockOutChannels[0], eps: 1e-6, pytorchCompatible: true)
        _convOut.wrappedValue = Conv2d(inputChannels: blockOutChannels[0], outputChannels: 3, kernelSize: 3, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = midBlock(convIn(x))
        for block in upBlocks { h = block(h) }
        return convOut(silu(convNormOut(h)))
    }
}

public final class SDXLVAE: Module {
    @ModuleInfo(key: "decoder") var decoder: SDXLVAEDecoder
    @ModuleInfo(key: "post_quant_conv") var postQuantConv: Conv2d
    public let scalingFactor: Float
    public static let latentChannels = 4
    public static let spatialScale = 8

    public init(blockOutChannels: [Int] = [128, 256, 512, 512], layersPerBlock: Int = 2, scalingFactor: Float = 0.13025) {
        self.scalingFactor = scalingFactor
        _decoder.wrappedValue = SDXLVAEDecoder(latentChannels: Self.latentChannels, blockOutChannels: blockOutChannels,
                                               layersPerBlock: layersPerBlock)
        _postQuantConv.wrappedValue = Conv2d(inputChannels: Self.latentChannels, outputChannels: Self.latentChannels, kernelSize: 1)
        super.init()
    }

    /// Reads `vae/config.json` for the widths and the scaling factor.
    public static func read(_ url: URL) throws -> SDXLVAE {
        let data = try Data(contentsOf: url)
        let json = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        return SDXLVAE(
            blockOutChannels: (json["block_out_channels"] as? [NSNumber])?.map(\.intValue) ?? [128, 256, 512, 512],
            layersPerBlock: (json["layers_per_block"] as? NSNumber)?.intValue ?? 2,
            scalingFactor: (json["scaling_factor"] as? NSNumber)?.floatValue ?? 0.13025
        )
    }

    /// The decoder's tensors, convolutions channels-last, in float32; the encoder's are left out.
    public static func keys(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var mapped: [String: MLXArray] = [:]
        for (key, value) in weights where !key.hasPrefix("encoder.") && !key.hasPrefix("quant_conv.") {
            let name = key.replacingOccurrences(of: ".to_out.0.", with: ".to_out.")
            let tensor = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            mapped[name] = tensor.asType(.float32)
        }
        return mapped
    }

    /// [B, h, w, 4] latents as the sampler leaves them → [B, H, W, 3] in [-1, 1], float32.
    public func decode(_ latents: MLXArray) -> MLXArray {
        decoder(postQuantConv(latents.asType(.float32) / scalingFactor))
    }
}
