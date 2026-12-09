import Foundation
import MLX
import MLXNN

// SDXL's autoencoder encoder (diffusers' `Encoder` and `quant_conv` of `AutoencoderKL`), in float32 like the
// decoder. Text-to-image never needs it, so it is a model of its own, loaded only to train a LoRA, where it
// turns the training pictures into latents once.

/// diffusers' `Downsample2D` with `padding=0`: one row and column of zeros at the bottom and right, then a
/// 3 × 3 convolution with stride 2.
final class SDXLVAEDownsample: Module {
    @ModuleInfo(key: "conv") var conv: Conv2d

    init(channels: Int) {
        _conv.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: 3, stride: 2, padding: 0)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        conv(padded(x, widths: [.init((0, 0)), .init((0, 1)), .init((0, 1)), .init((0, 0))]))
    }
}

final class SDXLVAEDownBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [SDXLVAEResnet]
    @ModuleInfo(key: "downsamplers") var downsamplers: [SDXLVAEDownsample]

    init(inChannels: Int, outChannels: Int, layers: Int, downsample: Bool) {
        _resnets.wrappedValue = (0 ..< layers).map { SDXLVAEResnet(inChannels: $0 == 0 ? inChannels : outChannels, outChannels: outChannels) }
        _downsamplers.wrappedValue = downsample ? [SDXLVAEDownsample(channels: outChannels)] : []
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = x
        for resnet in resnets { h = resnet(h) }
        for downsampler in downsamplers { h = downsampler(h) }
        return h
    }
}

final class SDXLVAEEncoderBody: Module {
    @ModuleInfo(key: "conv_in") var convIn: Conv2d
    @ModuleInfo(key: "down_blocks") var downBlocks: [SDXLVAEDownBlock]
    @ModuleInfo(key: "mid_block") var midBlock: SDXLVAEMidBlock
    @ModuleInfo(key: "conv_norm_out") var convNormOut: GroupNorm
    @ModuleInfo(key: "conv_out") var convOut: Conv2d

    init(latentChannels: Int, blockOutChannels: [Int], layersPerBlock: Int) {
        _convIn.wrappedValue = Conv2d(inputChannels: 3, outputChannels: blockOutChannels[0], kernelSize: 3, padding: 1)
        _downBlocks.wrappedValue = blockOutChannels.enumerated().map { i, out in
            SDXLVAEDownBlock(inChannels: i == 0 ? blockOutChannels[0] : blockOutChannels[i - 1], outChannels: out,
                             layers: layersPerBlock, downsample: i != blockOutChannels.count - 1)
        }
        let top = blockOutChannels[blockOutChannels.count - 1]
        _midBlock.wrappedValue = SDXLVAEMidBlock(channels: top)
        _convNormOut.wrappedValue = GroupNorm(groupCount: 32, dimensions: top, eps: 1e-6, pytorchCompatible: true)
        // The posterior's mean and log-variance.
        _convOut.wrappedValue = Conv2d(inputChannels: top, outputChannels: 2 * latentChannels, kernelSize: 3, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = convIn(x)
        for block in downBlocks { h = block(h) }
        return convOut(silu(convNormOut(midBlock(h))))
    }
}

public final class SDXLVAEEncoder: Module {
    @ModuleInfo(key: "encoder") var encoder: SDXLVAEEncoderBody
    @ModuleInfo(key: "quant_conv") var quantConv: Conv2d
    public let scalingFactor: Float

    public init(blockOutChannels: [Int] = [128, 256, 512, 512], layersPerBlock: Int = 2, scalingFactor: Float = 0.13025) {
        self.scalingFactor = scalingFactor
        _encoder.wrappedValue = SDXLVAEEncoderBody(latentChannels: SDXLVAE.latentChannels, blockOutChannels: blockOutChannels,
                                                   layersPerBlock: layersPerBlock)
        _quantConv.wrappedValue = Conv2d(inputChannels: 2 * SDXLVAE.latentChannels, outputChannels: 2 * SDXLVAE.latentChannels,
                                         kernelSize: 1)
        super.init()
    }

    /// The encoder of the checkpoint at `modelPath` (diffusers' layout), in float32.
    public static func load(modelPath: URL) throws -> SDXLVAEEncoder {
        let data = try Data(contentsOf: modelPath.appending(path: "vae/config.json"))
        let json = (try JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        let model = SDXLVAEEncoder(
            blockOutChannels: (json["block_out_channels"] as? [NSNumber])?.map(\.intValue) ?? [128, 256, 512, 512],
            layersPerBlock: (json["layers_per_block"] as? NSNumber)?.intValue ?? 2,
            scalingFactor: (json["scaling_factor"] as? NSNumber)?.floatValue ?? 0.13025
        )
        var checkpoint = Checkpoint(root: modelPath)
        try WeightLoading.apply(keys(try checkpoint.loadComponent("vae")), to: model)
        return model
    }

    /// The encoder's tensors, convolutions channels-last, in float32; the decoder's are left out.
    static func keys(_ weights: [String: MLXArray]) -> [String: MLXArray] {
        var mapped: [String: MLXArray] = [:]
        for (key, value) in weights where key.hasPrefix("encoder.") || key.hasPrefix("quant_conv.") {
            let name = key.replacingOccurrences(of: ".to_out.0.", with: ".to_out.")
            let tensor = value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value
            mapped[name] = tensor.asType(.float32)
        }
        return mapped
    }

    /// [B, H, W, 3] pixels in [-1, 1] → the posterior's mean [B, H/8, W/8, 4] times the scaling factor: the
    /// latents the UNet is trained on (the mean, not a sample: the SDXL VAE's posterior is narrow).
    public func encode(_ pixels: MLXArray) -> MLXArray {
        let moments = quantConv(encoder(pixels.asType(.float32)))
        return moments[.ellipsis, 0 ..< SDXLVAE.latentChannels] * scalingFactor
    }
}
