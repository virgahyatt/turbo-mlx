import Foundation
import MLX
import MLXNN

public enum Trellis2Error: LocalizedError {
    case unreadable(URL)
    case unsupported(String)
    case missingFile(String, URL)
    case noPicture
    case objectsOnly
    case steps(Int)
    case resolution(String)
    case empty

    public var errorDescription: String? {
        switch self {
        case .unreadable(let url): "Couldn’t read TRELLIS.2’s configuration at \(url.path)."
        case .unsupported(let what): "This TRELLIS.2 checkpoint uses \(what), which the engine does not run."
        case .missingFile(let name, let url): "The TRELLIS.2 model at \(url.path) has no \(name)."
        case .noPicture: "TRELLIS.2 makes an object from a picture: give it one."
        case .objectsOnly: "TRELLIS.2 makes 3D objects, not images."
        case .steps(let n): "TRELLIS.2 takes 4 to 50 steps; \(n) is not."
        case .resolution(let r): "TRELLIS.2’s resolution is 512, 1024 or 1536, not \(r)."
        case .empty: "TRELLIS.2 found no object in the picture (the structure came out empty)."
        }
    }
}

// MARK: - The sparse structure decoder (TRELLIS v1's `ss_dec_conv3d_16l8`): dense 3D convolutions, 16³ × 8 → 64³.

final class Trellis2ChannelNorm: Module {
    let weight: MLXArray
    let bias: MLXArray

    init(_ channels: Int) {
        weight = MLXArray.ones([channels])
        bias = MLXArray.zeros([channels])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray { trellis2LayerNorm(x, weight: weight, bias: bias, eps: 1e-5) }
}

final class Trellis2ResBlock3d: Module {
    @ModuleInfo(key: "norm1") var norm1: Trellis2ChannelNorm
    @ModuleInfo(key: "conv1") var conv1: Conv3d
    @ModuleInfo(key: "norm2") var norm2: Trellis2ChannelNorm
    @ModuleInfo(key: "conv2") var conv2: Conv3d

    init(_ channels: Int) {
        _norm1.wrappedValue = Trellis2ChannelNorm(channels)
        _conv1.wrappedValue = Conv3d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1)
        _norm2.wrappedValue = Trellis2ChannelNorm(channels)
        _conv2.wrappedValue = Conv3d(inputChannels: channels, outputChannels: channels, kernelSize: 3, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = conv1(silu(norm1(x)))
        return conv2(silu(norm2(h))) + x
    }
}

/// Convolution to 8 × the channels, then the 3D pixel shuffle to twice the size.
final class Trellis2PixelShuffleUp: Module {
    @ModuleInfo(key: "conv") var conv: Conv3d
    let output: Int

    init(_ input: Int, _ output: Int) {
        self.output = output
        _conv.wrappedValue = Conv3d(inputChannels: input, outputChannels: output * 8, kernelSize: 3, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let h = conv(x)
        let (b, d, hh, w) = (h.dim(0), h.dim(1), h.dim(2), h.dim(3))
        return h.reshaped([b, d, hh, w, output, 2, 2, 2]).transposed(0, 1, 5, 2, 6, 3, 7, 4)
            .reshaped([b, 2 * d, 2 * hh, 2 * w, output])
    }
}

public final class Trellis2StructureDecoder: Module {
    @ModuleInfo(key: "input_layer") var inputLayer: Conv3d
    @ModuleInfo(key: "middle_block") var middle: [Trellis2ResBlock3d]
    @ModuleInfo(key: "res") var res: [Trellis2ResBlock3d]
    @ModuleInfo(key: "ups") var ups: [Trellis2PixelShuffleUp]
    @ModuleInfo(key: "out_norm") var outNorm: Trellis2ChannelNorm
    @ModuleInfo(key: "out_conv") var outConv: Conv3d
    let channels: [Int]
    let resPerStage: Int

    init(latent: Int, channels: [Int], resBlocks: Int, middleBlocks: Int, out: Int) {
        self.channels = channels
        resPerStage = resBlocks
        _inputLayer.wrappedValue = Conv3d(inputChannels: latent, outputChannels: channels[0], kernelSize: 3, padding: 1)
        _middle.wrappedValue = (0 ..< middleBlocks).map { _ in Trellis2ResBlock3d(channels[0]) }
        _res.wrappedValue = channels.flatMap { c in (0 ..< resBlocks).map { _ in Trellis2ResBlock3d(c) } }
        _ups.wrappedValue = (0 ..< channels.count - 1).map { Trellis2PixelShuffleUp(channels[$0], channels[$0 + 1]) }
        _outNorm.wrappedValue = Trellis2ChannelNorm(channels.last!)
        _outConv.wrappedValue = Conv3d(inputChannels: channels.last!, outputChannels: out, kernelSize: 3, padding: 1)
        super.init()
    }

    /// `ss_dec_conv3d_16l8_fp16.{json,safetensors}`: PyTorch's [out, in, d, h, w] convolutions turned channels-last,
    /// `blocks.N` split into the residual blocks and the upsamplers, all in float16 as `use_fp16` runs it but the
    /// input and output layers (float32).
    public static func load(_ base: URL) throws -> Trellis2StructureDecoder {
        guard let data = try? Data(contentsOf: base.appendingPathExtension("json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let args = json["args"] as? [String: Any]
        else { throw Trellis2Error.unreadable(base.appendingPathExtension("json")) }
        let channels = (args["channels"] as? [NSNumber])?.map(\.intValue) ?? [512, 128, 32]
        let resBlocks = (args["num_res_blocks"] as? NSNumber)?.intValue ?? 2
        let model = Trellis2StructureDecoder(
            latent: (args["latent_channels"] as? NSNumber)?.intValue ?? 8, channels: channels, resBlocks: resBlocks,
            middleBlocks: (args["num_res_blocks_middle"] as? NSNumber)?.intValue ?? 2,
            out: (args["out_channels"] as? NSNumber)?.intValue ?? 1)
        // blocks.N: per stage `resBlocks` residual blocks then (but the last stage) an upsampler.
        var blockNames: [String] = []
        var (resIndex, upIndex) = (0, 0)
        for stage in 0 ..< channels.count {
            for _ in 0 ..< resBlocks { blockNames.append("res.\(resIndex)"); resIndex += 1 }
            if stage < channels.count - 1 { blockNames.append("ups.\(upIndex)"); upIndex += 1 }
        }
        var tensors: [String: MLXArray] = [:]
        for (key, value) in try loadArrays(url: base.appendingPathExtension("safetensors")) {
            var name = key
            if key.hasPrefix("blocks."), let dot = key.dropFirst(7).firstIndex(of: "."),
               let index = Int(key[key.index(key.startIndex, offsetBy: 7) ..< dot]) {
                name = blockNames[index] + key[dot...]
            }
            name = name.replacingOccurrences(of: "out_layer.0.", with: "out_norm.").replacingOccurrences(of: "out_layer.2.", with: "out_conv.")
            var v = value
            if v.ndim == 5 { v = v.transposed(0, 2, 3, 4, 1) }
            let full = name.hasPrefix("input_layer") || name.hasPrefix("out_") || name.contains("norm")
            tensors[name] = v.asType(full ? .float32 : .float16)
        }
        try WeightLoading.apply(tensors, to: model)
        eval(model)
        return model
    }

    /// The structure latent [1, 16, 16, 16, 8] (x, y, z, channels) → occupancy logits [1, 64, 64, 64, 1], float32.
    public func callAsFunction(_ z: MLXArray) -> MLXArray {
        var h = inputLayer(z.asType(.float32)).asType(.float16)
        for block in middle { h = block(h) }
        var r = 0
        for stage in 0 ..< channels.count {
            for _ in 0 ..< resPerStage { h = res[r](h); r += 1 }
            if stage < ups.count { h = ups[stage](h) }
        }
        h = silu(outNorm(h.asType(.float32)))
        return conv3dFloat32(h)
    }

    private func conv3dFloat32(_ h: MLXArray) -> MLXArray {
        var y = conv3d(h, outConv.weight.asType(.float32), stride: 1, padding: 1)
        if let bias = outConv.bias { y = y + bias.asType(.float32) }
        return y
    }
}

// MARK: - The sparse UNet decoders (`SparseUnetVaeDecoder`, the shape one as `FlexiDualGridVaeDecoder`).

/// A sparse layer's `Linear`, the same as a dense one.
final class Trellis2ConvNeXt: Module {
    @ModuleInfo(key: "conv") var conv: Trellis2SparseConv
    @ModuleInfo(key: "norm") var norm: Trellis2LayerNorm
    @ModuleInfo(key: "fc1") var fc1: Linear
    @ModuleInfo(key: "fc2") var fc2: Linear

    init(_ channels: Int) {
        _conv.wrappedValue = Trellis2SparseConv(channels, channels)
        _norm.wrappedValue = Trellis2LayerNorm(channels, affine: true, eps: 1e-6)
        _fc1.wrappedValue = Linear(channels, 4 * channels)
        _fc2.wrappedValue = Linear(4 * channels, channels)
        super.init()
    }

    func callAsFunction(_ x: Trellis2SparseTensor) -> Trellis2SparseTensor {
        let h = norm(conv(x).feats)
        return x.replacing(fc2(silu(fc1(h))) + x.feats)
    }
}

/// `SparseResBlockC2S3d`: convolution to 8 × the output channels, then each voxel's children (predicted by
/// `to_subdiv`, or the guide's) take one eighth each.
final class Trellis2C2SBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: Trellis2LayerNorm
    @ModuleInfo(key: "conv1") var conv1: Trellis2SparseConv
    @ModuleInfo(key: "conv2") var conv2: Trellis2SparseConv
    @ModuleInfo(key: "to_subdiv") var toSubdiv: Linear?
    let input: Int, output: Int

    init(_ input: Int, _ output: Int, predictsSubdivision: Bool) {
        (self.input, self.output) = (input, output)
        _norm1.wrappedValue = Trellis2LayerNorm(input, affine: true, eps: 1e-6)
        _conv1.wrappedValue = Trellis2SparseConv(input, output * 8)
        _conv2.wrappedValue = Trellis2SparseConv(output, output)
        _toSubdiv.wrappedValue = predictsSubdivision ? Linear(input, 8) : nil
        super.init()
    }

    func callAsFunction(_ x: Trellis2SparseTensor) throws -> Trellis2SparseTensor {
        let n = x.grid.count
        let transition: (grid: Trellis2Grid, source: MLXArray)
        if let toSubdiv {
            let mask = (toSubdiv(x.feats) .> 0).asType(.uint8)
            eval(mask)
            transition = x.grid.subdivided(mask.asArray(UInt8.self))
        } else if let child = x.grid.child {
            transition = child
        } else {
            throw Trellis2Error.unsupported("a texture decoder without the shape's subdivisions")
        }
        let h = conv1(x.replacing(silu(norm1(x.feats))))
        let spread = h.feats.reshaped([n * 8, output])[transition.source]
        let skip = MLX.repeated(x.feats.reshaped([n * 8, input / 8])[transition.source], count: output / (input / 8), axis: 1)
        let child = Trellis2SparseTensor(feats: silu(trellis2LayerNorm(spread, weight: nil, bias: nil, eps: 1e-6)), grid: transition.grid)
        return child.replacing(conv2(child).feats + skip)
    }
}

final class Trellis2DecoderStage: Module {
    @ModuleInfo(key: "blocks") var blocks: [Trellis2ConvNeXt]

    init(channels: Int, count: Int) {
        _blocks.wrappedValue = (0 ..< count).map { _ in Trellis2ConvNeXt(channels) }
        super.init()
    }
}

public final class Trellis2SparseDecoder: Module {
    @ModuleInfo(key: "from_latent") var fromLatent: Linear
    @ModuleInfo(key: "stages") var stages: [Trellis2DecoderStage]
    @ModuleInfo(key: "ups") var ups: [Trellis2C2SBlock]
    @ModuleInfo(key: "output_layer") var outputLayer: Linear
    public let outChannels: Int

    init(out: Int, channels: [Int], latent: Int, blocks: [Int], predictsSubdivision: Bool) {
        outChannels = out
        _fromLatent.wrappedValue = Linear(latent, channels[0])
        _stages.wrappedValue = zip(channels, blocks).map { Trellis2DecoderStage(channels: $0, count: $1) }
        _ups.wrappedValue = (0 ..< channels.count - 1).map {
            Trellis2C2SBlock(channels[$0], channels[$0 + 1], predictsSubdivision: predictsSubdivision)
        }
        _outputLayer.wrappedValue = Linear(channels.last!, out)
        super.init()
    }

    /// `name.{json,safetensors}` (float16, as `use_fp16` runs it). The shape decoder's 7 outputs (`FlexiDualGrid`)
    /// come from `out_channels` 7; it predicts its subdivisions, the texture decoder follows the shape's.
    public static func load(_ base: URL, shape: Bool) throws -> Trellis2SparseDecoder {
        guard let data = try? Data(contentsOf: base.appendingPathExtension("json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let args = json["args"] as? [String: Any]
        else { throw Trellis2Error.unreadable(base.appendingPathExtension("json")) }
        let channels = (args["model_channels"] as? [NSNumber])?.map(\.intValue) ?? [1024, 512, 256, 128, 64]
        let blocks = (args["num_blocks"] as? [NSNumber])?.map(\.intValue) ?? [4, 16, 8, 4, 0]
        for type in (args["block_type"] as? [String] ?? []) where type != "SparseConvNeXtBlock3d" {
            throw Trellis2Error.unsupported("the block \(type)")
        }
        for type in (args["up_block_type"] as? [String] ?? []) where type != "SparseResBlockC2S3d" {
            throw Trellis2Error.unsupported("the up block \(type)")
        }
        let out = shape ? 7 : (args["out_channels"] as? NSNumber)?.intValue ?? 6
        let predicts = shape || (args["pred_subdiv"] as? Bool ?? true)
        let model = Trellis2SparseDecoder(out: out, channels: channels, latent: (args["latent_channels"] as? NSNumber)?.intValue ?? 32,
                                          blocks: blocks, predictsSubdivision: predicts)
        var tensors: [String: MLXArray] = [:]
        for (key, value) in try loadArrays(url: base.appendingPathExtension("safetensors")) {
            var name = key
            let parts = key.split(separator: ".", maxSplits: 3).map(String.init)
            if parts.count == 4, parts[0] == "blocks", let i = Int(parts[1]), let j = Int(parts[2]) {
                let rest = parts[3].replacingOccurrences(of: "mlp.0.", with: "fc1.").replacingOccurrences(of: "mlp.2.", with: "fc2.")
                name = j < blocks[i] ? "stages.\(i).blocks.\(j).\(rest)" : "ups.\(i).\(rest)"
            }
            tensors[name] = value.asType(.float16)
        }
        try WeightLoading.apply(tensors, to: model)
        eval(model)
        return model
    }

    /// The latent (float32) through every stage → the outputs [N, out] (float32) on the finest grid.
    public func callAsFunction(_ latent: Trellis2SparseTensor, inspect: ((String, MLXArray) -> Void)? = nil) throws -> Trellis2SparseTensor {
        var h = latent.replacing(fromLatent(latent.feats.asType(.float16)).asType(.float16))
        for (i, stage) in stages.enumerated() {
            for block in stage.blocks { h = block(h) }
            if i < ups.count { h = try ups[i](h) }
            eval(h.feats)
            inspect?("stage\(i)", h.feats)
        }
        let normed = trellis2LayerNorm(h.feats.asType(.float32), weight: nil, bias: nil, eps: 1e-5)
        return h.replacing(outputLayer(normed).asType(.float32))
    }

    /// `upsample(x, upsample_times)`: the grid after that many stages (the shape decoder's cascade).
    public func upsample(_ latent: Trellis2SparseTensor, times: Int) throws -> Trellis2Grid {
        var h = latent.replacing(fromLatent(latent.feats.asType(.float16)).asType(.float16))
        for i in 0 ..< times {
            for block in stages[i].blocks { h = block(h) }
            h = try ups[i](h)
            eval(h.feats)
        }
        return h.grid
    }
}
