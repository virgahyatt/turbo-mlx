import Foundation
import MLX
import MLXNN

// Wan 2.1's causal 3D VAE (diffusers' `AutoencoderKLWan`, used by Wan 2.1 and Wan 2.2's A14B models): 4× in time and
// 8× in space, 16 latent channels. Video runs as the official code runs it, a chunk at a time with each causal
// convolution keeping the last two frames it saw (`feat_cache`): the encoder takes the first frame alone, then four at a
// time; the decoder takes one latent frame at a time, the first giving one frame and every other four (the temporal
// up-sampling skips the first chunk). So a clip of 4k + 1 frames has k + 1 latents, and frames leave the decoder as
// they are made. Activations are channels-last [B, T, H, W, C], in float32 as the checkpoint is. `weights(_:)` turns
// the diffusers checkpoint into this tree (PyTorch's convolution layouts to MLX's, the encoder's flat list split).

/// Each causal convolution's last frames between chunks, in the order the network meets them. A temporal
/// up-sampling's slot is first marked (`Rep`: its first chunk skipped it) and then holds frames like the others.
final class WanFeatureCache {
    var slots: [MLXArray?] = []
    var repeated: Set<Int> = []
    var index = 0

    /// The next slot, created empty the first time through.
    func next() -> Int {
        if index == slots.count { slots.append(nil) }
        index += 1
        return index - 1
    }
}

/// How many frames a causal convolution keeps for the next chunk (`CACHE_T`).
private let cachedFrames = 2

/// `WanCausalConv3d`: a 3D convolution padded with zeros before in time (twice the padding, none after) and evenly in
/// space; with a cache, the previous chunk's last frames stand in for (part of) the zeros.
final class WanCausalConv3d: Module {
    @ParameterInfo var weight: MLXArray
    @ParameterInfo var bias: MLXArray
    let kernel: (t: Int, h: Int, w: Int)
    let stride: (t: Int, h: Int, w: Int)
    let padding: (t: Int, h: Int, w: Int)

    init(_ inChannels: Int, _ outChannels: Int, kernel: (Int, Int, Int), stride: (Int, Int, Int) = (1, 1, 1), padding: (Int, Int, Int)) {
        self.kernel = kernel
        self.stride = stride
        self.padding = padding
        _weight.wrappedValue = MLXArray.zeros([outChannels, kernel.0, kernel.1, kernel.2, inChannels])
        _bias.wrappedValue = MLXArray.zeros([outChannels])
        super.init()
    }

    convenience init(_ inChannels: Int, _ outChannels: Int, kernel: Int, padding: Int) {
        self.init(inChannels, outChannels, kernel: (kernel, kernel, kernel), padding: (padding, padding, padding))
    }

    func callAsFunction(_ x: MLXArray, cache: MLXArray? = nil) -> MLXArray {
        var x = x
        var front = 2 * padding.t
        if let cache, front > 0 {
            x = concatenated([cache, x], axis: 1)
            front -= cache.dim(1)
        }
        if front > 0 || padding.h > 0 || padding.w > 0 {
            x = padded(x, widths: [IntOrPair(0), IntOrPair((max(front, 0), 0)), IntOrPair(padding.h), IntOrPair(padding.w), IntOrPair(0)])
        }
        return conv3d(x, weight, stride: [stride.t, stride.h, stride.w], padding: 0) + bias
    }

    /// The convolution with the chunk cache (`feat_cache`): the slot's frames go in front, then the slot keeps this
    /// input's last two frames (with the slot's last one in front when the input has only one).
    func callAsFunction(_ x: MLXArray, cache: WanFeatureCache?) -> MLXArray {
        guard let cache else { return self(x, cache: nil as MLXArray?) }
        let slot = cache.next()
        var keep = x[0..., max(0, x.dim(1) - cachedFrames)...]
        if keep.dim(1) < cachedFrames, let previous = cache.slots[slot] {
            keep = concatenated([previous[0..., (previous.dim(1) - 1)...], keep], axis: 1)
        }
        let y = self(x, cache: cache.slots[slot])
        cache.slots[slot] = keep
        return y
    }
}

/// `WanRMS_norm`: the L2 norm over the channels (floored at 1e-12), times √C and the learned scale (`gamma`).
final class WanVAENorm: Module {
    @ParameterInfo var gamma: MLXArray
    let scale: Float

    init(_ channels: Int) {
        scale = Float(channels).squareRoot()
        _gamma.wrappedValue = MLXArray.ones([channels])
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let norm = sqrt((x * x).sum(axis: -1, keepDims: true))
        return x / maximum(norm, MLXArray(Float(1e-12)).asType(norm.dtype)) * scale * gamma
    }
}

/// `WanResidualBlock`: norm, SiLU, 3³ causal convolution, twice, plus the input (through a 1³ convolution when the
/// channels change).
final class WanVAEResidualBlock: Module {
    @ModuleInfo(key: "norm1") var norm1: WanVAENorm
    @ModuleInfo(key: "conv1") var conv1: WanCausalConv3d
    @ModuleInfo(key: "norm2") var norm2: WanVAENorm
    @ModuleInfo(key: "conv2") var conv2: WanCausalConv3d
    @ModuleInfo(key: "conv_shortcut") var convShortcut: WanCausalConv3d?

    init(_ inChannels: Int, _ outChannels: Int) {
        _norm1.wrappedValue = WanVAENorm(inChannels)
        _conv1.wrappedValue = WanCausalConv3d(inChannels, outChannels, kernel: 3, padding: 1)
        _norm2.wrappedValue = WanVAENorm(outChannels)
        _conv2.wrappedValue = WanCausalConv3d(outChannels, outChannels, kernel: 3, padding: 1)
        _convShortcut.wrappedValue = inChannels != outChannels ? WanCausalConv3d(inChannels, outChannels, kernel: 1, padding: 0) : nil
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: WanFeatureCache?) -> MLXArray {
        let shortcut = convShortcut.map { $0(x, cache: nil as MLXArray?) } ?? x
        var h = conv1(silu(norm1(x)), cache: cache)
        h = conv2(silu(norm2(h)), cache: cache)
        return h + shortcut
    }
}

/// `WanAttentionBlock`: one-head self-attention over each frame's pixels (1×1 convolutions as linears).
final class WanVAEAttention: Module {
    @ModuleInfo(key: "norm") var norm: WanVAENorm
    @ModuleInfo(key: "to_qkv") var toQKV: Conv2d
    @ModuleInfo(key: "proj") var proj: Conv2d

    init(_ dim: Int) {
        _norm.wrappedValue = WanVAENorm(dim)
        _toQKV.wrappedValue = Conv2d(inputChannels: dim, outputChannels: 3 * dim, kernelSize: 1)
        _proj.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim, kernelSize: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let (batch, time, height, width, channels) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
        let frames = x.reshaped([batch * time, height, width, channels])
        let qkv = toQKV(norm(frames)).reshaped([batch * time, height * width, 3 * channels])
        let parts = qkv.split(parts: 3, axis: -1)
        let attended = ChunkedAttention.attend(queries: parts[0], keys: parts[1], values: parts[2], scale: 1 / Float(channels).squareRoot())
        let merged = proj(attended.reshaped([batch * time, height, width, channels]))
        return merged.reshaped([batch, time, height, width, channels]) + x
    }
}

/// `WanMidBlock`: residual block, attention, residual block.
final class WanVAEMidBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [WanVAEResidualBlock]
    @ModuleInfo(key: "attentions") var attentions: [WanVAEAttention]

    init(_ dim: Int) {
        _resnets.wrappedValue = [WanVAEResidualBlock(dim, dim), WanVAEResidualBlock(dim, dim)]
        _attentions.wrappedValue = [WanVAEAttention(dim)]
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: WanFeatureCache?) -> MLXArray {
        resnets[1](attentions[0](resnets[0](x, cache: cache)), cache: cache)
    }
}

/// `WanResample`: up-sampling (nearest ×2 per frame, a 3×3 convolution halving the channels; `upsample3d` first
/// doubles the frames with a temporal convolution) or down-sampling (a zero row and column at the bottom and right, a
/// stride-2 3×3 convolution; `downsample3d` then halves the frames with a stride-2 temporal convolution).
final class WanResample: Module {
    enum Mode { case upsample2d, upsample3d, downsample2d, downsample3d }

    @ModuleInfo(key: "resample") var resample: Conv2d
    @ModuleInfo(key: "time_conv") var timeConv: WanCausalConv3d?

    let mode: Mode

    init(_ dim: Int, mode: Mode) {
        self.mode = mode
        switch mode {
        case .upsample2d, .upsample3d:
            _resample.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim / 2, kernelSize: 3, padding: 1)
            _timeConv.wrappedValue = mode == .upsample3d ? WanCausalConv3d(dim, 2 * dim, kernel: (3, 1, 1), padding: (1, 0, 0)) : nil
        case .downsample2d, .downsample3d:
            _resample.wrappedValue = Conv2d(inputChannels: dim, outputChannels: dim, kernelSize: 3, stride: 2)
            _timeConv.wrappedValue = mode == .downsample3d
                ? WanCausalConv3d(dim, dim, kernel: (3, 1, 1), stride: (2, 1, 1), padding: (0, 0, 0)) : nil
        }
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: WanFeatureCache?) -> MLXArray {
        var x = x
        if mode == .upsample3d, let timeConv, let cache {
            let slot = cache.next()
            if case .none = cache.slots[slot], !cache.repeated.contains(slot) {
                // The first chunk: its one frame is not doubled.
                cache.repeated.insert(slot)
            } else {
                let wasRepeated = cache.repeated.contains(slot)
                var keep = x[0..., max(0, x.dim(1) - cachedFrames)...]
                if keep.dim(1) < cachedFrames {
                    if wasRepeated {
                        keep = concatenated([MLXArray.zeros(like: keep), keep], axis: 1)
                    } else if let previous = cache.slots[slot] {
                        keep = concatenated([previous[0..., (previous.dim(1) - 1)...], keep], axis: 1)
                    }
                }
                let doubled = wasRepeated ? timeConv(x, cache: nil as MLXArray?) : timeConv(x, cache: cache.slots[slot])
                cache.slots[slot] = keep
                cache.repeated.remove(slot)
                // [B, T, H, W, 2C] → [B, 2T, H, W, C]: the first C channels make each frame's first copy.
                let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
                x = doubled.reshaped([b, t, h, w, 2, c]).transposed(0, 1, 4, 2, 3, 5).reshaped([b, 2 * t, h, w, c])
            }
        }
        let (b, t, h, w, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3), x.dim(4))
        var frames = x.reshaped([b * t, h, w, c])
        switch mode {
        case .upsample2d, .upsample3d:
            frames = repeated(repeated(frames, count: 2, axis: 1), count: 2, axis: 2)
        case .downsample2d, .downsample3d:
            frames = padded(frames, widths: [IntOrPair(0), IntOrPair((0, 1)), IntOrPair((0, 1)), IntOrPair(0)])
        }
        frames = resample(frames)
        x = frames.reshaped([b, t, frames.dim(1), frames.dim(2), frames.dim(3)])
        if mode == .downsample3d, let timeConv, let cache {
            let slot = cache.next()
            if let previous = cache.slots[slot] {
                let keep = x[0..., (x.dim(1) - 1)...]
                x = timeConv(concatenated([previous[0..., (previous.dim(1) - 1)...], x], axis: 1), cache: nil as MLXArray?)
                cache.slots[slot] = keep
            } else {
                // The first chunk keeps its frames as they are.
                cache.slots[slot] = x
            }
        }
        return x
    }
}

/// `WanUpBlock`: residual blocks, then the up-sampling (none in the last block).
final class WanVAEUpBlock: Module {
    @ModuleInfo(key: "resnets") var resnets: [WanVAEResidualBlock]
    @ModuleInfo(key: "upsamplers") var upsamplers: [WanResample]

    init(_ inChannels: Int, _ outChannels: Int, blocks: Int, mode: WanResample.Mode?) {
        var resnets: [WanVAEResidualBlock] = []
        var current = inChannels
        for _ in 0 ..< blocks {
            resnets.append(WanVAEResidualBlock(current, outChannels))
            current = outChannels
        }
        _resnets.wrappedValue = resnets
        _upsamplers.wrappedValue = mode.map { [WanResample(outChannels, mode: $0)] } ?? []
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: WanFeatureCache?) -> MLXArray {
        var h = x
        for resnet in resnets { h = resnet(h, cache: cache) }
        for upsampler in upsamplers { h = upsampler(h, cache: cache) }
        return h
    }
}

final class WanVAEDecoder: Module {
    @ModuleInfo(key: "conv_in") var convIn: WanCausalConv3d
    @ModuleInfo(key: "mid_block") var midBlock: WanVAEMidBlock
    @ModuleInfo(key: "up_blocks") var upBlocks: [WanVAEUpBlock]
    @ModuleInfo(key: "norm_out") var normOut: WanVAENorm
    @ModuleInfo(key: "conv_out") var convOut: WanCausalConv3d

    /// `base` 96, multipliers (1, 2, 4, 4): stages of 384, 384, 192, 96 channels; the first two double the frames.
    init(base: Int = 96, latentChannels: Int = 16) {
        let dims = [4, 4, 4, 2, 1].map { $0 * base }
        let temporal = [true, true, false]
        _convIn.wrappedValue = WanCausalConv3d(latentChannels, dims[0], kernel: 3, padding: 1)
        _midBlock.wrappedValue = WanVAEMidBlock(dims[0])
        _upBlocks.wrappedValue = (0 ..< 4).map { i in
            let input = i > 0 ? dims[i] / 2 : dims[i]
            let mode: WanResample.Mode? = i < 3 ? (temporal[i] ? .upsample3d : .upsample2d) : nil
            return WanVAEUpBlock(input, dims[i + 1], blocks: 3, mode: mode)
        }
        _normOut.wrappedValue = WanVAENorm(dims[4])
        _convOut.wrappedValue = WanCausalConv3d(dims[4], 3, kernel: 3, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: WanFeatureCache?) -> MLXArray {
        var h = midBlock(convIn(x, cache: cache), cache: cache)
        for block in upBlocks { h = block(h, cache: cache) }
        return convOut(silu(normOut(h)), cache: cache)
    }
}

final class WanVAEEncoder: Module {
    @ModuleInfo(key: "conv_in") var convIn: WanCausalConv3d
    /// The flat `down_blocks` list of the checkpoint, split by `WanVideoVAE.weights`: its residual blocks here …
    @ModuleInfo(key: "resnets") var resnets: [WanVAEResidualBlock]
    /// … and its three down-samplings here (after the 2nd, 4th and 6th residual block).
    @ModuleInfo(key: "downsamplers") var downsamplers: [WanResample]
    @ModuleInfo(key: "mid_block") var midBlock: WanVAEMidBlock
    @ModuleInfo(key: "norm_out") var normOut: WanVAENorm
    @ModuleInfo(key: "conv_out") var convOut: WanCausalConv3d

    /// Stages of 96, 192, 384, 384 channels, two residual blocks each; the first halves the size, the next two the
    /// size and the frames; then 32 channels (the latents' mean and log-variance).
    init(base: Int = 96, latentChannels: Int = 16) {
        let dims = [1, 1, 2, 4, 4].map { $0 * base }
        let temporal = [false, true, true]
        _convIn.wrappedValue = WanCausalConv3d(3, dims[0], kernel: 3, padding: 1)
        var resnets: [WanVAEResidualBlock] = []
        var downsamplers: [WanResample] = []
        for stage in 0 ..< 4 {
            resnets.append(WanVAEResidualBlock(dims[stage], dims[stage + 1]))
            resnets.append(WanVAEResidualBlock(dims[stage + 1], dims[stage + 1]))
            if stage < 3 { downsamplers.append(WanResample(dims[stage + 1], mode: temporal[stage] ? .downsample3d : .downsample2d)) }
        }
        _resnets.wrappedValue = resnets
        _downsamplers.wrappedValue = downsamplers
        _midBlock.wrappedValue = WanVAEMidBlock(dims[4])
        _normOut.wrappedValue = WanVAENorm(dims[4])
        _convOut.wrappedValue = WanCausalConv3d(dims[4], 2 * latentChannels, kernel: 3, padding: 1)
        super.init()
    }

    func callAsFunction(_ x: MLXArray, cache: WanFeatureCache?) -> MLXArray {
        var h = convIn(x, cache: cache)
        for stage in 0 ..< 4 {
            h = resnets[2 * stage](h, cache: cache)
            h = resnets[2 * stage + 1](h, cache: cache)
            if stage < 3 { h = downsamplers[stage](h, cache: cache) }
        }
        h = midBlock(h, cache: cache)
        return convOut(silu(normOut(h)), cache: cache)
    }
}

public final class WanVideoVAE: Module {
    @ModuleInfo(key: "encoder") var encoder: WanVAEEncoder?
    @ModuleInfo(key: "quant_conv") var quantConv: WanCausalConv3d?
    @ModuleInfo(key: "decoder") var decoder: WanVAEDecoder
    @ModuleInfo(key: "post_quant_conv") var postQuantConv: WanCausalConv3d

    static let latentsMean: [Float] = [-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921]
    static let latentsStd: [Float] = [2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.916]

    public init(withEncoder: Bool = true) {
        let z = WanConfig.latentChannels
        _encoder.wrappedValue = withEncoder ? WanVAEEncoder(latentChannels: z) : nil
        _quantConv.wrappedValue = withEncoder ? WanCausalConv3d(2 * z, 2 * z, kernel: 1, padding: 0) : nil
        _decoder.wrappedValue = WanVAEDecoder(latentChannels: z)
        _postQuantConv.wrappedValue = WanCausalConv3d(z, z, kernel: 1, padding: 0)
        super.init()
    }

    /// The diffusers checkpoint in this tree: convolution weights from PyTorch's [O, I, (D,) H, W] to MLX's
    /// [O, (D,) H, W, I], the norms' `gamma` flat, the encoder's `down_blocks.N` (residual blocks at 0, 1, 3, 4, 6, 7,
    /// 9, 10 and down-samplings at 2, 5, 8) as `resnets.K` and `downsamplers.K`, the resamplings' `resample.1` (the
    /// convolution after the up-sampling or the padding) as `resample`.
    public static func weights(_ tensors: [String: MLXArray]) -> [String: MLXArray] {
        let downsamplings = [2: 0, 5: 1, 8: 2]
        var renamed: [String: MLXArray] = [:]
        for (key, value) in tensors {
            var parts = key.split(separator: ".").map(String.init)
            if parts.count > 2, parts[0] == "encoder", parts[1] == "down_blocks", let index = Int(parts[2]) {
                if let k = downsamplings[index] {
                    parts[1] = "downsamplers"
                    parts[2] = String(k)
                } else {
                    parts[1] = "resnets"
                    parts[2] = String(index - downsamplings.keys.filter { $0 < index }.count)
                }
            }
            if let i = parts.firstIndex(of: "resample"), i + 1 < parts.count, parts[i + 1] == "1" { parts.remove(at: i + 1) }
            var tensor = value
            switch tensor.ndim {
            case 5: tensor = tensor.transposed(0, 2, 3, 4, 1)
            case 4: tensor = tensor.transposed(0, 2, 3, 1)
            default: break
            }
            if parts.last == "gamma" { tensor = tensor.reshaped([-1]) }
            renamed[parts.joined(separator: ".")] = tensor
        }
        return renamed
    }

    /// Video [1, T, H, W, 3] in [−1, 1] (T = 4k + 1) → normalized latents [1, k + 1, H/8, W/8, 16]: the encoder's mean,
    /// as `retrieve_latents(sample_mode="argmax")` takes it, minus the per-channel mean, over the per-channel std.
    public func encode(_ video: MLXArray, isCancelled: () -> Bool = { false }) throws -> MLXArray {
        guard let encoder, let quantConv else { preconditionFailure("this VAE was built without its encoder") }
        let cache = WanFeatureCache()
        var chunks: [MLXArray] = []
        let frames = video.dim(1)
        for i in 0 ..< (1 + (frames - 1) / WanConfig.temporalScale) {
            cache.index = 0
            let range = i == 0 ? 0 ..< 1 : (1 + 4 * (i - 1)) ..< (1 + 4 * i)
            let out = encoder(video[0..., range], cache: cache)
            eval(out)
            for case let slot? in cache.slots { eval(slot) }
            chunks.append(out)
            if isCancelled() { throw GenerationError.cancelled }
        }
        let moments = quantConv(concatenated(chunks, axis: 1), cache: nil as MLXArray?)
        let z = WanConfig.latentChannels
        let mean = MLXArray(Self.latentsMean).reshaped([1, 1, 1, 1, z])
        let std = MLXArray(Self.latentsStd).reshaped([1, 1, 1, 1, z])
        return (moments[.ellipsis, 0 ..< z] - mean) / std
    }

    /// Normalized latents [1, T, h, w, 16] → frames [N, 8h, 8w, 3] uint8 handed to `frames` as each latent frame is
    /// decoded (1, then 4 at a time: 4T − 3 in all), clipped to [−1, 1] and rounded as the video processor rounds them.
    public func decode(_ latents: MLXArray, frames: (MLXArray) throws -> Void, isCancelled: () -> Bool = { false }) throws {
        let z = WanConfig.latentChannels
        let mean = MLXArray(Self.latentsMean).reshaped([1, 1, 1, 1, z])
        let std = MLXArray(Self.latentsStd).reshaped([1, 1, 1, 1, z])
        let x = postQuantConv((latents.asType(.float32) * std + mean), cache: nil as MLXArray?)
        let cache = WanFeatureCache()
        for i in 0 ..< x.dim(1) {
            cache.index = 0
            let out = clip(decoder(x[0..., i ..< i + 1], cache: cache), min: -1, max: 1)
            let pixels = ((out[0] + 1) * 127.5).round().asType(.uint8)
            eval(pixels)
            for case let slot? in cache.slots { eval(slot) }
            try frames(pixels)
            if isCancelled() { throw GenerationError.cancelled }
        }
    }
}
