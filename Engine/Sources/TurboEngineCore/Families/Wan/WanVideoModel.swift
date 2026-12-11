import Foundation
import MLX
import MLXNN

public enum WanError: LocalizedError {
    case videoOnly
    case missingFile(String, URL)
    case firstFrameRequired
    case unreadableImage(String)
    case frames(Int)
    case size(Int, Int)
    case fps(Double)
    case sampler(String)

    public var errorDescription: String? {
        switch self {
        case .videoOnly: "Wan 2.2 makes videos, not still images."
        case .missingFile(let name, let url): "The Wan 2.2 model at \(url.path) has no \(name)."
        case .firstFrameRequired: "Wan 2.2 I2V animates a picture: give it the clip's first frame."
        case .unreadableImage(let path): "Could not read the picture \((path as NSString).lastPathComponent)."
        case .frames(let n): "Wan 2.2 makes clips of 4k + 1 frames (5 to 121); \(n) is not."
        case .size(let w, let h): "Wan 2.2 takes sides that are multiples of 16, at most 1280 × 704 pixels in all; \(w) × \(h) is not."
        case .fps(let fps): "Wan 2.2 makes clips at 16 frames a second, not \(fps)."
        case .sampler(let name): "Wan 2.2's samplers are unipc and euler, not \(name)."
        }
    }
}

/// Wan 2.2 I2V-A14B (Wan-AI, Apache 2.0), the experts from Comfy-Org's fp16 repack or an official release and the rest
/// from the diffusers release, run as the official `WanI2V.generate` runs it:
/// the prompt through umT5-XXL (cleaned as `HuggingfaceTokenizer(clean='whitespace')` cleans it, at most 512 tokens,
/// zeros past them); the first frame (and optionally the last) resized to cover the clip and cut from the middle,
/// then encoded by the VAE as a whole clip with the other frames black; the transformer's input the noisy latents
/// next to a mask of the given frames and those latents; 40 UniPC steps on a shift-5 schedule, the high-noise expert
/// for timesteps ≥ 900 and the low-noise one after, each guided against the negative prompt; the VAE's decode one
/// latent frame at a time. The experts are read as bf16 and quantized on loading (`quantize`, 8 bits by default); the
/// text encoder stays bf16 and, with Save memory, goes once the prompts are encoded. LoRAs go on the experts: a file
/// whose name says `high_noise` (or `high-noise`) on the high-noise one, `low_noise` on the low-noise one, any other on
/// both, as Wan 2.2's LoRAs come (lightx2v's 4-step pair among them).
public final class WanVideoModel: VideoFamilyModel, LoRAAdaptableSet {
    /// The experts' checkpoint.
    public let folder: URL
    /// The diffusers folder the text encoder, its tokenizer, the VAE and the configs are read from (the experts'
    /// folder itself when it is the whole diffusers release).
    public let support: URL
    public let config: WanConfig
    /// `transformer` (timesteps ≥ the boundary) and `transformer_2` (the rest).
    public let highNoise: WanTransformer
    public let lowNoise: WanTransformer
    public let vae: WanVideoVAE
    public let bits: Int?
    public var lowRam = false
    private var residentTextEncoder: UMT5Encoder?
    private var tokenizer: UnigramTokenizer?
    /// umT5's states [1, 512, 4096] (bf16, zeros past the prompt) for each prompt encoded.
    private var textCache: [String: MLXArray] = [:]
    private var cacheOrder: [String] = []
    /// Each expert's LoRAs, cast to its layers' compute dtype (lightx2v's are float32).
    public let highNoiseLoRAs = LoRAAdapters(table: .wan, matchesLayerPrecision: true)
    public let lowNoiseLoRAs = LoRAAdapters(table: .wan, matchesLayerPrecision: true)
    public private(set) var loraSpecs: [LoRASpec] = []

    /// What the support folder must hold.
    public static let supportFiles = ["text_encoder/config.json", "tokenizer/tokenizer.json", "vae/diffusion_pytorch_model.safetensors"]

    /// `folder` holds the experts, in any of the three layouts `expertFiles` knows; `support` the diffusers release's
    /// `text_encoder/`, `tokenizer/` and `vae/` (and, optionally, its configs), nil when `folder` is that release.
    public init(folder: URL, support: URL? = nil, quantize: Int? = 8, loadTokenizer: Bool = true) throws {
        self.folder = folder
        let support = support ?? folder
        self.support = support
        for name in Self.supportFiles where !FileManager.default.fileExists(atPath: support.appending(path: name).path) {
            throw WanError.missingFile(name, support)
        }
        config = WanConfig.read(folder: support)
        bits = quantize
        let experts = try Self.expertFiles(folder)
        highNoise = try Self.loadTransformer(experts.high, config: config, bits: quantize, folder: folder)
        lowNoise = try Self.loadTransformer(experts.low, config: config, bits: quantize, folder: folder)
        vae = WanVideoVAE(withEncoder: true)
        try WeightLoading.apply(WanVideoVAE.weights(try loadArrays(url: support.appending(path: "vae/diffusion_pytorch_model.safetensors"))), to: vae)
        eval(vae)
        residentTextEncoder = try loadTextEncoder()
        if loadTokenizer { tokenizer = try UnigramTokenizer(folder: support.appending(path: "tokenizer")) }
    }

    /// The high- and low-noise experts' safetensors: the diffusers release's `transformer/` and `transformer_2/`, the
    /// official release's `high_noise_model/` and `low_noise_model/`, or Comfy-Org's single files
    /// (`split_files/diffusion_models/wan2.2_i2v_{high,low}_noise_14B_*.safetensors`, fp16 or bf16 rather than fp8).
    static func expertFiles(_ folder: URL) throws -> (high: [URL], low: [URL]) {
        let fm = FileManager.default
        for (high, low) in [("transformer", "transformer_2"), ("high_noise_model", "low_noise_model")]
        where fm.fileExists(atPath: folder.appending(path: high).path) {
            return (try Checkpoint.shards(in: folder.appending(path: high), component: ""),
                    try Checkpoint.shards(in: folder.appending(path: low), component: ""))
        }
        let comfy = folder.appending(path: "split_files/diffusion_models")
        let names = (try? fm.contentsOfDirectory(atPath: comfy.path)) ?? []
        func pick(_ noise: String) -> URL? {
            names.filter { $0.hasPrefix("wan2.2_i2v_\(noise)_noise_14B") && $0.hasSuffix(".safetensors") && !$0.contains("fp8") }
                .sorted().first.map { comfy.appending(path: $0) }
        }
        guard let high = pick("high") else { throw WanError.missingFile("the high-noise expert", folder) }
        guard let low = pick("low") else { throw WanError.missingFile("the low-noise expert", folder) }
        return ([high], [low])
    }

    /// One expert, file by file into the module in bf16 (each file's tensors evaluated before the next is read), then
    /// its blocks quantized, which drops the bf16 weights.
    static func loadTransformer(_ shards: [URL], config: WanConfig, bits: Int?, folder: URL) throws -> WanTransformer {
        let transformer = WanTransformer(config: config)
        var loaded = Set<String>()
        for shard in shards {
            let tensors = WanTransformer.keys(try loadArrays(url: shard))
            // A shard holds part of the model: every key must be one of its parameters, in its shape.
            do {
                try transformer.update(parameters: ModuleParameters.unflattened(tensors), verify: [.noUnusedKeys, .shapeMismatch])
            } catch {
                throw WeightLoading.LoadError.update(String(describing: error))
            }
            loaded.formUnion(tensors.keys)
            eval(transformer)
            Memory.clearCache()
        }
        // And every parameter must have come from one of them.
        let expected = transformer.parameters().flattened().map(\.0)
        if let missing = expected.first(where: { !loaded.contains($0) }) { throw WanError.missingFile("the weight \(missing)", folder) }
        if let bits {
            transformer.quantizeBlocks(bits: bits)
            eval(transformer)
            Memory.clearCache()
        }
        return transformer
    }

    // MARK: LoRAs

    /// Which experts a LoRA file is for, from its name: (high noise, low noise).
    static func experts(of spec: LoRASpec) -> (high: Bool, low: Bool) {
        let name = URL(fileURLWithPath: spec.path).lastPathComponent.lowercased().replacingOccurrences(of: "-", with: "_")
        let high = name.contains("high_noise") || name.contains("highnoise")
        let low = name.contains("low_noise") || name.contains("lownoise")
        return high == low ? (true, true) : (high, low)
    }

    public func setLoRAs(_ specs: [LoRASpec]) throws -> [String] {
        let high = specs.filter { Self.experts(of: $0).high }
        let low = specs.filter { Self.experts(of: $0).low }
        do {
            let highLines = try highNoiseLoRAs.set(high, on: highNoise).map { $0 + " (high-noise expert)" }
            let lowLines = try lowNoiseLoRAs.set(low, on: lowNoise).map { $0 + " (low-noise expert)" }
            loraSpecs = specs
            return highLines + lowLines
        } catch {
            // A file that does not fit leaves the model without any, on both experts.
            _ = try? highNoiseLoRAs.set([], on: highNoise)
            _ = try? lowNoiseLoRAs.set([], on: lowNoise)
            loraSpecs = []
            throw error
        }
    }

    func loadTextEncoder() throws -> UMT5Encoder {
        let encoderFolder = support.appending(path: "text_encoder")
        let encoder = UMT5Encoder(config: UMT5Config.read(encoderFolder.appending(path: "config.json")))
        var tensors: [String: MLXArray] = [:]
        for shard in try Checkpoint.shards(in: encoderFolder, component: "") {
            for (key, value) in try loadArrays(url: shard) { tensors[key] = value }
        }
        try WeightLoading.apply(UMT5Encoder.keys(tensors), to: encoder)
        eval(encoder)
        return encoder
    }

    /// The text encoder, read again if Save memory had released it.
    public func textEncoder() throws -> UMT5Encoder {
        if let residentTextEncoder { return residentTextEncoder }
        let encoder = try loadTextEncoder()
        residentTextEncoder = encoder
        return encoder
    }

    // MARK: The prompt

    /// The token ids as `HuggingfaceTokenizer(clean='whitespace')` makes them: `ftfy`, HTML unescaped twice,
    /// whitespace collapsed (the cleaning MOSS-SoundEffect's port already does), then umT5's ids with `</s>`, at most 512.
    public func tokenIds(_ text: String) throws -> [Int] {
        let tokenizer = try self.tokenizer ?? UnigramTokenizer(folder: support.appending(path: "tokenizer"))
        self.tokenizer = tokenizer
        return tokenizer.encode(MossSoundEffectPrompt.clean(text), addSpecialTokens: true, maxLength: config.textLength)
    }

    /// umT5's states for a text, padded with zeros to 512 [1, 512, 4096] (bf16).
    public func textStates(_ text: String) throws -> MLXArray {
        if let cached = textCache[text] { return cached }
        let ids = try tokenIds(text)
        var states = try textEncoder()(ids).asType(.bfloat16)
        if ids.count < config.textLength {
            states = concatenated([states, MLXArray.zeros([1, config.textLength - ids.count, states.dim(2)], dtype: states.dtype)], axis: 1)
        }
        eval(states)
        textCache[text] = states
        cacheOrder.append(text)
        if cacheOrder.count > 8 { textCache[cacheOrder.removeFirst()] = nil }
        return states
    }

    public func isCached(_ prompt: String) -> Bool { textCache[prompt] != nil }
    public func encode(_ prompt: String) throws { _ = try textStates(prompt) }

    public func promptsEncoded() {
        if lowRam, residentTextEncoder != nil {
            residentTextEncoder = nil
            Memory.clearCache()
        }
    }

    // MARK: The first frame

    /// A picture as the official pipeline prepares it for a `width` × `height` clip: scaled to cover it (Pillow's
    /// Lanczos, sides rounded half to even as Python's `round`), the middle cut out, x / 127.5 − 1: [H, W, 3] float32.
    static func framePixels(path: String, width: Int, height: Int) throws -> MLXArray {
        guard let image = ImagePixels.load(path) else { throw WanError.unreadableImage(path) }
        var (w, h) = (image.width, image.height)
        var rgb = ImagePixels.crop(ImagePixels.rgbaBytes(image), rgbaWidth: w, left: 0, top: 0, width: w, height: h)
        (rgb, w, h) = LTXReferenceImage.upright(rgb, width: w, height: h, orientation: ImagePixels.orientation(path))
        let scale = max(Double(width) / Double(w), Double(height) / Double(h))
        let (scaledW, scaledH) = (max(width, Int((Double(w) * scale).rounded(.toNearestOrEven))),
                                  max(height, Int((Double(h) * scale).rounded(.toNearestOrEven))))
        let resized = PILResample.resize(rgb, width: w, height: h, toWidth: scaledW, toHeight: scaledH, filter: .lanczos)
        let (left, top) = ((scaledW - width) / 2, (scaledH - height) / 2)
        var cropped = [UInt8]()
        cropped.reserveCapacity(width * height * 3)
        for row in top ..< top + height {
            let start = (row * scaledW + left) * 3
            cropped.append(contentsOf: resized[start ..< start + width * 3])
        }
        return MLXArray(cropped, [height, width, 3]).asType(.float32) / 127.5 - 1
    }

    // MARK: Generation

    public func totalSteps(_ request: FamilyRequest) -> Int { request.steps }
    public func resolvedFrames(_ request: FamilyRequest) throws -> Int? { request.frames ?? WanConfig.defaultFrames }

    public func generate(_ request: FamilyRequest, phase: (GenerationPhase) -> Void, progress: (Int, Int) -> Void,
                         isCancelled: () -> Bool) throws -> GeneratedImage {
        throw WanError.videoOnly
    }

    public static func validate(_ request: FamilyRequest) throws {
        let frames = request.frames ?? WanConfig.defaultFrames
        guard frames >= 5, frames <= 121, (frames - 1) % WanConfig.temporalScale == 0 else { throw WanError.frames(frames) }
        let multiple = WanConfig.spatialScale * 2
        guard request.width % multiple == 0, request.height % multiple == 0, request.width >= 256, request.height >= 256,
              request.width * request.height <= WanConfig.maxArea
        else { throw WanError.size(request.width, request.height) }
        guard request.imagePath != nil else { throw WanError.firstFrameRequired }
        // The MP4 is written at the request's rate: anything but the model's 16 fps would play at the wrong speed.
        if let fps = request.fps, fps != WanConfig.fps { throw WanError.fps(fps) }
        _ = try solver(request)
    }

    /// The request's sampler: UniPC unless it asks for Euler.
    static func solver(_ request: FamilyRequest) throws -> WanScheduler.Solver {
        switch request.sampler?.lowercased() {
        case nil, "", "unipc": .unipc
        case "euler": .euler
        case let other?: throw WanError.sampler(other)
        }
    }

    /// The transformer's conditioning [T, h, w, 20]: the mask of the given frames (the first, and the last with
    /// `lastImagePath`), the first frame spread over 4 so that each latent frame has 4 channels of it, then the VAE's
    /// latents of the clip with every other frame black.
    func conditioning(_ request: FamilyRequest, frames: Int, isCancelled: () -> Bool) throws -> MLXArray {
        let (width, height) = (request.width, request.height)
        let first = try Self.framePixels(path: request.imagePath!, width: width, height: height)
        var parts = [first.expandedDimensions(axis: 0)]
        let last = try request.lastImagePath.map { try Self.framePixels(path: $0, width: width, height: height) }
        let black = frames - 1 - (request.lastImagePath == nil ? 0 : 1)
        parts.append(MLXArray.zeros([black, height, width, 3], dtype: .float32))
        if let last { parts.append(last.expandedDimensions(axis: 0)) }
        let video = concatenated(parts, axis: 0).expandedDimensions(axis: 0)
        let latents = try vae.encode(video, isCancelled: isCancelled)[0]
        let (t, h, w) = (latents.dim(0), latents.dim(1), latents.dim(2))
        // Frame i of the clip is given: 1, else 0; the first repeated 4 times, so 4 + (frames − 1) = 4t values,
        // read 4 per latent frame.
        var given = [Float](repeating: 0, count: frames)
        given[0] = 1
        if request.lastImagePath != nil { given[frames - 1] = 1 }
        let spread = [Float](repeating: given[0], count: WanConfig.temporalScale - 1) + given
        let mask = broadcast(MLXArray(spread, [t, 1, 1, WanConfig.temporalScale]), to: [t, h, w, WanConfig.temporalScale])
        return concatenated([mask, latents], axis: -1)
    }

    public func generateVideo(
        _ request: FamilyRequest,
        phase: (GenerationPhase) -> Void,
        progress: (Int, Int) -> Void,
        isCancelled: () -> Bool,
        audio: (MLXArray?, Int) throws -> Void,
        frames: (MLXArray) throws -> Void
    ) throws -> GeneratedClip {
        try Self.validate(request)
        let frameCount = request.frames ?? WanConfig.defaultFrames
        let guidance = Float(request.guidance)

        phase(.encoding)
        let prompt = try textStates(request.prompt)
        // Without guidance there is no unconditional pass to read a negative prompt.
        var negative: MLXArray?
        if guidance != 1 { negative = try textStates(request.negativePrompt ?? WanConfig.defaultNegativePrompt) }
        promptsEncoded()
        let condition = try conditioning(request, frames: frameCount, isCancelled: isCancelled)
        eval(condition)
        if isCancelled() { throw GenerationError.cancelled }

        // Each expert's own text embedding and cross-attention cache, for the prompt and the negative.
        func caches(_ transformer: WanTransformer) -> (prompt: [(MLXArray, MLXArray)], negative: [(MLXArray, MLXArray)]?) {
            let p = transformer.crossAttentionCache(transformer.embedText(prompt))
            let n = negative.map { transformer.crossAttentionCache(transformer.embedText($0)) }
            for (k, v) in p + (n ?? []) { eval(k, v) }
            return (p, n)
        }
        let highCaches = caches(highNoise)
        let lowCaches = caches(lowNoise)

        let (t, h, w) = (condition.dim(0), condition.dim(1), condition.dim(2))
        let rotary = WanRotary(frames: t, rows: h / config.patch.h, columns: w / config.patch.w, headDim: config.headDim)
        var latents = MLXRandom.normal([t, h, w, WanConfig.latentChannels], key: MLXRandom.key(UInt64(truncatingIfNeeded: request.seed)))
        var scheduler = WanScheduler(steps: request.steps, shift: config.shift, trainTimesteps: config.trainTimesteps,
                                     solver: try Self.solver(request))
        let boundary = Int(config.boundaryRatio * Double(config.trainTimesteps))

        phase(.denoising)
        for (index, timestep) in scheduler.timesteps.enumerated() {
            let high = timestep >= boundary
            let transformer = high ? highNoise : lowNoise
            let text = high ? highCaches : lowCaches
            let time = transformer.timeEmbedding(Double(timestep))
            let input = concatenated([latents, condition], axis: -1)
            var velocity = transformer(input, time: time, text: text.prompt, rotary: rotary)
            if let negativeText = text.negative {
                let unconditional = transformer(input, time: time, text: negativeText, rotary: rotary)
                velocity = unconditional + guidance * (velocity - unconditional)
            }
            latents = scheduler.step(velocity: velocity, sample: latents)
            eval(latents)
            progress(index + 1, request.steps)
            if isCancelled() { throw GenerationError.cancelled }
        }

        phase(.decoding)
        try audio(nil, 48000)
        try vae.decode(latents.expandedDimensions(axis: 0), frames: frames, isCancelled: isCancelled)
        return GeneratedClip(width: request.width, height: request.height, frames: frameCount, fps: WanConfig.fps)
    }
}
