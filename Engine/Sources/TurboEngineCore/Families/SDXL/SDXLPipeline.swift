import Foundation
import MLX
import MLXNN

/// Stable Diffusion XL checkpoints in diffusers' layout (Illustrious, Pony, NoobAI and their
/// fine-tunes): the two CLIP encoders, the UNet and the VAE, sampled as diffusers'
/// `StableDiffusionXLPipeline` samples them with the checkpoint's Euler scheduler. Prompts longer
/// than CLIP's 75 tokens are read in windows of 75, as A1111 and ComfyUI read them, where diffusers
/// would truncate. LoRAs go on the UNet and both encoders (`SDXLLoRANames` reads their spellings).
public final class SDXLModel: PreviewingFamilyModel, LoRAAdaptable {
    public let modelPath: URL
    public let unet: SDXLUNet
    public let textEncoder: CLIPTextEncoder
    public let textEncoder2: CLIPTextEncoder
    public let vae: SDXLVAE
    public let scheduleConfig: SDXLSchedule.Config
    public var bits: Int? { nil }
    /// Save memory: decode in tiles. Everything else is small enough to stay resident.
    public var lowRam = false
    public private(set) var tokenizer: CLIPTokenizer?
    public private(set) var tokenizer2: CLIPTokenizer?

    /// A prompt's conditioning: `context` [1, 77·windows, 2048] and `pooled` [1, 1280], float32.
    public struct Conditioning {
        public let context: MLXArray
        public let pooled: MLXArray

        public init(context: MLXArray, pooled: MLXArray) {
            self.context = context
            self.pooled = pooled
        }
    }

    private var promptCache: [String: Conditioning] = [:]
    /// The empty prompt's window, which pads the shorter of a prompt and its negative.
    private var emptyWindow: MLXArray?
    /// The LoRAs the cached conditionings were encoded with: a LoRA on the encoders changes them.
    private var promptCacheLoRAs: [LoRASpec] = []

    public let loras: LoRAAdapters
    /// The UNet and the encoders under one root; always loaded.
    private let loraTarget: SDXLLoRATarget
    public var adaptedModule: Module? { loraTarget }

    /// `unetPrecision`: float16 (diffusers' own for SDXL, and twice as fast) or float32.
    public init(modelPath: URL, loadTokenizer: Bool = true, unetPrecision: DType = .float16) throws {
        self.modelPath = modelPath
        unet = SDXLUNet(config: try SDXLUNetConfig.read(modelPath.appending(path: "unet/config.json")), dtype: unetPrecision)
        textEncoder = CLIPTextEncoder(config: try CLIPTextConfig.read(modelPath.appending(path: "text_encoder/config.json"), projected: false))
        textEncoder2 = CLIPTextEncoder(config: try CLIPTextConfig.read(modelPath.appending(path: "text_encoder_2/config.json"), projected: true))
        vae = try SDXLVAE.read(modelPath.appending(path: "vae/config.json"))
        scheduleConfig = SDXLSchedule.Config.read(modelPath.appending(path: "scheduler/scheduler_config.json"))
        // In the layers' precision: a float32 file would otherwise turn the float16 UNet's activations to float32.
        loras = LoRAAdapters(table: .sdxl, aliases: SDXLLoRANames.aliases(config: unet.config), matchesLayerPrecision: true)
        loraTarget = SDXLLoRATarget(unet: unet, textEncoder: textEncoder, textEncoder2: textEncoder2)

        var checkpoint = Checkpoint(root: modelPath)
        try WeightLoading.apply(SDXLUNet.keys(try checkpoint.loadComponent("unet"), dtype: unetPrecision), to: unet)
        try WeightLoading.apply(CLIPTextEncoder.prepared(try checkpoint.loadComponent("text_encoder")), to: textEncoder)
        try WeightLoading.apply(CLIPTextEncoder.prepared(try checkpoint.loadComponent("text_encoder_2")), to: textEncoder2)
        try WeightLoading.apply(SDXLVAE.keys(try checkpoint.loadComponent("vae")), to: vae)
        if loadTokenizer {
            tokenizer = try CLIPTokenizer(folder: modelPath.appending(path: "tokenizer"))
            tokenizer2 = try CLIPTokenizer(folder: modelPath.appending(path: "tokenizer_2"))
        }
    }

    public func isCached(_ prompt: String) -> Bool {
        forgetPromptsIfLoRAsChanged()
        return promptCache[prompt] != nil
    }

    private func forgetPromptsIfLoRAsChanged() {
        guard loras.specs != promptCacheLoRAs else { return }
        promptCache = [:]
        emptyWindow = nil
        promptCacheLoRAs = loras.specs
    }

    public func encode(_ prompt: String) throws { _ = try conditioning(prompt) }

    public func promptsEncoded() {}

    enum PromptError: LocalizedError {
        case noTokenizer(URL)
        var errorDescription: String? {
            switch self { case .noTokenizer(let url): "No CLIP tokenizer was loaded for \(url.path)." }
        }
    }

    /// A prompt's conditioning (once; later calls read the cache).
    @discardableResult
    public func conditioning(_ prompt: String) throws -> Conditioning {
        forgetPromptsIfLoRAsChanged()
        if let cached = promptCache[prompt] { return cached }
        let result = try uncachedConditioning(prompt)
        promptCache[prompt] = result
        return result
    }

    /// A prompt's conditioning, encoded now and not kept (training: each shuffled caption is new).
    public func uncachedConditioning(_ prompt: String) throws -> Conditioning {
        guard let tokenizer, let tokenizer2 else { throw PromptError.noTokenizer(modelPath) }
        let windows1 = tokenizer.windows(prompt)
        let windows2 = tokenizer2.windows(prompt)
        var contexts: [MLXArray] = []
        var pooled: MLXArray?
        for (ids1, ids2) in zip(windows1, windows2) {
            let (context, windowPooled) = encode(ids: ids1, ids2: ids2)
            contexts.append(context)
            if pooled == nil { pooled = windowPooled }
        }
        let result = Conditioning(context: concatenated(contexts, axis: 1), pooled: pooled!)
        eval(result.context, result.pooled)
        return result
    }

    /// One window of each tokenizer's ids (77 each) → its context [1, 77, 2048] (the encoders'
    /// second-to-last states side by side) and the second encoder's projected pooled state [1, 1280].
    public func encode(ids: [Int], ids2: [Int]) -> (MLXArray, MLXArray) {
        let first = textEncoder(MLXArray(ids.map { Int32($0) }, [1, ids.count]), pooled: false)
        let second = textEncoder2(MLXArray(ids2.map { Int32($0) }, [1, ids2.count]), pooled: true)
        return (concatenated([first.hidden, second.hidden], axis: -1), second.pooled!)
    }

    /// The empty prompt's window, for padding a shorter conditioning to the longer one's windows.
    private func emptyContext() throws -> MLXArray {
        forgetPromptsIfLoRAsChanged()
        if let emptyWindow { return emptyWindow }
        guard let tokenizer, let tokenizer2 else { throw PromptError.noTokenizer(modelPath) }
        let (context, _) = encode(ids: tokenizer.window([]), ids2: tokenizer2.window([]))
        eval(context)
        emptyWindow = context
        return context
    }

    /// `context` with empty windows appended up to `length` tokens.
    private func padded(_ context: MLXArray, to length: Int) throws -> MLXArray {
        guard context.shape[1] < length else { return context }
        let empty = try emptyContext()
        let extra = (length - context.shape[1]) / CLIPTokenizer.maxLength
        return concatenated([context] + Array(repeating: empty, count: extra), axis: 1)
    }

    // MARK: Sampling

    /// The initial noise for a size and seed, before it is scaled: [1, H/8, W/8, 4] float32.
    public static func initialNoise(width: Int, height: Int, seed: Int) -> MLXArray {
        MLXRandom.normal([1, height / 8, width / 8, SDXLVAE.latentChannels], key: MLXRandom.key(UInt64(seed)))
    }

    /// SDXL's micro-conditioning: original size, crop corner, target size (all the image's).
    static func timeIds(width: Int, height: Int, batch: Int) -> MLXArray {
        let row: [Float] = [Float(height), Float(width), 0, 0, Float(height), Float(width)]
        return MLXArray(Array(repeating: row, count: batch).flatMap { $0 }, [batch, 6])
    }

    /// The guided noise prediction at one step: the UNet over the unconditional and conditional
    /// inputs in one batch when guidance runs, then `uncond + g · (cond − uncond)`.
    public func predict(latents: MLXArray, index: Int, schedule: SDXLSchedule, positive: Conditioning,
                        negative: Conditioning?, guidance: Float, width: Int, height: Int) -> MLXArray {
        let input = schedule.scaled(latents, index: index)
        let t = schedule.timesteps[index]
        guard let negative else {
            return unet(input, timestep: MLXArray([t]), context: positive.context, textEmbeds: positive.pooled,
                        timeIds: Self.timeIds(width: width, height: height, batch: 1))
        }
        let both = unet(
            concatenated([input, input], axis: 0), timestep: MLXArray([t, t]),
            context: concatenated([negative.context, positive.context], axis: 0),
            textEmbeds: concatenated([negative.pooled, positive.pooled], axis: 0),
            timeIds: Self.timeIds(width: width, height: height, batch: 2)
        )
        let uncond = both[0 ..< 1], cond = both[1 ..< 2]
        return uncond + guidance * (cond - uncond)
    }

    public func generate(
        _ request: FamilyRequest,
        phase: (GenerationPhase) -> Void,
        progress: (Int, Int) -> Void,
        preview: (Preview) -> Void,
        isCancelled: () -> Bool
    ) throws -> GeneratedImage {
        let width = 32 * (request.width / 32)
        let height = 32 * (request.height / 32)
        guard width >= 64, height >= 64 else { throw GenerationError.sizeTooSmall }

        phase(.encoding)
        var positive = try conditioning(request.prompt)
        var negative: Conditioning?
        if request.guidance > 1 {
            let given = try request.negativePrompt.flatMap { $0.isEmpty ? nil : $0 }.map { try conditioning($0) }
            // The two conditionings share a batch, so they need the same number of windows.
            let length = max(positive.context.shape[1], given?.context.shape[1] ?? 0)
            positive = Conditioning(context: try padded(positive.context, to: length), pooled: positive.pooled)
            if let given {
                negative = Conditioning(context: try padded(given.context, to: length), pooled: given.pooled)
            } else {
                // force_zeros_for_empty_prompt: an absent negative prompt is all zeros.
                negative = Conditioning(context: MLXArray.zeros([1, length, positive.context.shape[2]]),
                                        pooled: MLXArray.zeros(positive.pooled.shape))
            }
        }
        if isCancelled() { throw GenerationError.cancelled }

        phase(.denoising)
        let schedule = SDXLSchedule(steps: request.steps, config: scheduleConfig)
        var latents = Self.initialNoise(width: width, height: height, seed: request.seed) * schedule.initNoiseSigma
        let noiseKeys = MLXRandom.split(key: MLXRandom.key(UInt64(request.seed) &+ 0x5D58_4C), into: max(request.steps, 1))
        for i in 0 ..< request.steps {
            let epsilon = predict(latents: latents, index: i, schedule: schedule, positive: positive, negative: negative,
                                  guidance: Float(request.guidance), width: width, height: height)
            let glimpse = LatentPreview.shows(step: i + 1, of: request.steps) ? latents - schedule.sigmas[i] * epsilon : nil
            latents = schedule.step(latents, epsilon: epsilon, index: i) {
                MLXRandom.normal(latents.shape, key: noiseKeys[i])
            }
            eval(latents)
            progress(i + 1, request.steps)
            if let glimpse { preview(Preview(pixels: previewPixels(latents: glimpse), step: i + 1)) }
            if isCancelled() { throw GenerationError.cancelled }
        }

        phase(.decoding)
        let pixels = try decode(latents: latents, isCancelled: isCancelled)
        eval(pixels)
        return GeneratedImage(pixels: pixels)
    }

    func previewPixels(latents: MLXArray) -> MLXArray {
        let factor = LatentPreview.factor(height: latents.shape[1], width: latents.shape[2], scale: SDXLVAE.spatialScale)
        return Pixels.toPixels(vae.decode(LatentPreview.pooled(latents, factor: factor)))
    }

    /// [1, h, w, 4] latents → [H, W, 3] uint8 pixels; in tiles with Save memory on.
    public func decode(latents: MLXArray, isCancelled: () -> Bool = { false }) throws -> MLXArray {
        let decoded = lowRam
            ? try VAETiling.decode(latents, spatialScale: SDXLVAE.spatialScale, decode: { vae.decode($0) }, isCancelled: isCancelled)
            : vae.decode(latents)
        return Pixels.toPixels(decoded)
    }
}
