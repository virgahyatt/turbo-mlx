import CoreGraphics
import Foundation
import ImageIO
import MLX
import MLXNN
import MLXOptimizers

/// What a LoRA training job is given (`params.train`), beside `steps`, `seed` and `output`.
public struct TrainParams: Decodable {
    public struct Picture: Decodable {
        public let path: String
        /// Comma-separated tags (or a sentence); the trigger word first.
        public let caption: String
    }

    public let images: [Picture]
    /// The LoRA's rank (16) and alpha (rank / 2): the update is scaled by alpha / rank.
    public let rank: Int?
    public let alpha: Double?
    public let learningRate: Double?
    /// The side of a square of the training area (1024): each picture is cropped to the bucket of about that
    /// many pixels closest to its own shape.
    public let resolution: Int?
    public let trigger: String?
    /// Shuffle a caption's tags at each step, keeping the first `keepTokens` (1) in place, as Kohya's
    /// `shuffle_caption` / `keep_tokens` do.
    public let shuffleTags: Bool?
    public let keepTokens: Int?
    /// Min-SNR weighting of the loss (γ = 5; 0: plain MSE).
    public let minSnrGamma: Double?
    public let warmupSteps: Int?
    /// The name recorded in the file's metadata.
    public let name: String?
    /// The checkpoint's name, recorded too.
    public let baseModel: String?
}

/// Trains a LoRA on SDXL's UNet (the transformers' linear layers: attention, feed-forward, projections; 722 of
/// them in SDXL, the layers Kohya's `networks.lora` trains by default) and writes it in Kohya's format.
///
/// The pictures are encoded once by the VAE's encoder (float32), each cropped to its aspect bucket; the UNet
/// runs in bfloat16 with the LoRA's matrices in float32; the text encoders are frozen and encode each step's
/// (shuffled) caption. The loss is ε-prediction's MSE at a uniform timestep, weighted by min-SNR; AdamW with
/// bias correction, a linear warmup and a cosine decay to a tenth of the learning rate.
public enum SDXLLoRATrainer {
    public struct Result {
        public let layers: Int
        public let steps: Int
        public let loss: Float
    }

    public enum TrainError: LocalizedError {
        case noPictures
        case unreadable(String)

        public var errorDescription: String? {
            switch self {
            case .noPictures: "Training needs at least one picture."
            case .unreadable(let path): "Could not read the picture \(URL(fileURLWithPath: path).lastPathComponent)."
            }
        }
    }

    struct Sample {
        let latents: MLXArray
        let caption: String
        let timeIds: MLXArray
    }

    public static func train(
        modelPath: URL, params: GenerationParams, train: TrainParams,
        phase: (String, Int?) -> Void,
        progress: (Int, Int, Float?) -> Void,
        log: (String) -> Void,
        isCancelled: () -> Bool
    ) throws -> Result {
        guard !train.images.isEmpty else { throw TrainError.noPictures }
        let resolution = max(512, min(2048, train.resolution ?? 1024))
        let rank = max(1, min(128, train.rank ?? 16))
        let alpha = Float(train.alpha ?? Double(rank) / 2)
        let learningRate = Float(train.learningRate ?? 1e-4)
        let steps = max(1, params.steps)
        let gamma = Float(train.minSnrGamma ?? 5)
        let warmup = min(train.warmupSteps ?? max(1, steps / 20), steps / 2)
        var rng = SplitMix64(seed: UInt64(truncatingIfNeeded: params.seed))

        // 1. The pictures, in their buckets, as latents.
        phase("preparing", train.images.count)
        var samples: [Sample] = []
        do {
            let encoder = try SDXLVAEEncoder.load(modelPath: modelPath)
            for (i, picture) in train.images.enumerated() {
                let (pixels, timeIds) = try prepared(picture.path, resolution: resolution)
                let latents = encoder.encode(pixels)
                eval(latents)
                samples.append(Sample(latents: latents, caption: picture.caption, timeIds: timeIds))
                progress(i + 1, train.images.count, nil)
                if isCancelled() { throw GenerationError.cancelled }
            }
        }
        Memory.clearCache()
        let shapes = Dictionary(grouping: samples, by: { "\($0.latents.shape[2] * 8)×\($0.latents.shape[1] * 8)" }).mapValues(\.count)
        log("[turbo] training on \(samples.count) pictures, buckets " + shapes.map { "\($0.key) ×\($0.value)" }.sorted().joined(separator: ", "))

        // 2. The model, with the LoRA on the UNet.
        phase("loading", nil)
        let model = try SDXLModel(modelPath: modelPath, unetPrecision: .bfloat16)
        let unet = model.unet
        let (layers, _) = try TrainableLoRA.inject(into: unet, rank: rank, alpha: alpha, seed: rng.next()) { path in
            path.contains(".attentions.")
        }
        let trainable = layers.count * rank * 2
        log("[turbo] LoRA of rank \(rank) (alpha \(alpha)) on \(layers.count) layers, \(trainable) rows of parameters; "
            + "\(steps) steps at learning rate \(learningRate)")

        let schedule = trainingSchedule(SDXLSchedule.Config.read(modelPath.appending(path: "scheduler/scheduler_config.json")))
        let optimizer = AdamW(learningRate: learningRate, betas: (0.9, 0.999), eps: 1e-8, weightDecay: 0.01, biasCorrection: true)
        let step = valueAndGrad(model: unet) { unet, arrays in
            let prediction = unet(arrays[0], timestep: arrays[1], context: arrays[2], textEmbeds: arrays[3], timeIds: arrays[4])
            return [square(prediction - arrays[5]).mean() * arrays[6]]
        }

        // 3. Steps: the pictures in a new order each epoch.
        phase("training", steps)
        var order: [Int] = []
        var smoothed: Float?
        var tagCounts: [String: Int] = [:]
        for sample in samples {
            for tag in tags(sample.caption) { tagCounts[tag, default: 0] += 1 }
        }
        let keep = train.keepTokens ?? 1
        let shuffle = train.shuffleTags ?? true
        for index in 0 ..< steps {
            if order.isEmpty { order = Array(samples.indices).shuffled(using: &rng) }
            let sample = samples[order.removeLast()]
            let caption = shuffle ? shuffled(sample.caption, keep: keep, rng: &rng) : sample.caption
            let condition = shuffle ? try model.uncachedConditioning(caption) : try model.conditioning(caption)

            let t = Int(rng.next() % UInt64(schedule.count))
            let alphaBar = schedule[t]
            let noise = MLXRandom.normal(sample.latents.shape, key: MLXRandom.key(rng.next()))
            let noisy = alphaBar.squareRoot() * sample.latents + (1 - alphaBar).squareRoot() * noise
            let snr = alphaBar / (1 - alphaBar)
            let weight = gamma > 0 ? min(snr, gamma) / snr : 1

            optimizer.learningRate = rate(index, steps: steps, warmup: warmup, peak: learningRate)
            let (values, grads) = step(unet, [
                noisy.asType(.bfloat16), MLXArray([Float(t)]), condition.context, condition.pooled, sample.timeIds,
                noise, MLXArray(weight),
            ])
            optimizer.update(model: unet, gradients: grads)
            eval(unet, optimizer, values[0])
            let loss = values[0].item(Float.self) / weight
            smoothed = smoothed.map { 0.95 * $0 + 0.05 * loss } ?? loss
            progress(index + 1, steps, smoothed)
            if (index + 1) % 50 == 0 || index == 0 {
                log(String(format: "[turbo] step %d/%d loss %.4f (smoothed %.4f) lr %.2e", index + 1, steps, loss, smoothed ?? loss,
                           optimizer.learningRate))
            }
            if isCancelled() { throw GenerationError.cancelled }
        }

        // 4. The file, in Kohya's names, with Kohya's metadata.
        phase("saving", nil)
        let arrays = TrainableLoRA.kohyaArrays(layers, alpha: alpha) { path in
            let diffusers = SDXLLoRANames.diffusersName(path)
            let ldm = SDXLLoRANames.ldmName(diffusers, config: unet.config) ?? diffusers
            return "lora_unet_" + LoRAMapping.underscoredForm(ldm)
        }
        let name = train.name ?? URL(fileURLWithPath: params.output).deletingPathExtension().lastPathComponent
        var metadata: [String: String] = [
            "ss_base_model_version": "sdxl_base_v1-0",
            "modelspec.architecture": "stable-diffusion-xl-v1-base/lora",
            "modelspec.sai_model_spec": "1.0.0",
            "modelspec.implementation": "https://github.com/Stability-AI/generative-models",
            "modelspec.title": name,
            "modelspec.date": ISO8601DateFormatter().string(from: Date()),
            "ss_output_name": name,
            "ss_network_module": "networks.lora",
            "ss_network_dim": String(rank),
            "ss_network_alpha": String(alpha),
            "ss_learning_rate": String(learningRate),
            "ss_max_train_steps": String(steps),
            "ss_num_train_images": String(samples.count),
            "ss_resolution": "(\(resolution), \(resolution))",
            "ss_seed": String(params.seed),
            "ss_min_snr_gamma": String(gamma),
            "ss_training_comment": "trained with turbo-engine \(Engine.version)",
        ]
        if let base = train.baseModel { metadata["ss_sd_model_name"] = base }
        if let trigger = train.trigger, !trigger.isEmpty { metadata["modelspec.trigger_phrase"] = trigger }
        if let data = try? JSONSerialization.data(withJSONObject: ["images": tagCounts]),
           let text = String(data: data, encoding: .utf8) {
            metadata["ss_tag_frequency"] = text
        }
        let output = URL(fileURLWithPath: params.output)
        let partial = output.deletingLastPathComponent().appending(path: ".\(output.lastPathComponent).partial.safetensors")
        try save(arrays: arrays, metadata: metadata, url: partial)
        _ = try? FileManager.default.removeItem(at: output)
        try FileManager.default.moveItem(at: partial, to: output)
        return Result(layers: layers.count, steps: steps, loss: smoothed ?? 0)
    }

    // MARK: Pictures

    /// The bucket for a picture of `width` × `height`: sides multiples of 64, about `resolution`² pixels,
    /// aspect at most 2:1, the shape nearest the picture's.
    static func bucket(width: Int, height: Int, resolution: Int) -> (width: Int, height: Int) {
        let area = Double(resolution * resolution)
        var best = (resolution, resolution)
        var bestScore = Double.infinity
        let aspect = log(Double(width) / Double(height))
        for w in stride(from: 256, through: resolution * 2, by: 64) {
            let h = Int(area / Double(w) / 64) * 64
            guard h >= 256, Double(max(w, h)) / Double(min(w, h)) <= 2 else { continue }
            let score = abs(log(Double(w) / Double(h)) - aspect)
            if score < bestScore - 1e-9 { (best, bestScore) = ((w, h), score) }
        }
        return best
    }

    /// The picture at `path` (EXIF orientation applied, transparency over white) scaled to cover its bucket
    /// and centre-cropped: [1, H, W, 3] in [-1, 1]; and SDXL's size conditioning for it (original size, crop
    /// corner, target size), as Kohya computes it.
    static func prepared(_ path: String, resolution: Int) throws -> (MLXArray, MLXArray) {
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, [
                  kCGImageSourceCreateThumbnailFromImageAlways: true,
                  kCGImageSourceCreateThumbnailWithTransform: true,
                  kCGImageSourceThumbnailMaxPixelSize: 8192,
              ] as CFDictionary)
        else { throw TrainError.unreadable(path) }
        let (width, height) = (image.width, image.height)
        let target = bucket(width: width, height: height, resolution: resolution)
        let scale = max(Double(target.width) / Double(width), Double(target.height) / Double(height))
        let scaledWidth = max(target.width, Int((Double(width) * scale).rounded()))
        let scaledHeight = max(target.height, Int((Double(height) * scale).rounded()))
        let rgba = ImagePixels.resize(ImagePixels.rgbaBytes(image), width: width, height: height,
                                      toWidth: scaledWidth, toHeight: scaledHeight)
        let left = (scaledWidth - target.width) / 2, top = (scaledHeight - target.height) / 2
        let rgb = ImagePixels.crop(rgba, rgbaWidth: scaledWidth, left: left, top: top, width: target.width, height: target.height)
        let pixels = MLXArray(rgb, [1, target.height, target.width, 3]).asType(.float32) / 127.5 - 1
        let timeIds = MLXArray([Float(height), Float(width), Float(top), Float(left), Float(target.height), Float(target.width)], [1, 6])
        return (pixels, timeIds)
    }

    // MARK: Captions

    static func tags(_ caption: String) -> [String] {
        caption.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
    }

    /// The caption's tags after the first `keep` in a random order.
    static func shuffled(_ caption: String, keep: Int, rng: inout SplitMix64) -> String {
        let all = tags(caption)
        guard all.count > keep + 1 else { return all.joined(separator: ", ") }
        return (Array(all.prefix(keep)) + Array(all.dropFirst(keep)).shuffled(using: &rng)).joined(separator: ", ")
    }

    // MARK: Schedules

    /// ᾱ at each of the training timesteps (scaled-linear betas, as the sampler's).
    static func trainingSchedule(_ config: SDXLSchedule.Config) -> [Float] {
        let train = config.trainSteps
        var alphasCumprod = [Float](repeating: 0, count: train)
        var product: Float = 1
        let start = Float(config.betaStart.squareRoot()), end = Float(config.betaEnd.squareRoot())
        for i in 0 ..< train {
            let root = train > 1 ? start + (end - start) * Float(i) / Float(train - 1) : start
            product *= 1 - root * root
            alphasCumprod[i] = product
        }
        return alphasCumprod
    }

    /// The learning rate at a step: linear warmup, then a cosine down to a tenth of `peak`.
    static func rate(_ step: Int, steps: Int, warmup: Int, peak: Float) -> Float {
        if step < warmup { return peak * Float(step + 1) / Float(warmup) }
        let progress = Float(step - warmup) / Float(max(1, steps - warmup))
        return peak * (0.1 + 0.9 * 0.5 * (1 + cos(Float.pi * progress)))
    }
}

/// A small seeded generator, so a training run is repeatable from its seed.
struct SplitMix64: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}
