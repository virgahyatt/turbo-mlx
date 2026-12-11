import Foundation

/// Wan 2.2's image-to-video A14B as the diffusers release (`Wan-AI/Wan2.2-I2V-A14B-Diffusers`) describes it and the
/// official `wan/configs/wan_i2v_A14B.py` samples it: two 14B experts of the same shape (`transformer` for the noisy
/// first steps, `transformer_2` for the rest, switching at timestep 900), 40 UniPC steps on a shift-5 schedule,
/// guidance 3.5 for both, 16 fps, clips of 4k + 1 frames (81 by default), at most 1280 × 704 pixels.
public struct WanConfig: Sendable {
    // The transformer (`transformer/config.json`).
    public var dim = 5120
    public var ffnDim = 13824
    public var freqDim = 256
    public var textDim = 4096
    public var inChannels = 36
    public var outChannels = 16
    public var heads = 40
    public var layers = 40
    public var patch = (t: 1, h: 2, w: 2)
    public var eps: Float = 1e-6
    public var ropeMaxLength = 1024

    public var headDim: Int { dim / heads }

    // The pipeline.
    public var textLength = 512
    public var trainTimesteps = 1000
    /// The timestep at and above which the high-noise expert (`transformer`) runs: `boundary_ratio` 0.9 × 1000.
    public var boundaryRatio = 0.9
    public var shift = 5.0
    public static let defaultSteps = 40
    public static let defaultGuidance = 3.5
    public static let fps = 16.0
    public static let defaultFrames = 81
    /// The VAE's compression: 4 frames, 8 × 8 pixels per latent.
    public static let temporalScale = 4
    public static let spatialScale = 8
    public static let latentChannels = 16
    /// `max_area` of the A14B config (720p).
    public static let maxArea = 1280 * 704

    /// `sample_neg_prompt`, the official configs' negative prompt (the diffusers examples use it as well).
    public static let defaultNegativePrompt =
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
        + "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

    public init() {}

    /// The transformer's shape from `transformer/config.json`, the pipeline's boundary from `model_index.json`.
    public static func read(folder: URL) -> WanConfig {
        var config = WanConfig()
        func json(_ name: String) -> [String: Any]? {
            guard let data = try? Data(contentsOf: folder.appending(path: name)) else { return nil }
            return try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        }
        if let t = json("transformer/config.json") {
            if let heads = t["num_attention_heads"] as? Int, let headDim = t["attention_head_dim"] as? Int {
                config.heads = heads
                config.dim = heads * headDim
            }
            if let v = t["ffn_dim"] as? Int { config.ffnDim = v }
            if let v = t["freq_dim"] as? Int { config.freqDim = v }
            if let v = t["text_dim"] as? Int { config.textDim = v }
            if let v = t["in_channels"] as? Int { config.inChannels = v }
            if let v = t["out_channels"] as? Int { config.outChannels = v }
            if let v = t["num_layers"] as? Int { config.layers = v }
            if let v = (t["eps"] as? NSNumber)?.floatValue { config.eps = v }
            if let v = t["rope_max_seq_len"] as? Int { config.ropeMaxLength = v }
            if let p = t["patch_size"] as? [Int], p.count == 3 { config.patch = (p[0], p[1], p[2]) }
        }
        if let index = json("model_index.json"), let ratio = (index["boundary_ratio"] as? NSNumber)?.doubleValue {
            config.boundaryRatio = ratio
        }
        return config
    }
}
