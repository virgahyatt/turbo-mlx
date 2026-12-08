import Foundation
import MLX

/// diffusers' `EulerAncestralDiscreteScheduler` (and `EulerDiscreteScheduler`, the same without the
/// fresh noise) for ε-prediction checkpoints: the scaled-linear betas over 1000 training steps, the
/// inference timesteps spaced as the checkpoint's `scheduler_config.json` asks, σ read off the
/// cumulative alphas at each.
public struct SDXLSchedule: Equatable, Sendable {
    public struct Config: Equatable, Sendable {
        public var betaStart = 0.00085
        public var betaEnd = 0.012
        public var trainSteps = 1000
        /// "leading", "linspace" or "trailing".
        public var spacing = "leading"
        public var stepsOffset = 1
        public var ancestral = true

        public init() {}

        public static func read(_ url: URL) -> Config {
            var config = Config()
            guard let data = try? Data(contentsOf: url),
                  let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return config }
            config.betaStart = (json["beta_start"] as? NSNumber)?.doubleValue ?? config.betaStart
            config.betaEnd = (json["beta_end"] as? NSNumber)?.doubleValue ?? config.betaEnd
            config.trainSteps = (json["num_train_timesteps"] as? NSNumber)?.intValue ?? config.trainSteps
            config.spacing = json["timestep_spacing"] as? String ?? config.spacing
            config.stepsOffset = (json["steps_offset"] as? NSNumber)?.intValue ?? config.stepsOffset
            config.ancestral = (json["_class_name"] as? String ?? "EulerAncestralDiscreteScheduler").contains("Ancestral")
            return config
        }
    }

    public let config: Config
    /// The UNet's timestep at each step.
    public let timesteps: [Float]
    /// σ at each step, then 0.
    public let sigmas: [Float]

    public init(steps: Int, config: Config) {
        self.config = config
        let train = config.trainSteps
        // torch.linspace(√β₀, √β₁, 1000, float32) ** 2, then the cumulative product in float32.
        var alphasCumprod = [Float](repeating: 0, count: train)
        var product: Float = 1
        let start = Float(config.betaStart.squareRoot()), end = Float(config.betaEnd.squareRoot())
        for i in 0 ..< train {
            let root = train > 1 ? start + (end - start) * Float(i) / Float(train - 1) : start
            product *= 1 - root * root
            alphasCumprod[i] = product
        }
        let trainSigmas = alphasCumprod.map { Double(((1 - $0) / $0).squareRoot()) }

        var times: [Double]
        switch config.spacing {
        case "linspace":
            times = (0 ..< steps).map { steps > 1 ? Double(train - 1) * Double($0) / Double(steps - 1) : 0 }.reversed()
        case "trailing":
            let ratio = Double(train) / Double(steps)
            times = stride(from: Double(train), to: 0, by: -ratio).map { ($0.rounded(.toNearestOrEven)) - 1 }
        default:  // leading
            let ratio = train / steps
            times = (0 ..< steps).map { Double($0 * ratio) + Double(config.stepsOffset) }.reversed()
        }
        // np.interp over the integer grid.
        func sigma(at t: Double) -> Double {
            let clamped = min(max(t, 0), Double(train - 1))
            let low = Int(clamped.rounded(.down)), high = min(low + 1, train - 1)
            let fraction = clamped - Double(low)
            return trainSigmas[low] * (1 - fraction) + trainSigmas[high] * fraction
        }
        timesteps = times.map { Float($0) }
        sigmas = times.map { Float(sigma(at: $0)) } + [0]
    }

    /// What the initial noise is scaled by: σ_max, or √(σ_max² + 1) with leading spacing.
    public var initNoiseSigma: Float {
        let top = sigmas[0]
        return config.spacing == "linspace" || config.spacing == "trailing" ? top : (top * top + 1).squareRoot()
    }

    /// The UNet's input at step `index`: x / √(σ² + 1).
    public func scaled(_ latents: MLXArray, index: Int) -> MLXArray {
        let sigma = sigmas[index]
        return latents / (sigma * sigma + 1).squareRoot()
    }

    /// One step from the predicted noise. Ancestral steps go down to σ_down and add `noise`
    /// (standard normal) times σ_up; plain Euler goes to the next σ.
    public func step(_ latents: MLXArray, epsilon: MLXArray, index: Int, noise: () -> MLXArray) -> MLXArray {
        let from = sigmas[index], to = sigmas[index + 1]
        guard config.ancestral, to > 0 else {
            return latents + epsilon * (to - from)
        }
        let up = (to * to * (from * from - to * to) / (from * from)).squareRoot()
        let down = (to * to - up * up).squareRoot()
        return latents + epsilon * (down - from) + noise() * up
    }
}
