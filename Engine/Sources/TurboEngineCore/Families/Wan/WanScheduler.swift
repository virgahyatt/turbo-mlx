import Foundation
import MLX

/// The official Wan sampler, `FlowUniPCMultistepScheduler` (`wan/utils/fm_solvers_unipc.py`): order-2 UniPC with the
/// bh2 basis on the data prediction x₀ = x − σ·v, the corrector refining each new sample with the model's next output,
/// the order lowered for the last step. Its sigmas: `linspace(σ_max, σ_min, steps + 1)[:-1]` between the unshifted
/// training bounds (999/1000 and 0), shifted once by σ' = sσ / (1 + (s − 1)σ), with 0 appended; the timesteps the
/// model sees are σ'·1000 truncated to integers. Coefficients are worked out in double precision; the latents stay
/// float32. With `euler`, the plain flow-matching Euler step on the same schedule (for few-step distilled LoRAs).
public struct WanScheduler {
    public enum Solver: Sendable { case unipc, euler }

    public let sigmas: [Double]
    public let timesteps: [Int]
    public let solver: Solver

    private let order = 2
    private var stepIndex = 0
    private var lowerOrderCount = 0
    private var thisOrder = 1
    /// The x₀ predictions, newest last (`model_outputs`).
    private var outputs: [MLXArray?]
    private var lastSample: MLXArray?

    public init(steps: Int, shift: Double, trainTimesteps: Int = 1000, solver: Solver = .unipc) {
        self.solver = solver
        let n = Double(trainTimesteps)
        // `alphas = linspace(1, 1/N, N)[::-1]`, σ = 1 − α: σ_max = 1 − 1/N, σ_min = 0.
        let sigmaMax = 1 - 1 / n
        let sigmaMin = 0.0
        var sigmas = (0 ..< steps).map { i -> Double in
            let sigma = sigmaMax + (sigmaMin - sigmaMax) * Double(i) / Double(steps)
            return shift * sigma / (1 + (shift - 1) * sigma)
        }
        // The timesteps from the float64 sigmas; the solver then works with them stored as float32, as the official
        // scheduler keeps them.
        timesteps = sigmas.map { Int($0 * n) }
        sigmas.append(0)
        self.sigmas = sigmas.map { Double(Float($0)) }
        outputs = Array(repeating: nil, count: order)
    }

    /// log((1 − σ)/σ), ±∞ at the ends as torch's log gives them.
    private static func lambda(_ sigma: Double) -> Double {
        if sigma >= 1 { return -.infinity }
        if sigma <= 0 { return .infinity }
        return Foundation.log((1 - sigma) / sigma)
    }

    /// The sample after this step, from the model's velocity at the current one.
    public mutating func step(velocity: MLXArray, sample: MLXArray) -> MLXArray {
        defer { stepIndex += 1 }
        let i = stepIndex
        if solver == .euler {
            return sample + velocity * Float(sigmas[i + 1] - sigmas[i])
        }
        let x0 = sample - velocity * Float(sigmas[i])
        var sample = sample
        // The corrector, once a previous prediction exists.
        if i > 0, let last = lastSample {
            sample = correct(x0: x0, lastSample: last, order: thisOrder)
        }
        outputs.removeFirst()
        outputs.append(x0)
        let steps = sigmas.count - 1
        thisOrder = min(min(order, steps - i), lowerOrderCount + 1)
        lastSample = sample
        let next = predict(sample: sample, order: thisOrder)
        if lowerOrderCount < order { lowerOrderCount += 1 }
        return next
    }

    /// `multistep_uni_p_bh_update` (bh2), from step i to i + 1.
    private func predict(sample: MLXArray, order: Int) -> MLXArray {
        let i = stepIndex
        let (sigmaS0, sigmaT) = (sigmas[i], sigmas[i + 1])
        guard let m0 = outputs.last ?? nil else { return sample }
        if sigmaT == 0 { return m0 }
        let (lambdaS0, lambdaT) = (Self.lambda(sigmaS0), Self.lambda(sigmaT))
        let h = lambdaT - lambdaS0
        let hh = -h
        let alphaT = 1 - sigmaT
        let hPhi1 = Foundation.expm1(hh)
        var x = sample * Float(sigmaT / sigmaS0) - m0 * Float(alphaT * hPhi1)
        if order >= 2, i >= 1, let m1 = outputs[outputs.count - 2] {
            let rk = (Self.lambda(sigmas[i - 1]) - lambdaS0) / h
            if rk.isFinite {
                // Order 2: ρ = ½ analytically.
                let d1 = (m1 - m0) / Float(rk)
                x = x - d1 * Float(alphaT * hPhi1 * 0.5)
            }
        }
        return x
    }

    /// `multistep_uni_c_bh_update` (bh2): the sample at step i corrected with the new prediction `x0`.
    private func correct(x0: MLXArray, lastSample: MLXArray, order: Int) -> MLXArray {
        let i = stepIndex
        let (sigmaS0, sigmaT) = (sigmas[i - 1], sigmas[i])
        guard let m0 = outputs[outputs.count - 1] else { return lastSample }
        let (lambdaS0, lambdaT) = (Self.lambda(sigmaS0), Self.lambda(sigmaT))
        let h = lambdaT - lambdaS0
        let hh = -h
        let alphaT = 1 - sigmaT
        let hPhi1 = Foundation.expm1(hh)
        let base = lastSample * Float(sigmaT / sigmaS0) - m0 * Float(alphaT * hPhi1)
        let d1T = x0 - m0

        var rks: [Double] = []
        var d1s: [MLXArray] = []
        if order >= 2, i >= 2, let m1 = outputs[outputs.count - 2] {
            let rk = (Self.lambda(sigmas[i - 2]) - lambdaS0) / h
            if rk.isFinite {
                rks.append(rk)
                d1s.append((m1 - m0) / Float(rk))
            }
        }
        rks.append(1)
        // ρ_c solves R ρ = b with R's rows rkᵏ⁻¹ and b_k = h_phi_k · k! / B(h).
        let rhos: [Double]
        if rks.count == 1 {
            rhos = [0.5]
        } else {
            var hPhiK = hPhi1 / hh - 1
            var factorial = 1.0
            var rows: [[Double]] = []
            var b: [Double] = []
            for k in 1 ... rks.count {
                rows.append(rks.map { pow($0, Double(k - 1)) })
                b.append(hPhiK * factorial / hPhi1)
                factorial *= Double(k + 1)
                hPhiK = hPhiK / hh - 1 / factorial
            }
            rhos = Self.solve(rows, b)
        }
        var correction = d1T * Float(rhos[rhos.count - 1])
        for (k, d) in d1s.enumerated() { correction = correction + d * Float(rhos[k]) }
        return base - correction * Float(alphaT * hPhi1)
    }

    /// `torch.linalg.solve` for the tiny (≤ 3) systems the corrector sets up: Gaussian elimination with partial pivoting.
    static func solve(_ a: [[Double]], _ b: [Double]) -> [Double] {
        var m = a
        var y = b
        let n = y.count
        for column in 0 ..< n {
            let pivot = (column ..< n).max { abs(m[$0][column]) < abs(m[$1][column]) } ?? column
            m.swapAt(column, pivot)
            y.swapAt(column, pivot)
            for row in (column + 1) ..< n {
                let factor = m[row][column] / m[column][column]
                for k in column ..< n { m[row][k] -= factor * m[column][k] }
                y[row] -= factor * y[column]
            }
        }
        var x = [Double](repeating: 0, count: n)
        for row in stride(from: n - 1, through: 0, by: -1) {
            var sum = y[row]
            for k in (row + 1) ..< n { sum -= m[row][k] * x[k] }
            x[row] = sum / m[row][row]
        }
        return x
    }
}
