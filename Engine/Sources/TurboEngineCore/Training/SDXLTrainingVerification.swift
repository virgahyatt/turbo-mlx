import Foundation
import MLX
import MLXNN

extension SDXLLoRATrainer {
    /// For `turbo-engine verify`: one training step's loss and gradients, computed as `train` computes them, with
    /// a LoRA of `rank` / `alpha` on the same layers whose matrices are set from `lora` (PEFT's names and layout:
    /// `<diffusers path>.lora_A.weight` [rank, in], `.lora_B.weight` [out, rank]). Returns the loss and, by
    /// diffusers path, the gradients in PEFT's layout. The UNet is given its layers back afterwards.
    public static func verificationStep(
        model: SDXLModel, lora: [String: MLXArray], rank: Int, alpha: Float, latents: MLXArray, noise: MLXArray,
        timestep: Int, gamma: Float, context: MLXArray, pooled: MLXArray, timeIds: MLXArray
    ) throws -> (loss: MLXArray, gradA: [String: MLXArray], gradB: [String: MLXArray], layers: Int) {
        let unet = model.unet
        let (layers, originals) = try TrainableLoRA.inject(into: unet, rank: rank, alpha: alpha, seed: 0) { $0.contains(".attentions.") }
        defer { try? TrainableLoRA.remove(from: unet, originals: originals) }
        var names: [String: String] = [:]
        for (path, layer) in layers {
            let name = SDXLLoRANames.diffusersName(path)
            names[path] = name
            if let a = lora["\(name).lora_A.weight"], let b = lora["\(name).lora_B.weight"] {
                layer.update(parameters: ModuleParameters.unflattened(["lora_down": a.T, "lora_up": b.T]))
            }
        }
        let alphaBar = trainingSchedule(SDXLSchedule.Config())[timestep]
        let noisy = alphaBar.squareRoot() * latents + (1 - alphaBar).squareRoot() * noise
        let snr = alphaBar / (1 - alphaBar)
        let weight = gamma > 0 ? min(snr, gamma) / snr : 1
        let step = valueAndGrad(model: unet) { unet, arrays in
            let prediction = unet(arrays[0], timestep: arrays[1], context: arrays[2], textEmbeds: arrays[3], timeIds: arrays[4])
            return [square(prediction - arrays[5]).mean() * arrays[6]]
        }
        let (values, grads) = step(unet, [noisy.asType(unet.dtype), MLXArray([Float(timestep)]), context, pooled, timeIds, noise,
                                          MLXArray(weight)])
        var gradA: [String: MLXArray] = [:], gradB: [String: MLXArray] = [:]
        for (key, value) in grads.flattened() {
            if key.hasSuffix(".lora_down"), let name = names[String(key.dropLast(".lora_down".count))] { gradA[name] = value.T }
            if key.hasSuffix(".lora_up"), let name = names[String(key.dropLast(".lora_up".count))] { gradB[name] = value.T }
        }
        eval(values[0])
        return (values[0], gradA, gradB, layers.count)
    }
}
