import Foundation
import MLX
import MLXNN

/// A linear layer with one LoRA being trained: its own output plus `alpha / rank · (x·down)·up`. Its own weight
/// and bias are the layer's, frozen; `lora_down` [in, rank] and `lora_up` [rank, out] are its only trainable
/// parameters, kept in float32 and cast to the activations' precision in the pass (the gradient comes back in
/// float32 through the cast). `up` starts at zero, as Kohya's and PEFT's do, so training starts from the model
/// as it is.
final class TrainableLoRALinear: Linear {
    @ParameterInfo(key: "lora_down") var loraDown: MLXArray
    @ParameterInfo(key: "lora_up") var loraUp: MLXArray
    let scale: Float
    let rank: Int

    init(base: Linear, rank: Int, alpha: Float, key: MLXArray) {
        let (outputs, inputs) = base.shape
        self.rank = rank
        scale = alpha / Float(rank)
        // Kohya's kaiming_uniform_(a=√5) for down: U(-1/√in, 1/√in).
        let bound = 1 / Float(inputs).squareRoot()
        _loraDown.wrappedValue = MLXRandom.uniform(low: -bound, high: bound, [inputs, rank], key: key)
        _loraUp.wrappedValue = MLXArray.zeros([rank, outputs])
        super.init(weight: base.weight, bias: base.bias)
        freeze(recursive: false, keys: ["weight", "bias"])
    }

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        let low = matmul(matmul(x, loraDown.asType(x.dtype)), loraUp.asType(x.dtype))
        return super.callAsFunction(x) + scale * low
    }
}

/// Puts trainable LoRAs on a module's linear layers, takes them off again, and writes them as a Kohya LoRA file.
enum TrainableLoRA {
    /// Replaces each linear layer of `module` whose path `include` accepts with a `TrainableLoRALinear`, freezes
    /// everything else, and returns the new layers by path (sorted) with the layers they replaced.
    static func inject(
        into module: Module, rank: Int, alpha: Float, seed: UInt64, include: (String) -> Bool
    ) throws -> (layers: [(String, TrainableLoRALinear)], originals: [String: Linear]) {
        module.freeze()
        let leaves = module.leafModules().flattened()
        let targets = leaves.compactMap { path, layer -> (String, Linear)? in
            guard let linear = layer as? Linear, !(linear is QuantizedLinear), include(path) else { return nil }
            return (path, linear)
        }.sorted { $0.0 < $1.0 }
        let keys = MLXRandom.split(key: MLXRandom.key(seed), into: max(targets.count, 1))
        var layers: [(String, TrainableLoRALinear)] = []
        var originals: [String: Linear] = [:]
        for (i, (path, linear)) in targets.enumerated() {
            layers.append((path, TrainableLoRALinear(base: linear, rank: rank, alpha: alpha, key: keys[i])))
            originals[path] = linear
        }
        try LoRAAdapters.update(module, with: layers.map { ($0.0, $0.1 as Module) }, leaves: leaves)
        return (layers, originals)
    }

    /// Puts the layers `inject` replaced back.
    static func remove(from module: Module, originals: [String: Linear]) throws {
        try LoRAAdapters.update(module, with: originals.map { ($0.key, $0.value as Module) }, leaves: module.leafModules().flattened())
    }

    /// The trained matrices in Kohya's layout, which every SDXL tool reads: for each layer its Kohya name
    /// (`name(path)`), `lora_down` [rank, in] and `lora_up` [out, rank] in float16, and `alpha`.
    static func kohyaArrays(_ layers: [(String, TrainableLoRALinear)], alpha: Float, name: (String) -> String) -> [String: MLXArray] {
        var arrays: [String: MLXArray] = [:]
        for (path, layer) in layers {
            let stem = name(path)
            arrays["\(stem).lora_down.weight"] = layer.loraDown.T.asType(.float16)
            arrays["\(stem).lora_up.weight"] = layer.loraUp.T.asType(.float16)
            arrays["\(stem).alpha"] = MLXArray(alpha).asType(.float16)
        }
        return arrays
    }
}
