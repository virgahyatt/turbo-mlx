import Foundation
import MLX
import MLXNN

/// What SDXL's LoRAs go on: the UNet and both CLIP encoders under one root, so one set of adapters
/// covers a file that trains all three (Kohya's do by default). The modules are the model's own,
/// not copies.
final class SDXLLoRATarget: Module {
    @ModuleInfo(key: "unet") var unet: SDXLUNet
    @ModuleInfo(key: "te1") var textEncoder: CLIPTextEncoder
    @ModuleInfo(key: "te2") var textEncoder2: CLIPTextEncoder

    init(unet: SDXLUNet, textEncoder: CLIPTextEncoder, textEncoder2: CLIPTextEncoder) {
        _unet.wrappedValue = unet
        _textEncoder.wrappedValue = textEncoder
        _textEncoder2.wrappedValue = textEncoder2
        super.init()
    }
}

/// The names an SDXL LoRA file gives a layer. Files come in three spellings:
///
/// - Kohya's sd-scripts (most of Civitai's): `lora_unet_` and the original Stability (LDM) layout
///   with underscores for dots (`lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q`), the
///   encoders as `lora_te1_` (CLIP ViT-L) and `lora_te2_` (OpenCLIP bigG); with LoCon, the
///   resnets' convolutions too (`…_in_layers_2`). Some trainers write diffusers' names after
///   `lora_unet_` instead (`lora_unet_down_blocks_1_attentions_0_…`).
/// - diffusers / PEFT: `unet.`, `text_encoder.` and `text_encoder_2.` before diffusers' dotted names.
/// - The LDM layout dotted, after `model.diffusion_model.` (which `LoRAMapping.parse` strips).
///
/// The aliases are made from the module's own paths (`SDXLLoRATarget`'s: `unet.…`, `te1.…`,
/// `te2.…`), with the UNet's few renames (`SDXLUNet.keys`) undone first.
enum SDXLLoRANames {
    static func aliases(config: SDXLUNetConfig) -> (String) -> [String] {
        { path in
            if path.hasPrefix("unet.") { return unetAliases(String(path.dropFirst(5)), config: config) }
            for (own, kohya, diffusers) in [("te1.", "lora_te1_", "text_encoder."), ("te2.", "lora_te2_", "text_encoder_2.")]
            where path.hasPrefix(own) {
                let rest = String(path.dropFirst(own.count))
                return [kohya + LoRAMapping.underscoredForm(rest), diffusers + rest]
            }
            return []
        }
    }

    static func unetAliases(_ path: String, config: SDXLUNetConfig) -> [String] {
        let diffusers = diffusersName(path)
        var names = ["unet." + diffusers, "lora_unet_" + LoRAMapping.underscoredForm(diffusers)]
        if let ldm = ldmName(diffusers, config: config) {
            names += ["lora_unet_" + LoRAMapping.underscoredForm(ldm), ldm]
        }
        return names
    }

    /// The module's path as diffusers names it (`SDXLUNet.keys` in reverse).
    static func diffusersName(_ path: String) -> String {
        for (own, theirs) in [(".to_out", ".to_out.0"), (".ff.proj_in", ".ff.net.0.proj"), (".ff.proj_out", ".ff.net.2")]
        where path.hasSuffix(own) {
            return String(path.dropLast(own.count)) + theirs
        }
        return path
    }

    /// diffusers' path in the original LDM layout (`input_blocks`, `middle_block`, `output_blocks`),
    /// as diffusers' `convert_original_stable_diffusion_to_diffusers` maps it; nil when it has none.
    static func ldmName(_ path: String, config: SDXLUNetConfig) -> String? {
        let fixed: [String: String] = [
            "conv_in": "input_blocks.0.0", "time_embedding.linear_1": "time_embed.0", "time_embedding.linear_2": "time_embed.2",
            "add_embedding.linear_1": "label_emb.0.0", "add_embedding.linear_2": "label_emb.0.2",
            "conv_norm_out": "out.0", "conv_out": "out.2",
        ]
        if let name = fixed[path] { return name }
        let parts = path.split(separator: ".").map(String.init)
        let stride = config.layersPerBlock + 1
        func resnet(_ rest: ArraySlice<String>) -> String {
            let renames = ["norm1": "in_layers.0", "conv1": "in_layers.2", "time_emb_proj": "emb_layers.1",
                           "norm2": "out_layers.0", "conv2": "out_layers.3", "conv_shortcut": "skip_connection"]
            guard let first = rest.first else { return "" }
            return ([renames[first] ?? first] + rest.dropFirst()).joined(separator: ".")
        }
        func joined(_ head: String, _ rest: ArraySlice<String>) -> String {
            rest.isEmpty ? head : head + "." + rest.joined(separator: ".")
        }
        guard parts.count >= 3 else { return nil }
        switch parts[0] {
        case "down_blocks", "up_blocks":
            guard parts.count >= 4, let block = Int(parts[1]), let index = Int(parts[3]) else { return nil }
            let down = parts[0] == "down_blocks"
            let kind = parts[2]
            let rest = parts[4...]
            switch kind {
            case "resnets":
                let slot = down ? stride * block + index + 1 : stride * block + index
                return "\(down ? "input_blocks" : "output_blocks").\(slot).0.\(resnet(rest))"
            case "attentions":
                let slot = down ? stride * block + index + 1 : stride * block + index
                return joined("\(down ? "input_blocks" : "output_blocks").\(slot).1", rest)
            case "downsamplers" where down:
                // `conv` → `op`.
                return joined("input_blocks.\(stride * (block + 1)).0.op", rest.dropFirst())
            case "upsamplers" where !down:
                let attends = config.crossAttentionBlocks.reversed()[block]
                return joined("output_blocks.\(stride * block + stride - 1).\(attends ? 2 : 1)", rest)
            default:
                return nil
            }
        case "mid_block":
            guard let slot = Int(parts[2]) else { return nil }
            let rest = parts[3...]
            switch parts[1] {
            case "resnets": return "middle_block.\(slot == 0 ? 0 : 2).\(resnet(rest))"
            case "attentions": return joined("middle_block.1", rest)
            default: return nil
            }
        default:
            return nil
        }
    }
}
