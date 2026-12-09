import Foundation
import MLX
import TurboEngineCore

/// The SDXL port against diffusers' `StableDiffusionXLPipeline` in float32 on the real checkpoint
/// (Engine/Reference/sdxl_reference.py): both CLIP tokenizers on a corpus (id for id), the prompt's
/// embeddings and pooled state, the Euler schedules, one UNet pass with guidance's batch, each step
/// of a plain-Euler loop from the reference's previous latents, and the VAE's decode, all with the
/// UNet in float32, which decides; then the UNet in float16, the engine's default, shown.
///
/// On M5 and later GPUs MLX runs float32 matrix products in TF32 unless `MLX_ENABLE_TF32=0`, which
/// moves every float32 stage by about 1e-3: run the check with it.
enum VerifySDXL {
    static func run(fixture: URL, json: [String: Any], references: [String: MLXArray]) throws -> Bool {
        func reference(_ name: String) throws -> MLXArray {
            guard let array = references[name] else { throw Verify.VerifyError.missingReference(name) }
            return array
        }
        guard let snapshot = json["snapshot"] as? String else { throw Verify.VerifyError.missingReference("snapshot") }
        if ProcessInfo.processInfo.environment["MLX_ENABLE_TF32"] != "0" {
            print("  (MLX_ENABLE_TF32 is not 0: on M5 and later GPUs the float32 stages run in TF32 and miss by ~1e-3)")
        }
        print("loading \(snapshot) with the UNet in float32…")
        let model = try SDXLModel(modelPath: URL(fileURLWithPath: snapshot), unetPrecision: .float32)
        var ok = true

        // 1. Tokenizers, id for id.
        let corpus = json["corpus"] as? [String] ?? []
        for (name, tokenizer) in [("tok1", model.tokenizer!), ("tok2", model.tokenizer2!)] {
            let want = try reference("\(name)_ids")
            var mismatches = 0
            for (i, text) in corpus.enumerated() {
                let got = tokenizer.encode(text)
                let expected = want[i].asArray(Int32.self).map(Int.init)
                if got != expected {
                    mismatches += 1
                    print("  ✗ \(name) differs on \(text.debugDescription.prefix(60)):\n    got  \(got.prefix(24))\n    want \(expected.prefix(24))")
                }
            }
            print("  \(mismatches == 0 ? "✓" : "✗") \(name): \(corpus.count - mismatches) of \(corpus.count) prompts identical")
            ok = mismatches == 0 && ok
        }

        // 2. The prompt's and the negative's conditioning.
        let positive = try model.conditioning(json["prompt"] as? String ?? "")
        let negative = try model.conditioning(json["negative"] as? String ?? "")
        ok = Verify.report("prompt embeds", got: positive.context, want: try reference("prompt_embeds")) && ok
        ok = Verify.report("pooled", got: positive.pooled, want: try reference("pooled")) && ok
        ok = Verify.report("negative embeds", got: negative.context, want: try reference("negative_embeds")) && ok
        ok = Verify.report("negative pooled", got: negative.pooled, want: try reference("negative_pooled")) && ok

        // 3. Schedules.
        for steps in [8, 28, 30] {
            let schedule = SDXLSchedule(steps: steps, config: model.scheduleConfig)
            ok = Verify.report("sigmas (\(steps))", got: MLXArray(schedule.sigmas), want: try reference("sigmas_\(steps)")) && ok
            ok = Verify.report("timesteps (\(steps))", got: MLXArray(schedule.timesteps), want: try reference("timesteps_\(steps)")) && ok
            ok = Verify.report("init σ (\(steps))", got: MLXArray([schedule.initNoiseSigma]), want: try reference("init_sigma_\(steps)")) && ok
        }

        // 4. The UNet, then the loop and the decode.
        let refPositive = SDXLModel.Conditioning(context: try reference("prompt_embeds"), pooled: try reference("pooled"))
        let refNegative = SDXLModel.Conditioning(context: try reference("negative_embeds"), pooled: try reference("negative_pooled"))
        ok = try unetStages(model, label: "", counts: true, json: json, reference: reference, references: references,
                            positive: refPositive, negative: refNegative) && ok

        let decoded = model.vae.decode(try reference("final_latents"))
        eval(decoded)
        ok = Verify.report("vae decode", got: decoded, want: try reference("image")) && ok

        // 4b. LoRAs, where Engine/Reference/sdxl_lora_reference.py has added them.
        ok = try loras(model, fixture: fixture, json: json, plainPositive: positive, plainUNet: try reference("unet_out"),
                       reference: reference, counts: true) && ok

        // 4c. Training, where Engine/Reference/sdxl_train_reference.py has added it.
        ok = try training(model, fixture: fixture, json: json, reference: reference) && ok

        // 5. The engine's float16 UNet, shown: MLX's float16 kernels round differently from PyTorch's.
        print("loading the UNet in float16…")
        let half = try SDXLModel(modelPath: URL(fileURLWithPath: snapshot), unetPrecision: .float16)
        _ = try unetStages(half, label: " fp16", counts: false, json: json, reference: reference, references: references,
                           positive: refPositive, negative: refNegative)
        _ = try loras(half, fixture: fixture, json: json, plainPositive: try half.conditioning(json["prompt"] as? String ?? ""),
                      plainUNet: try reference("unet_out"), reference: reference, counts: false, label: " fp16")
        return ok
    }

    /// The VAE's encoder on the reference image, then one training step's loss and LoRA gradients against
    /// PyTorch's (PEFT on diffusers' UNet, float32): `<fixture>/train`. Nothing to do (true) without the folder.
    static func training(_ model: SDXLModel, fixture: URL, json: [String: Any], reference: (String) throws -> MLXArray) throws -> Bool {
        let folder = fixture.appending(path: "train", directoryHint: .isDirectory)
        guard let data = try? Data(contentsOf: folder.appending(path: "train.json")),
              let meta = try JSONSerialization.jsonObject(with: data) as? [String: Any] else { return true }
        let refs = try loadArrays(url: folder.appending(path: "references.safetensors"))
        func want(_ name: String) throws -> MLXArray {
            guard let array = refs[name] else { throw Verify.VerifyError.missingReference("train/\(name)") }
            return array
        }
        var ok = true
        let encoder = try SDXLVAEEncoder.load(modelPath: model.modelPath)
        let latents = encoder.encode(try want("image"))
        eval(latents)
        ok = Verify.report("vae encode", got: latents, want: try want("latents")) && ok

        let size = (json["size"] as? NSNumber)?.intValue ?? 512
        let lora = try loadArrays(url: folder.appending(path: "lora.safetensors"))
        let result = try SDXLLoRATrainer.verificationStep(
            model: model, lora: lora, rank: (meta["rank"] as? NSNumber)?.intValue ?? 4,
            alpha: (meta["alpha"] as? NSNumber)?.floatValue ?? 2, latents: try want("latents"), noise: try want("noise"),
            timestep: (meta["t"] as? NSNumber)?.intValue ?? 500, gamma: (meta["gamma"] as? NSNumber)?.floatValue ?? 5,
            context: try reference("prompt_embeds"), pooled: try reference("pooled"),
            timeIds: MLXArray([Float(size), Float(size), 0, 0, Float(size), Float(size)], [1, 6])
        )
        print("  \(result.layers == 722 ? "✓" : "✗") LoRA layers      \(result.layers) (Kohya's and PEFT's: 722)")
        ok = result.layers == 722 && ok
        ok = Verify.report("train loss", got: result.loss.reshaped([1]), want: try want("loss")) && ok
        for name in meta["sample"] as? [String] ?? [] {
            guard let a = result.gradA[name], let b = result.gradB[name] else {
                print("  ✗ no gradient for \(name)")
                ok = false
                continue
            }
            let short = name.replacingOccurrences(of: "transformer_blocks", with: "tb").replacingOccurrences(of: "attentions", with: "at")
            ok = Verify.report("∂down \(short)", got: a, want: try want("grad_A.\(name)")) && ok
            ok = Verify.report("∂up \(short)", got: b, want: try want("grad_B.\(name)")) && ok
        }
        return ok
    }

    /// Each LoRA file of `<fixture>/lora` on the model at its strength, against diffusers' own loader:
    /// the prompt's and the negative's conditioning through the adapted encoders, and one UNet pass on
    /// the fixture's input with diffusers' adapted conditioning; then the LoRAs taken off, which must
    /// give the plain conditioning back bit for bit. Nothing to do (true) without the folder.
    static func loras(
        _ model: SDXLModel, fixture: URL, json: [String: Any], plainPositive: SDXLModel.Conditioning, plainUNet: MLXArray,
        reference: (String) throws -> MLXArray, counts: Bool, label: String = ""
    ) throws -> Bool {
        let folder = fixture.appending(path: "lora", directoryHint: .isDirectory)
        guard let data = try? Data(contentsOf: folder.appending(path: "lora.json")),
              let entries = try JSONSerialization.jsonObject(with: data) as? [[String: Any]] else { return true }
        let refs = try loadArrays(url: folder.appending(path: "references.safetensors"))
        func want(_ name: String) throws -> MLXArray {
            guard let array = refs[name] else { throw Verify.VerifyError.missingReference("lora/\(name)") }
            return array
        }
        let size = (json["size"] as? NSNumber)?.intValue ?? 512
        let row: [Float] = [Float(size), Float(size), 0, 0, Float(size), Float(size)]
        let timeIds = MLXArray(row + row, [2, 6])
        let t = try reference("unet_t")
        let input = try reference("unet_input")
        var ok = true
        for entry in entries {
            guard let file = entry["file"] as? String, let format = entry["format"] as? String else { continue }
            let scale = (entry["scale"] as? NSNumber)?.doubleValue ?? 1
            for line in try model.loras.set([LoRASpec(path: folder.appending(path: file).path, scale: scale)], on: model.adaptedModule) {
                print("  " + line)
            }
            let positive = try model.conditioning(json["prompt"] as? String ?? "")
            let negative = try model.conditioning(json["negative"] as? String ?? "")
            ok = Verify.report("\(format) embeds\(label)", got: positive.context, want: try want("\(format)_prompt_embeds"), counts: counts) && ok
            ok = Verify.report("\(format) pooled\(label)", got: positive.pooled, want: try want("\(format)_pooled"), counts: counts) && ok
            ok = Verify.report("\(format) neg embeds\(label)", got: negative.context, want: try want("\(format)_negative_embeds"), counts: counts) && ok
            let context = concatenated([try want("\(format)_negative_embeds"), try want("\(format)_prompt_embeds")], axis: 0)
            let pooled = concatenated([try want("\(format)_negative_pooled"), try want("\(format)_pooled")], axis: 0)
            let out = model.unet(input, timestep: concatenated([t, t]), context: context, textEmbeds: pooled, timeIds: timeIds)
            eval(out)
            ok = Verify.report("\(format) unet\(label)", got: out, want: try want("\(format)_unet_out"), counts: counts) && ok
            let moved = sqrt(square(out.asType(.float32) - plainUNet).mean()).item(Float.self) / sqrt(square(plainUNet).mean()).item(Float.self)
            print(String(format: "    (the LoRA moves the pass %.2f%% RMS from the plain one)", moved * 100))
        }
        try model.loras.set([], on: model.adaptedModule)
        let again = try model.conditioning(json["prompt"] as? String ?? "")
        let restored = arrayEqual(again.context, plainPositive.context).item(Bool.self)
            && arrayEqual(again.pooled, plainPositive.pooled).item(Bool.self)
        print("  \(restored ? "✓" : "✗") LoRAs taken off\(label)   \(restored ? "the plain conditioning again, bit for bit" : "differs from the plain conditioning")")
        return (restored || !counts) && ok
    }

    /// One UNet pass, each step of the plain-Euler loop from the reference's previous latents
    /// (deciding when `counts`), and the free-running loop with its image's PSNR (shown: eight steps
    /// at guidance 6 amplify any rounding, 1e-5 a step growing to about 1% RMS by the end).
    static func unetStages(
        _ model: SDXLModel, label: String, counts: Bool, json: [String: Any], reference: (String) throws -> MLXArray,
        references: [String: MLXArray], positive: SDXLModel.Conditioning, negative: SDXLModel.Conditioning
    ) throws -> Bool {
        var ok = true
        let size = (json["size"] as? NSNumber)?.intValue ?? 512
        let context = concatenated([negative.context, positive.context], axis: 0)
        let pooled = concatenated([negative.pooled, positive.pooled], axis: 0)
        let row: [Float] = [Float(size), Float(size), 0, 0, Float(size), Float(size)]
        let timeIds = MLXArray(row + row, [2, 6])
        let t = try reference("unet_t")
        let out = model.unet(try reference("unet_input"), timestep: concatenated([t, t]), context: context, textEmbeds: pooled, timeIds: timeIds)
        eval(out)
        ok = Verify.report("unet pass\(label)", got: out, want: try reference("unet_out"), counts: counts) && ok

        var config = model.scheduleConfig
        config.ancestral = false
        let steps = (json["steps"] as? NSNumber)?.intValue ?? 8
        let guidance = Float((json["guidance"] as? NSNumber)?.doubleValue ?? 6)
        let schedule = SDXLSchedule(steps: steps, config: config)
        let start = try reference("noise") * schedule.initNoiseSigma
        var previous = start
        for i in 0 ..< steps {
            guard let want = references["loop_\(i)"] else { break }
            let epsilon = model.predict(latents: previous, index: i, schedule: schedule, positive: positive, negative: negative,
                                        guidance: guidance, width: size, height: size)
            let next = schedule.step(previous, epsilon: epsilon, index: i) { MLXArray.zeros(previous.shape) }
            ok = Verify.report("step \(i + 1)\(label)", got: next, want: want, counts: counts) && ok
            previous = want
        }

        var latents = start
        for i in 0 ..< steps {
            let epsilon = model.predict(latents: latents, index: i, schedule: schedule, positive: positive, negative: negative,
                                        guidance: guidance, width: size, height: size)
            latents = schedule.step(latents, epsilon: epsilon, index: i) { MLXArray.zeros(latents.shape) }
            eval(latents)
        }
        _ = Verify.report("free loop\(label)", got: latents, want: try reference("final_latents"), counts: false)
        let image = model.vae.decode(latents)
        print(String(format: "  · its image\(label): PSNR %.1f dB against the reference's", psnr(image, try reference("image"))))
        return ok
    }

    /// PSNR of two images in [-1, 1].
    static func psnr(_ a: MLXArray, _ b: MLXArray) -> Float {
        let mse = square((clip(a, min: -1, max: 1) - clip(b, min: -1, max: 1)) / 2).mean().item(Float.self)
        return 10 * log10(1 / max(mse, 1e-12))
    }
}
