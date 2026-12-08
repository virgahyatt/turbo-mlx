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

        // 5. The engine's float16 UNet, shown: MLX's float16 kernels round differently from PyTorch's.
        print("loading the UNet in float16…")
        let half = try SDXLModel(modelPath: URL(fileURLWithPath: snapshot), loadTokenizer: false, unetPrecision: .float16)
        _ = try unetStages(half, label: " fp16", counts: false, json: json, reference: reference, references: references,
                           positive: refPositive, negative: refNegative)
        return ok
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
