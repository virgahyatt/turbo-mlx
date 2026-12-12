import Foundation
import MLX
import TurboEngineCore

/// `turbo-engine verify-trellis2 <fixture> <model-folder> --structure DIR --dinov3 DIR --birefnet DIR [--out a.glb]`:
/// the port against a recording of trellis2-mlx's pipeline (`Engine/Reference/trellis2_reference.py`). From the
/// recording's prepared picture: DINOv3's tokens; then the whole 1024 cascade from the recording's own noises, each
/// latent compared, and the GLB written.
enum VerifyTrellis2 {
    static func stats(_ name: String, _ ours: MLXArray, _ reference: MLXArray) -> Bool {
        guard ours.shape == reference.shape else {
            Emitter.shared.log("  \(name): shape \(ours.shape) against the reference's \(reference.shape)")
            return false
        }
        let a = ours.asType(.float32), b = reference.asType(.float32)
        let difference = abs(a - b)
        let relative = sqrt(((a - b) * (a - b)).sum()) / maximum(sqrt((b * b).sum()), MLXArray(Float(1e-12)))
        let cosine = (a * b).sum() / maximum(sqrt((a * a).sum() * (b * b).sum()), MLXArray(Float(1e-12)))
        let (largest, mean, rel, cos) = (difference.max().item(Float.self), difference.mean().item(Float.self),
                                          relative.item(Float.self), cosine.item(Float.self))
        Emitter.shared.log(String(format: "  %@: largest %.4g, mean %.4g, relative %.4g, cosine %.6f", name, largest, mean, rel, cos))
        return cos > 0.99
    }

    static func run(arguments: [String]) -> Bool {
        guard arguments.count >= 2 else {
            Emitter.shared.log("usage: turbo-engine verify-trellis2 <fixture> <model-folder> --structure DIR --dinov3 DIR --birefnet DIR [--out a.glb]")
            return false
        }
        var companions: [String: URL] = [:]
        var output = URL(fileURLWithPath: "trellis2-verify.glb")
        var i = 2
        while i + 1 < arguments.count {
            let value = URL(fileURLWithPath: arguments[i + 1])
            switch arguments[i] {
            case "--structure": companions["structure"] = value
            case "--dinov3": companions["dinov3"] = value
            case "--birefnet": companions["birefnet"] = value
            case "--out": output = value
            default: break
            }
            i += 2
        }
        do {
            let fixture = try loadArrays(url: URL(fileURLWithPath: arguments[0]))
            let model = try Trellis2Model(folder: URL(fileURLWithPath: arguments[1]), companions: companions)
            let image = fixture["image"]!
            let side = image.dim(0)
            let prepared = (rgb: image.asType(.uint8).asArray(UInt8.self), side: side)
            var ok = true

            Emitter.shared.log("DINOv3 ViT-L/16 on the recording's picture (\(side) × \(side)):")
            ok = stats("cond512", try model.condition(prepared, size: 512), fixture["cond512"]!) && ok
            ok = stats("cond1024", try model.condition(prepared, size: 1024), fixture["cond1024"]!) && ok

            // One forward pass of each flow model on the recording's inputs.
            if fixture["call_structure_out"] != nil {
                Emitter.shared.log("One forward pass on the recording's inputs:")
                for (name, key) in [("structure", "sparse_structure_flow_model"), ("shape512", "shape_slat_flow_model_512"),
                                    ("texture", "tex_slat_flow_model_1024")] {
                    guard let x = fixture["call_\(name)_x"], let out = fixture["call_\(name)_out"] else { continue }
                    let flow = try Trellis2FlowModel.load(try model.base(key))
                    let coords: [Int32]
                    if let c = fixture["call_\(name)_coords"] {
                        coords = c.asType(.int32).asArray(Int32.self)
                    } else {
                        let r = flow.config.resolution
                        var grid = [Int32]()
                        for a in 0 ..< r { for b in 0 ..< r { for c in 0 ..< r { grid += [Int32(a), Int32(b), Int32(c)] } } }
                        coords = grid
                    }
                    let t = fixture["call_\(name)_t"]!.asArray(Float.self)[0]
                    let ours = flow(x, t: t, cond: fixture["call_\(name)_cond"]!, rope: trellis2Rope(coords: coords, headDim: flow.config.headDim))
                    ok = stats("\(name) (t = \(t))", ours, out) && ok
                }
                Memory.clearCache()
            }

            model.preparedOverride = prepared
            model.noiseOverride = [
                "structure": fixture["noise_structure"]!, "shape_lr": fixture["noise_shape_lr"]!,
                "shape": fixture["noise_shape"]!, "texture": fixture["noise_texture"]!,
            ]
            model.coordsOverride = ["structure": fixture["coords"]!.asType(.int32).asArray(Int32.self),
                                    "fine": fixture["coords_hr"]!.asType(.int32).asArray(Int32.self)]
            // Each latent is compared as soon as the pipeline has it (the export after them can be long).
            let references = ["z_s": ("structure latent", "z_s"), "shape_lr": ("shape latent at 512", "shape_lr"),
                              "shape": ("shape latent", "shape"), "tex": ("texture latent", "texture"),
                              "attributes": ("texture voxels", "attributes")]
            model.inspect = { name, value in
                eval(value)
                if name == "fine_count" {
                    Emitter.shared.log("  cascade voxels from our shape latent at 512: \(value.item(Int32.self)) "
                                       + "(recording: \(fixture["coords_hr"]!.dim(0)))")
                } else if let (label, key) = references[name], let reference = fixture[key] {
                    ok = stats(label, value, reference) && ok
                }
            }
            var request = FamilyRequest(prompt: "", seed: 42, width: 0, height: 0, steps: 12, guidance: 7.5, flattenAlpha: false,
                                        imagePaths: ["recorded"])
            request.mode = "1024_cascade"
            let started = Date()
            Emitter.shared.log("The 1024 cascade from the recording's noises:")
            Emitter.shared.log("  reference mesh before export: \(fixture["mesh_vertices"]!.item(Int32.self)) vertices, "
                               + "\(fixture["mesh_faces"]!.item(Int32.self)) faces")
            do {
                let mesh = try model.generateMesh(
                    request, output: output, phase: { Emitter.shared.log("  phase \($0)") },
                    progress: { step, total in if step % 6 == 0 { Emitter.shared.log("  step \(step)/\(total)") } },
                    isCancelled: { false })
                Emitter.shared.log("  GLB: \(mesh.faces ?? 0) faces, \(mesh.vertices ?? 0) vertices, \(mesh.bytes) bytes → \(output.path)")
            } catch GenerationError.cancelled {
                Emitter.shared.log("  stopped before the UVs (TRELLIS2_STOP_BEFORE_UV)")
            }
            Emitter.shared.log(String(format: "  %.1f s, peak memory %.1f GB", Date().timeIntervalSince(started), Double(Memory.peakMemory) / 1e9))
            Emitter.shared.log(ok ? "TRELLIS.2: OK" : "TRELLIS.2: MISMATCH")
            return ok
        } catch {
            Emitter.shared.log("verify-trellis2 failed: \(error.localizedDescription)")
            return false
        }
    }

    static func export(arguments: [String]) -> Bool {
        guard arguments.count >= 2 else {
            Emitter.shared.log("usage: turbo-engine trellis2-export <decoded.safetensors> <out.glb> [faces] [texture size]")
            return false
        }
        do {
            let decoded = try Trellis2Decoded.load(URL(fileURLWithPath: arguments[0]))
            let faces = arguments.count > 2 ? Int(arguments[2]) ?? Trellis2Model.defaultFaces : Trellis2Model.defaultFaces
            let size = arguments.count > 3 ? Int(arguments[3]) ?? Trellis2Model.defaultTextureSize : Trellis2Model.defaultTextureSize
            let written = try decoded.export(faces: faces, textureSize: size, to: URL(fileURLWithPath: arguments[1]))
            Emitter.shared.log("GLB: \(written.faces) faces, \(written.vertices) vertices, \(written.bytes) bytes")
            return true
        } catch {
            Emitter.shared.log("trellis2-export failed: \(error.localizedDescription)")
            return false
        }
    }
}
