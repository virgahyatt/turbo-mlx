import Foundation
import MLX
import MLXNN

/// What `pipeline.json` gives: each sampler's settings and the latents' normalization.
public struct Trellis2PipelineConfig {
    public struct SamplerParams {
        public var steps = 12
        public var guidance: Float = 7.5
        public var rescale: Float = 0
        public var interval: (Float, Float) = (0, 1)
        public var rescaleT: Float = 1
    }
    public var structure = SamplerParams()
    public var shape = SamplerParams()
    public var texture = SamplerParams()
    public var shapeMean: [Float] = []
    public var shapeStd: [Float] = []
    public var textureMean: [Float] = []
    public var textureStd: [Float] = []
    public var models: [String: String] = [:]

    static func read(_ url: URL) throws -> Trellis2PipelineConfig {
        guard let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let args = json["args"] as? [String: Any]
        else { throw Trellis2Error.unreadable(url) }
        func sampler(_ key: String) -> SamplerParams {
            var s = SamplerParams()
            guard let params = (args[key] as? [String: Any])?["params"] as? [String: Any] else { return s }
            s.steps = (params["steps"] as? NSNumber)?.intValue ?? s.steps
            s.guidance = (params["guidance_strength"] as? NSNumber)?.floatValue ?? s.guidance
            s.rescale = (params["guidance_rescale"] as? NSNumber)?.floatValue ?? s.rescale
            if let i = params["guidance_interval"] as? [NSNumber], i.count == 2 { s.interval = (i[0].floatValue, i[1].floatValue) }
            s.rescaleT = (params["rescale_t"] as? NSNumber)?.floatValue ?? s.rescaleT
            return s
        }
        func norm(_ key: String) -> ([Float], [Float]) {
            let n = args[key] as? [String: Any]
            return ((n?["mean"] as? [NSNumber])?.map(\.floatValue) ?? [], (n?["std"] as? [NSNumber])?.map(\.floatValue) ?? [])
        }
        var c = Trellis2PipelineConfig()
        c.structure = sampler("sparse_structure_sampler")
        c.shape = sampler("shape_slat_sampler")
        c.texture = sampler("tex_slat_sampler")
        (c.shapeMean, c.shapeStd) = norm("shape_slat_normalization")
        (c.textureMean, c.textureStd) = norm("tex_slat_normalization")
        c.models = args["models"] as? [String: String] ?? [:]
        return c
    }
}

/// Microsoft's TRELLIS.2-4B (MIT): one picture of one object → a textured mesh (GLB). Its pipeline as
/// `Trellis2ImageTo3DPipeline.run` runs it, by default the 1024 cascade: the picture's cutout (BiRefNet) and square
/// crop, DINOv3 ViT-L/16's tokens at 512 and 1024, the sparse structure (flow at 16³, TRELLIS v1's decoder to 64³,
/// pooled to 32³), the shape latent at 512 then — through the shape decoder's subdivisions — at 1024, the texture
/// latent, both decoders, and the GLB (`Trellis2MeshBuilder`). With Save memory every network is loaded for its step
/// and let go after it.
public final class Trellis2Model: MeshFamilyModel {
    public static let defaultFaces = 200_000
    public static let defaultTextureSize = 2048
    public static let pipelines = ["512", "1024", "1024_cascade", "1536_cascade"]

    public let folder: URL
    public let companions: [String: URL]
    public let config: Trellis2PipelineConfig
    public var lowRam = false
    public var bits: Int? { nil }
    /// For checks: the noises taken from a recording instead of drawn (structure, shape at 512, shape, texture).
    public var noiseOverride: [String: MLXArray] = [:]
    /// For checks: the voxels taken from a recording instead of derived ("structure": the 32³ cells, "fine": the
    /// cascade's 64³ ones), so a threshold that falls the other way on one cell does not end the comparison.
    public var coordsOverride: [String: [Int32]] = [:]
    /// For checks: the prepared picture (RGB, side) taken as given instead of cut out of the request's.
    public var preparedOverride: (rgb: [UInt8], side: Int)?
    /// For checks: sees the pipeline's intermediate results by name.
    public var inspect: ((String, MLXArray) -> Void)?

    private var cache: [String: Any] = [:]

    public init(folder: URL, companions: [String: URL]) throws {
        self.folder = folder
        self.companions = companions
        config = try Trellis2PipelineConfig.read(folder.appending(path: "pipeline.json"))
        for key in ["sparse_structure_flow_model", "shape_slat_flow_model_512", "shape_slat_flow_model_1024",
                    "shape_slat_decoder", "tex_slat_flow_model_1024", "tex_slat_decoder"] {
            guard let rel = config.models[key] else { throw Trellis2Error.missingFile(key, folder) }
            if !FileManager.default.fileExists(atPath: folder.appending(path: rel + ".safetensors").path) {
                throw Trellis2Error.missingFile(rel + ".safetensors", folder)
            }
        }
        _ = try structureDecoderBase()
        _ = try dinoFolder()
        _ = try birefnetFile()
    }

    // MARK: Files

    public func base(_ key: String) throws -> URL {
        guard let rel = config.models[key] else { throw Trellis2Error.missingFile(key, folder) }
        return folder.appending(path: rel)
    }

    /// TRELLIS v1's structure decoder: `microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16`, from the
    /// "structure" companion (that repository's folder), or inside the model's own folder.
    func structureDecoderBase() throws -> URL {
        let rel = config.models["sparse_structure_decoder"] ?? "microsoft/TRELLIS-image-large/ckpts/ss_dec_conv3d_16l8_fp16"
        let tail = rel.split(separator: "/").dropFirst(2).joined(separator: "/")
        for candidate in [companions["structure"]?.appending(path: tail), folder.appending(path: rel), folder.appending(path: tail)] {
            if let candidate, FileManager.default.fileExists(atPath: candidate.path + ".safetensors") { return candidate }
        }
        throw Trellis2Error.missingFile("the structure decoder \(tail).safetensors (microsoft/TRELLIS-image-large)", folder)
    }

    func dinoFolder() throws -> URL {
        for candidate in [companions["dinov3"], folder.appending(path: "dinov3")] {
            if let candidate, FileManager.default.fileExists(atPath: candidate.appending(path: "model.safetensors").path) { return candidate }
        }
        throw Trellis2Error.missingFile("DINOv3 ViT-L/16 (facebook/dinov3-vitl16-pretrain-lvd1689m)", folder)
    }

    func birefnetFile() throws -> URL {
        for candidate in [companions["birefnet"], folder.appending(path: "birefnet")] {
            guard let candidate else { continue }
            for name in ["model.safetensors", "birefnet.safetensors"] where FileManager.default.fileExists(atPath: candidate.appending(path: name).path) {
                return candidate.appending(path: name)
            }
            if candidate.pathExtension == "safetensors", FileManager.default.fileExists(atPath: candidate.path) { return candidate }
        }
        throw Trellis2Error.missingFile("BiRefNet (ZhengPeng7/BiRefNet)", folder)
    }

    /// A network, loaded once (or, with Save memory, for this use).
    func network<T>(_ key: String, _ load: () throws -> T) rethrows -> T {
        if let model = cache[key] as? T { return model }
        let model = try load()
        if !lowRam { cache[key] = model }
        return model
    }

    func release() {
        if lowRam {
            cache.removeAll()
            Memory.clearCache()
        }
    }

    // MARK: FamilyModel

    public func isCached(_ prompt: String) -> Bool { true }
    public func encode(_ prompt: String) throws {}
    public func promptsEncoded() {}
    public func generate(_ request: FamilyRequest, phase: (GenerationPhase) -> Void, progress: (Int, Int) -> Void,
                         isCancelled: () -> Bool) throws -> GeneratedImage {
        throw Trellis2Error.objectsOnly
    }

    public static func validate(_ request: FamilyRequest) throws {
        guard request.imagePath != nil else { throw Trellis2Error.noPicture }
        guard (4 ... 50).contains(request.steps) else { throw Trellis2Error.steps(request.steps) }
        let mode = request.mode ?? "1024_cascade"
        guard pipelines.contains(mode) else { throw Trellis2Error.resolution(mode) }
    }

    // MARK: The picture

    /// `preprocess_image`: at most 1024 a side (Lanczos), its own alpha or BiRefNet's, the square around the pixels
    /// whose alpha is over 0.8 cut out (beyond the picture: black), RGB premultiplied by alpha. RGB bytes, side.
    public func prepare(_ picture: IdolPicture) throws -> (rgb: [UInt8], side: Int) {
        var p = picture
        let largest = max(p.width, p.height)
        if largest > 1024 {
            let scale = 1024 / Double(largest)
            let (w, h) = (Int(Double(p.width) * scale), Int(Double(p.height) * scale))
            p = IdolPicture(bytes: PILResample.resize(p.bytes, channels: p.channels, width: p.width, height: p.height, toWidth: w, toHeight: h,
                                                      filter: .lanczos),
                            width: w, height: h, channels: p.channels)
        }
        let rgb = p.rgb
        var alpha: [UInt8]
        if p.hasRealAlpha {
            alpha = stride(from: 3, to: p.bytes.count, by: 4).map { p.bytes[$0] }
        } else {
            let matte = try network("birefnet") { try IdolMatte.load(url: try birefnetFile()) }
            alpha = matte.alpha(rgb: rgb, width: p.width, height: p.height)
            release()
        }
        var (x0, y0, x1, y1) = (Int.max, Int.max, Int.min, Int.min)
        for y in 0 ..< p.height {
            for x in 0 ..< p.width where Double(alpha[y * p.width + x]) > 0.8 * 255 {
                x0 = min(x0, x); x1 = max(x1, x); y0 = min(y0, y); y1 = max(y1, y)
            }
        }
        guard x0 <= x1 else { throw IdolPicture.PictureError.empty }
        let (cx, cy) = (Double(x0 + x1) / 2, Double(y0 + y1) / 2)
        let size = max(x1 - x0, y1 - y0)
        // Pillow's crop rounds the box (half to even, as Python's round).
        let left = Int((cx - Double(size / 2)).rounded(.toNearestOrEven))
        let top = Int((cy - Double(size / 2)).rounded(.toNearestOrEven))
        let right = Int((cx + Double(size / 2)).rounded(.toNearestOrEven))
        let bottom = Int((cy + Double(size / 2)).rounded(.toNearestOrEven))
        let (w, h) = (right - left, bottom - top)
        let side = max(w, h)
        var out = [UInt8](repeating: 0, count: side * side * 3)
        for y in 0 ..< h {
            let sy = top + y
            guard sy >= 0, sy < p.height else { continue }
            for x in 0 ..< w {
                let sx = left + x
                guard sx >= 0, sx < p.width else { continue }
                let a = Float(alpha[sy * p.width + sx]) / 255
                for k in 0 ..< 3 {
                    out[(y * side + x) * 3 + k] = UInt8(Float(rgb[(sy * p.width + sx) * 3 + k]) / 255 * a * 255)
                }
            }
        }
        return (out, side)
    }

    /// DINOv3's tokens for the prepared picture resized (Lanczos) to `size`: [1, 5 + (size/16)², 1024].
    public func condition(_ prepared: (rgb: [UInt8], side: Int), size: Int) throws -> MLXArray {
        let resized = PILResample.resize(prepared.rgb, width: prepared.side, height: prepared.side, toWidth: size, toHeight: size, filter: .lanczos)
        let pixels = MLXArray(resized.map { Float($0) / 255 }).reshaped([1, size, size, 3])
        let dino = try network("dinov3") { try IdolDINOv3.load(folder: try dinoFolder(), dtype: .float32) }
        let tokens = dino.trellisTokens(pixels)
        eval(tokens)
        return tokens
    }

    // MARK: The pipeline

    func sampler(_ params: Trellis2PipelineConfig.SamplerParams, steps: Int, guidance: Float?) -> Trellis2Sampler {
        Trellis2Sampler(steps: steps, guidance: guidance ?? params.guidance, rescale: params.rescale, interval: params.interval,
                        rescaleT: params.rescaleT)
    }

    /// The occupied cells of the decoded structure, at `resolution` (64, or 32 by max pooling), in x, y, z order.
    func structureCoords(_ logits: MLXArray, resolution: Int) -> [Int32] {
        let occupied = (logits.reshaped([64, 64, 64]) .> 0).asType(.uint8)
        eval(occupied)
        let cells = occupied.asArray(UInt8.self)
        let ratio = 64 / resolution
        var coords = [Int32]()
        for x in 0 ..< resolution {
            for y in 0 ..< resolution {
                for z in 0 ..< resolution {
                    var any = false
                    outer: for dx in 0 ..< ratio {
                        for dy in 0 ..< ratio {
                            for dz in 0 ..< ratio where cells[((x * ratio + dx) * 64 + y * ratio + dy) * 64 + z * ratio + dz] != 0 {
                                any = true
                                break outer
                            }
                        }
                    }
                    if any { coords += [Int32(x), Int32(y), Int32(z)] }
                }
            }
        }
        return coords
    }

    func normalize(_ x: MLXArray, mean: [Float], std: [Float], inverse: Bool) -> MLXArray {
        let m = MLXArray(mean), s = MLXArray(std)
        return inverse ? x * s + m : (x - m) / s
    }

    public func generateMesh(
        _ request: FamilyRequest, output: URL, phase: (MeshPhase) -> Void, progress: (Int, Int) -> Void, isCancelled: () -> Bool
    ) throws -> GeneratedMesh {
        try Self.validate(request)
        let pipeline = request.mode ?? "1024_cascade"
        let steps = request.steps
        let guidance: Float? = request.guidance > 0 ? Float(request.guidance) : nil
        phase(.segmenting)
        let prepared = try preparedOverride ?? prepare(try IdolPicture.load(request.imagePath!))
        if isCancelled() { throw GenerationError.cancelled }

        phase(.encoding)
        let cond512 = try condition(prepared, size: 512)
        let cond1024 = pipeline == "512" ? nil : try condition(prepared, size: 1024)
        release()
        inspect?("cond512", cond512)
        if isCancelled() { throw GenerationError.cancelled }

        let keys = MLXRandom.split(key: MLXRandom.key(UInt64(truncatingIfNeeded: request.seed)), into: 4)
        let cascade = pipeline.hasSuffix("cascade")
        let passes = cascade ? 4 : 3
        phase(.denoising(total: passes * steps))
        var done = 0
        func stepped(_ step: Int, _ total: Int) { progress(done + step, passes * steps) }

        // 1. The sparse structure.
        let ssFlow = try network("ss_flow") { try Trellis2FlowModel.load(try base("sparse_structure_flow_model")) }
        let r = ssFlow.config.resolution
        var gridCoords = [Int32]()
        for x in 0 ..< r { for y in 0 ..< r { for z in 0 ..< r { gridCoords += [Int32(x), Int32(y), Int32(z)] } } }
        let ssRope = trellis2Rope(coords: gridCoords, headDim: ssFlow.config.headDim)
        let ssNoise = noiseOverride["structure"] ?? MLXRandom.normal([1, r * r * r, ssFlow.config.inChannels], key: keys[0])
        let zs = try sampler(config.structure, steps: steps, guidance: guidance).run(
            noise: ssNoise, cond: cond512, model: { x, t, c in ssFlow(x, t: t, cond: c, rope: ssRope) },
            progress: stepped, isCancelled: isCancelled)
        done += steps
        release()
        inspect?("z_s", zs)
        let ssDecoder = try network("ss_dec") { try Trellis2StructureDecoder.load(try structureDecoderBase()) }
        let logits = ssDecoder(zs.reshaped([1, r, r, r, ssFlow.config.inChannels]))
        eval(logits)
        release()
        let ssResolution = pipeline == "1024" ? 64 : 32
        let derived = structureCoords(logits, resolution: ssResolution)
        if let recorded = coordsOverride["structure"] {
            Emitter.shared.log("[trellis2] structure: \(derived.count / 3) voxels; the recording's \(recorded.count / 3) used")
        }
        let coords = coordsOverride["structure"] ?? derived
        guard !coords.isEmpty else { throw Trellis2Error.empty }
        if isCancelled() { throw GenerationError.cancelled }

        // 2. The shape latent (at 512 first in a cascade, then on the subdivided structure).
        func sampleShape(_ key: String, grid: Trellis2Grid, cond: MLXArray, noiseKey: MLXArray, name: String) throws -> MLXArray {
            let flow = try network(key) { try Trellis2FlowModel.load(try base(key)) }
            let rope = trellis2Rope(coords: grid.coords, headDim: flow.config.headDim)
            let noise = noiseOverride[name] ?? MLXRandom.normal([1, grid.count, flow.config.inChannels], key: noiseKey)
            let out = try sampler(config.shape, steps: steps, guidance: guidance).run(
                noise: noise, cond: cond, model: { x, t, c in flow(x, t: t, cond: c, rope: rope) },
                progress: stepped, isCancelled: isCancelled)
            done += steps
            release()
            return normalize(out[0], mean: config.shapeMean, std: config.shapeStd, inverse: true)
        }
        var resolution: Int
        var grid = Trellis2Grid(coords: coords)
        var shapeLatent: MLXArray
        switch pipeline {
        case "512":
            shapeLatent = try sampleShape("shape_slat_flow_model_512", grid: grid, cond: cond512, noiseKey: keys[1], name: "shape")
            resolution = 512
        case "1024":
            shapeLatent = try sampleShape("shape_slat_flow_model_1024", grid: grid, cond: cond1024!, noiseKey: keys[1], name: "shape")
            resolution = 1024
        default:
            let low = try sampleShape("shape_slat_flow_model_512", grid: grid, cond: cond512, noiseKey: keys[1], name: "shape_lr")
            inspect?("shape_lr", low)
            let decoder = try network("shape_dec") { try Trellis2SparseDecoder.load(try base("shape_slat_decoder"), shape: true) }
            let fine = try decoder.upsample(Trellis2SparseTensor(feats: low, grid: grid), times: 4)
            release()
            let target = pipeline == "1536_cascade" ? 1536 : 1024
            var hr = target
            var unique: [Int32]
            repeat {
                let cells = hr / 16
                var set = Set<Int64>()
                for i in 0 ..< fine.count {
                    let q = (0 ..< 3).map { Int64((Double(fine.coords[3 * i + $0]) + 0.5) / 512 * Double(cells)) }
                    set.insert(q[0] << 42 | q[1] << 21 | q[2])
                }
                unique = set.sorted().flatMap { [Int32($0 >> 42), Int32($0 >> 21 & 0x1F_FFFF), Int32($0 & 0x1F_FFFF)] }
                if unique.count / 3 < 49152 || hr == 1024 { break }
                hr -= 128
            } while true
            resolution = hr
            inspect?("fine_count", MLXArray(Int32(unique.count / 3)))
            if let recorded = coordsOverride["fine"] {
                Emitter.shared.log("[trellis2] cascade: \(unique.count / 3) voxels; the recording's \(recorded.count / 3) used")
                unique = recorded
            }
            grid = Trellis2Grid(coords: unique)
            shapeLatent = try sampleShape("shape_slat_flow_model_1024", grid: grid, cond: cond1024!, noiseKey: keys[2], name: "shape")
        }
        eval(shapeLatent)
        inspect?("shape", shapeLatent)
        if isCancelled() { throw GenerationError.cancelled }

        // 3. The texture latent, on the shape's voxels, with the normalized shape latent beside the noise.
        let texKey = pipeline == "512" ? "tex_slat_flow_model_512" : "tex_slat_flow_model_1024"
        let texFlow = try network(texKey) { try Trellis2FlowModel.load(try base(texKey)) }
        let texRope = trellis2Rope(coords: grid.coords, headDim: texFlow.config.headDim)
        let shapeNormalized = normalize(shapeLatent, mean: config.shapeMean, std: config.shapeStd, inverse: false).expandedDimensions(axis: 0)
        let texNoise = noiseOverride["texture"]
            ?? MLXRandom.normal([1, grid.count, texFlow.config.inChannels - shapeLatent.dim(1)], key: keys[3])
        let texCond = pipeline == "512" ? cond512 : cond1024!
        let texOut = try sampler(config.texture, steps: steps, guidance: nil).run(
            noise: texNoise, cond: texCond,
            model: { x, t, c in
                let joined = concatenated([x, MLX.broadcast(shapeNormalized, to: [x.dim(0)] + Array(shapeNormalized.shape.dropFirst()))], axis: -1)
                return texFlow(joined, t: t, cond: c, rope: texRope)
            },
            progress: stepped, isCancelled: isCancelled)
        release()
        let texLatent = normalize(texOut[0], mean: config.textureMean, std: config.textureStd, inverse: true)
        eval(texLatent)
        inspect?("tex", texLatent)
        if isCancelled() { throw GenerationError.cancelled }

        // 4. Decoding: the shape (predicting the subdivisions), then the texture along the same ones.
        phase(.decoding)
        let shapeDecoder = try network("shape_dec") { try Trellis2SparseDecoder.load(try base("shape_slat_decoder"), shape: true) }
        let shapeOut = try shapeDecoder(Trellis2SparseTensor(feats: shapeLatent, grid: grid))
        let finest = shapeOut.grid
        let h = shapeOut.feats
        let dual = 2 * sigmoid(h[0..., 0 ..< 3]) - 0.5
        let intersected = (h[0..., 3 ..< 6] .> 0).asType(.uint8)
        let split = softplus(h[0..., 6])
        eval(dual, intersected, split)
        release()
        let texDecoder = try network("tex_dec") { try Trellis2SparseDecoder.load(try base("tex_slat_decoder"), shape: false) }
        let texVoxels = try texDecoder(Trellis2SparseTensor(feats: texLatent, grid: grid))
        let attributes = texVoxels.feats * 0.5 + 0.5
        eval(attributes)
        release()
        grid.releaseMaps()
        inspect?("attributes", attributes)
        guard texVoxels.grid === finest else { throw Trellis2Error.unsupported("texture voxels off the shape's grid") }

        phase(.saving)
        let decoded = Trellis2Decoded(
            coords: finest.coords, dual: dual.asArray(Float.self), intersected: intersected.asArray(UInt8.self),
            splitWeight: split.asArray(Float.self), attributes: attributes.asArray(Float.self), channels: attributes.dim(1),
            resolution: resolution)
        if let folder = ProcessInfo.processInfo.environment["TRELLIS2_DUMP"] {
            try decoded.save(to: URL(fileURLWithPath: folder).appending(path: output.deletingPathExtension().lastPathComponent + ".decoded.safetensors"))
        }
        if isCancelled() { throw GenerationError.cancelled }
        let written = try decoded.export(faces: request.faces ?? Self.defaultFaces, textureSize: request.textureSize ?? Self.defaultTextureSize,
                                         to: output)
        return GeneratedMesh(discs: 0, gaussians: 0, bytes: written.bytes, faces: written.faces, vertices: written.vertices)
    }
}

/// What the decoders give the export: the finest voxels, the shape decoder's dual vertices, intersection flags and
/// split weights, the texture decoder's attributes.
public struct Trellis2Decoded {
    public var coords: [Int32]
    public var dual: [Float]
    public var intersected: [UInt8]
    public var splitWeight: [Float]
    public var attributes: [Float]
    public var channels: Int
    public var resolution: Int

    /// For `turbo-engine trellis2-export`: the export alone, again, from a saved decoding.
    public func save(to url: URL) throws {
        let n = coords.count / 3
        try MLX.save(arrays: [
            "coords": MLXArray(coords).reshaped([n, 3]), "dual": MLXArray(dual).reshaped([n, 3]),
            "intersected": MLXArray(intersected).reshaped([n, 3]), "split": MLXArray(splitWeight),
            "attributes": MLXArray(attributes).reshaped([n, channels]), "resolution": MLXArray([Int32(resolution)]),
        ], url: url)
    }

    public static func load(_ url: URL) throws -> Trellis2Decoded {
        let a = try loadArrays(url: url)
        let attributes = a["attributes"]!
        return Trellis2Decoded(
            coords: a["coords"]!.asType(.int32).asArray(Int32.self), dual: a["dual"]!.asArray(Float.self),
            intersected: a["intersected"]!.asType(.uint8).asArray(UInt8.self), splitWeight: a["split"]!.asArray(Float.self),
            attributes: attributes.asArray(Float.self), channels: attributes.dim(1),
            resolution: Int(a["resolution"]!.asArray(Int32.self)[0]))
    }

    /// The GLB: the dual grid's mesh turned to agree and face out, decimated to `faces`, repaired, unwrapped, baked.
    public func export(faces: Int, textureSize: Int, to output: URL) throws -> Trellis2MeshBuilder.Written {
        func log(_ s: String) { Emitter.shared.log("[trellis2] " + s) }
        var started = Date()
        func lap(_ what: String, _ mesh: Trellis2TriangleMesh? = nil) {
            let counts = mesh.map { ": \($0.vertexCount) vertices, \($0.faceCount) faces" } ?? ""
            log(what + counts + String(format: " (%.1f s)", Date().timeIntervalSince(started)))
            started = Date()
        }
        var mesh = Trellis2MeshBuilder.dualGrid(coords: coords, dual: dual, intersected: intersected, splitWeight: splitWeight,
                                                resolution: resolution)
        lap("dual grid", mesh)
        log("  " + Trellis2MeshBuilder.topology(mesh))
        if ProcessInfo.processInfo.environment["TRELLIS2_KEEP_HIDDEN"] == nil {
            mesh = Trellis2MeshBuilder.removeHidden(mesh)
            lap("hidden surfaces removed", mesh)
        }
        mesh = Trellis2MeshBuilder.orient(mesh)
        lap("oriented")
        mesh = Trellis2MeshBuilder.simplify(mesh, target: faces)
        lap("decimated", mesh)
        log("  " + Trellis2MeshBuilder.topology(mesh))
        mesh = Trellis2MeshBuilder.repair(mesh)
        lap("repaired", mesh)
        log("  " + Trellis2MeshBuilder.topology(mesh))
        if ProcessInfo.processInfo.environment["TRELLIS2_STOP_BEFORE_UV"] != nil { throw GenerationError.cancelled }
        let unwrapped = try Trellis2MeshBuilder.unwrap(mesh, resolution: textureSize)
        lap("unwrapped (\(unwrapped.positions.count / 3) vertices)")
        var voxels = Trellis2AttributeVoxels(coords: coords, attributes: attributes, channels: channels, resolution: resolution)
        if ProcessInfo.processInfo.environment["TRELLIS2_NO_PROJECTION"] == nil {
            voxels.surface = zip(coords, dual).map { Float($0) + $1 }
        }
        let written = try Trellis2MeshBuilder.writeGLB(unwrapped, voxels: voxels, textureSize: textureSize, to: output)
        lap("baked and written (\(written.bytes) bytes)")
        return written
    }
}
