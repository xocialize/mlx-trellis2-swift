import Foundation
import MLX
import MLXToolKit
import MLXServeCore
import MLXBiRefNet
import Trellis2Kit
import TRELLIS2

// Engine-driven GPU end-to-end driver (mlx-swift-integration Stage-2 step 7).
//
// Drives the TRELLIS.2 image→3D package THROUGH `MLXServeEngine` — the real coordinator path:
//   register (license gate C7/C8 + device eligibility C10) → prepare (memory admission, timed)
//   → run (timed) → decode the `Mesh`/GLB artifact → write it + report engine-charged footprint.
// Proves the engine integration without the Xcode app. Real weights on the GPU stream (~10 min @512).
//
// Run DETACHED (nohup … & disown) — heavy GPU. Default device = GPU (the package's own weight loads
// pin the CPU stream internally per the Metal-watchdog lesson).
//
// Env:
//   IMG          input PNG/JPEG (required)
//   STRUCTURE_GATE=off  disable the card-collapse reseed gate (AB-T-0754); STRUCTURE_GATE_THRESHOLD / _RETRIES tune it
//   WEIGHTS_DIR  consolidated weights root (the trellis2-consolidate OUT dir) for pre-publish validation
//   OUT_GLB      output GLB path (default ./out_mesh_engine.glb)
//   HR_RES       512 (default) / 1024 / 1536
//   EXTRA_VIEWS  comma-separated PNG/JPEG paths passed as `additionalViews` (multi-view conditioning)
//   EXTRA_VIEWS_SCOPE  all (default) / texture — `additionalViewsScope`: which stages the views condition
//   PROGRESS=1     bind a RunProgress sink, as Gaea's plugin kit does, and print each report.
//   STAGE_PEAKS=1  per-stage memory: MLX GPU peak and phys_footprint peak inside each pipeline stage, plus
//                  MLX active memory at its end; printed as a table and written to <OUT_GLB>.stages.json
//   DECODE_LOW_MEMORY=1  low-memory decode (Trellis2Configuration.lowMemoryDecode): byte-identical, lower peak
//   DUMP_DECODER_INPUTS=<dir>  save each decoder's input (latent, coords, tex guide masks) as
//                  <dir>/shape.safetensors and <dir>/tex.safetensors, for offline decoder work (decodeprobe)

setvbuf(stdout, nil, _IONBF, 0)
func gb(_ bytes: UInt64) -> String { String(format: "%.2f GB", Double(bytes) / 1e9) }

// phys_footprint peak sampler — the admission-basis measurement (manifest re-baseline).
func physFootprintGB() -> Double {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Double(info.phys_footprint) / 1e9 : 0
}
nonisolated(unsafe) var peakPhys = 0.0
let physTimer = DispatchSource.makeTimerSource(queue: DispatchQueue(label: "phys"))
physTimer.schedule(deadline: .now(), repeating: .milliseconds(200))
nonisolated(unsafe) var stagePhys = 0.0   // phys peak since the last stage mark (STAGE_PEAKS)
physTimer.setEventHandler { let p = physFootprintGB(); peakPhys = max(peakPhys, p); stagePhys = max(stagePhys, p) }
physTimer.resume()

// STAGE_PEAKS=1: per-stage memory (AB-R-1310). Each mark closes the stage that just ended: the MLX peak
// and the sampled phys peak since the previous mark, then both reset. "pre" closes everything before
// generate (weight loads, matting, DINOv3 conditioning). The run's whole GPU peak is the max over stages.
struct StageMem { let name: String; let gpuPeak: Double; let activeEnd: Double; let cacheEnd: Double; let physPeak: Double; let physEnd: Double; let t: Double }
nonisolated(unsafe) var stageMems: [StageMem] = []
nonisolated(unsafe) var stageT0 = Date()
let stagePeaksOn = ProcessInfo.processInfo.environment["STAGE_PEAKS"] == "1"
if stagePeaksOn {
    Memory.peakMemory = 0; stagePhys = physFootprintGB(); stageT0 = Date()
    Trellis2Pipeline.stageHook = { name in
        let now = physFootprintGB()
        stageMems.append(StageMem(name: name, gpuPeak: Double(Memory.peakMemory) / 1e9,
                                  activeEnd: Double(Memory.activeMemory) / 1e9, cacheEnd: Double(Memory.cacheMemory) / 1e9,
                                  physPeak: max(stagePhys, now), physEnd: now, t: -stageT0.timeIntervalSinceNow))
        Memory.peakMemory = 0; stagePhys = now; stageT0 = Date()
    }
}

if let dumpDir = ProcessInfo.processInfo.environment["DUMP_DECODER_INPUTS"] {
    try? FileManager.default.createDirectory(atPath: dumpDir, withIntermediateDirectories: true)
    Trellis2Pipeline.decoderInputHook = { name, x, masks in
        var arrays: [String: MLXArray] = ["feats": x.feats, "coords": x.coords]
        for (i, m) in (masks ?? []).enumerated() { arrays["mask\(i)"] = m }
        do { try MLX.save(arrays: arrays, url: URL(fileURLWithPath: "\(dumpDir)/\(name).safetensors")) }
        catch { print("DUMP_DECODER_INPUTS: \(name) failed: \(error)") }
    }
}

let env = ProcessInfo.processInfo.environment
let here = FileManager.default.currentDirectoryPath
guard let imgPath = env["IMG"], let pngData = FileManager.default.contents(atPath: imgPath) else {
    fatalError("set IMG=<png/jpeg> to a readable input image")
}
let outGLB = env["OUT_GLB"] ?? "\(here)/out_mesh_engine.glb"
func imageFormat(_ path: String) -> Image.Format {
    path.lowercased().hasSuffix(".jpg") || path.lowercased().hasSuffix(".jpeg") ? .jpeg : .png
}
let image = Image(format: imageFormat(imgPath), data: pngData)
let extraViews: [Image] = (env["EXTRA_VIEWS"] ?? "").split(separator: ",").map { String($0) }.map { path in
    guard let data = FileManager.default.contents(atPath: path) else { fatalError("EXTRA_VIEWS: cannot read \(path)") }
    return Image(format: imageFormat(path), data: data)
}

print("================ TRELLIS.2 image→3D · ENGINE-DRIVEN e2e ================")
print("Built with DINOv3.")   // C7 attribution obligation (DINOv3 conditioner)
print("[engine] input image: \(imgPath)")
if !extraViews.isEmpty {
    print("[engine] additional views (scope \(env["EXTRA_VIEWS_SCOPE"] ?? "all")): \(env["EXTRA_VIEWS"]!)")
}

let engine = MLXServeEngine()   // .permissiveOnly runs the two-layer license gate at register
print("[engine] device budget: \(gb(await engine.memory.budgetBytes)) | available \(gb(await engine.memory.availableBytes))")

do {
    let weightsOverride = env["WEIGHTS_DIR"].map { URL(fileURLWithPath: $0) }
    if let w = weightsOverride { print("[engine] weights override: \(w.path)") }
    // Full-workflow stage-timing profile (BENCHMARKS.md). The package writes one flat JSON
    // record here + logs a `JSON {…}` line; we read it back below and dump a stage table.
    let metricsPath = env["METRICS_JSON"] ?? "\(here)/trellis2_metrics.json"
    print("[engine] metrics → \(metricsPath)")
    // SDPA precision A/B knobs (fp32|fp16|bf16): HR_SDPA = the CFG shape SLat flows,
    // TEX_SDPA = the CFG-free tex flow. Unset = fp32 (the pre-knob behavior).
    if let v = env["HR_SDPA"] { print("[engine] slat CFG SDPA: \(v)") }
    if let v = env["TEX_SDPA"] { print("[engine] tex SDPA: \(v)") }
    let steps = env["STEPS"].flatMap { Int($0) } ?? 12
    if steps != 12 { print("[engine] sampler steps: \(steps)") }
    // CFG-cost experiment knobs (shape SLat flows): interval "lo,hi" + vNeg cache stride.
    if let v = env["SLAT_CFG_INTERVAL"] { print("[engine] slat CFG interval: \(v)") }
    if let v = env["SLAT_NEG_EVERY"] { print("[engine] slat CFG neg-every: \(v)") }
    if let v = env["MAX_HR_TOKENS"] { print("[engine] HR token cap override: \(v)") }

    // Foreground matting hook (T0.4), composed the way the app does it: BiRefNet registered as a
    // second package, prepared, and injected as the Trellis2Matting closure. Default ON — raw
    // (no-usable-alpha) inputs otherwise leak background slabs/color shifts into the mesh
    // (BENCHMARKS.md corpus validation). MATTING=off restores the old raw-input behavior.
    // Pre-matted RGBA inputs skip the hook per upstream has_alpha, so leaving it on is free there.
    var matting: Trellis2Matting? = nil
    var mattePkgID: PackageID? = nil
    if env["MATTING"]?.lowercased() != "off" {
        // BiRefNet's file is passed directly: the engine stamps its own store's root over the configuration's, and binding
        // a store here would write install markers for weights that came from WEIGHTS_DIR. Default: the Gaea plugin's folder.
        let modelsRoot = env["MODELS_ROOT"].map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? URL.applicationSupportDirectory.appending(path: "MLXEngine/Models", directoryHint: .isDirectory)
        let store = ModelStore(root: modelsRoot), repo = "mlx-community/BiRefNet-fp16"
        let weights = [store.snapshotDirectory(for: repo, revision: nil), store.directory(for: repo)]
            .compactMap { $0?.appending(path: "model.safetensors") }
            .first { FileManager.default.fileExists(atPath: $0.path) }
        guard let weights else { fatalError("no \(repo) under \(modelsRoot.path): set MODELS_ROOT, or MATTING=off") }
        let matteID = try await engine.register(BiRefNetPackage.registration,
                                                configuration: BiRefNetConfiguration(fastWeightsURL: weights))
        mattePkgID = matteID
        let tMat = Date()
        _ = try await engine.prepare(.matting, package: matteID)
        print(String(format: "[engine] matting: BiRefNet prepared in %.1fs (MATTING=off to disable) | phys %.2f GB",
                     -tMat.timeIntervalSinceNow, physFootprintGB()))
        matting = { image in
            let resp = try await engine.run(MattingRequest(image: image), package: matteID)
            guard let m = resp as? MattingResponse else { fatalError("unexpected matting response \(type(of: resp))") }
            // MATTE_OUT=<png>: keep the matte the package used (the reference for `pixal3deval --original`'s REF_ALPHA)
            if let p = env["MATTE_OUT"] { try m.matte.data.write(to: URL(fileURLWithPath: p)) }
            return m.matte
        }
    } else {
        print("[engine] matting: OFF (raw inputs — background may leak into the mesh)")
    }

    // Per-request overrides (AB-A-0263): META='{"seed":7,"yUp":true,"atlasSize":2048,"pbrMaps":true}'.
    let metaData: MetaData = try env["META"].map { try JSONDecoder().decode(MetaData.self, from: Data($0.utf8)) } ?? [:]
    if !metaData.isEmpty { print("[engine] request metaData: \(env["META"]!)") }
    // The lane accepts the requested atlas (its charge follows maxAtlasSize on res512).
    let maxAtlas: Int = { if case .int(let a)? = metaData["atlasSize"] { return max(1024, a) }; return 1024 }()

    // Registered as a LANE pinned to the requested tier (AB-A-0262) — the shape a per-lane host
    // (Gaea) uses — so prepare() is charged that tier's declared footprint.
    let hrRes = env["HR_RES"].flatMap { Int($0) } ?? 512
    let mode: Mode = hrRes == 1024 ? ImageTo3DContract.res1024
                   : hrRes == 1536 ? ImageTo3DContract.res1536 : ImageTo3DContract.res512
    // PIXAL3D_ONLY=1 registers the Pixal3D lane as its own package (contract 1.64.0, AB-A-0284) under id "pixal3d"
    let pixal3dLane = env["PIXAL3D_ONLY"] == "1"
    let pkgID = try await engine.register(pixal3dLane ? Pixal3DPackage.registration : Trellis2Package.registration,
                                          configuration: Trellis2Configuration(
                                              defaultMode: mode, tierCeiling: mode, maxAtlasSize: maxAtlas,
                                              weightsRootOverride: weightsOverride,
                                              steps: steps,
                                              unwrapBackend: env["UNWRAP_BACKEND"],
                                              metricsPath: metricsPath,
                                              slatCfgAttention: env["HR_SDPA"],
                                              texAttention: env["TEX_SDPA"],
                                              slatCfgInterval: env["SLAT_CFG_INTERVAL"],
                                              slatCfgNegEvery: env["SLAT_NEG_EVERY"].flatMap { Int($0) },
                                              maxHRTokens: env["MAX_HR_TOKENS"].flatMap { Int($0) },
                                              additionalViewsScope: env["EXTRA_VIEWS_SCOPE"],
                                              matting: matting,
                                              pixal3dWeightsDir: env["PIXAL3D_WEIGHTS"].map { URL(fileURLWithPath: $0) },
                                              pixal3dOnly: env["PIXAL3D_ONLY"] == "1" ? true : nil,
                                              pixal3dMultiView: env["PIXAL3D_MV"] == "1" ? true : nil,
                                              flowWeightsBF16: env["FLOW_WEIGHTS"] == "bf16" ? true : nil,
                                              lowMemoryDecode: env["DECODE_LOW_MEMORY"] == "1" ? true : nil,
                                              structureGate: env["STRUCTURE_GATE"]?.lowercased() == "off" ? false : nil,
                                              structureGateThreshold: env["STRUCTURE_GATE_THRESHOLD"].flatMap(Double.init),
                                              structureGateRetries: env["STRUCTURE_GATE_RETRIES"].flatMap(Int.init)),
                                          id: pixal3dLane ? PackageID(Pixal3DPackage.suggestedID) : nil)
    print("[engine] registered packageID=\(pkgID) | backers(imageTo3D)=\(await engine.packages(for: .imageTo3D))")
    let laneConfig = Trellis2Configuration(defaultMode: mode, tierCeiling: mode, maxAtlasSize: maxAtlas,
                                           maxHRTokens: env["MAX_HR_TOKENS"].flatMap { Int($0) })
    print(String(format: "[engine] declared for the %@ lane: resident %.2f GB + activation %.2f GB (HR token bound %@)",
                 mode.rawValue, Double(laneConfig.residentBytesHint ?? 0) / 1e9,
                 Double(laneConfig.peakActivationBytesHint ?? 0) / 1e9,
                 laneConfig.hrTokenBound.map(String.init) ?? "n/a"))

    let tLoad = Date()
    _ = try await engine.prepare(.imageTo3D, package: pkgID)
    let afterLoad = await engine.memory
    print(String(format: "[engine] prepare OK in %.1fs | charged %@ | resident %@ / budget %@ | phys %.2f GB",
                 -tLoad.timeIntervalSinceNow, gb(afterLoad.residents[.imageTo3D] ?? 0),
                 gb(afterLoad.residentBytes), gb(afterLoad.budgetBytes), physFootprintGB()))

    print("[engine] tier: \(mode.rawValue)")

    // Contract 1.64.0 typed cameras: CAMERA_FOV=<deg> (single view) or CAMERAS_JSON=[{"fovXDegrees":…,
    // "cameraToWorld":[16]}…] (one per view); FRAME=front|world.
    var cameras: [ImageTo3DCamera]? = env["CAMERA_FOV"].flatMap(Double.init).map { [ImageTo3DCamera(fovXDegrees: $0)] }
    if let j = env["CAMERAS_JSON"] { cameras = try JSONDecoder().decode([ImageTo3DCamera].self, from: Data(j.utf8)) }
    let request = ImageTo3DRequest(image: image, additionalViews: extraViews.isEmpty ? nil : extraViews,
                                   mode: mode, cameras: cameras, frame: env["FRAME"].map { ImageTo3DFrame(rawValue: $0) },
                                   metaData: metaData)

    let tRun = Date()
    // PROGRESS=1: bind a RunProgress sink (what Gaea's plugin kit does) and print every report with its time.
    let progressStart = Date()
    let response = ProcessInfo.processInfo.environment["PROGRESS"] == "1"
        ? try await RunProgress.$sink.withValue({ r in
            let parts = [r.stage.map { "stage \($0)/\(r.totalStages ?? 0)" }, r.step.map { "step \($0)/\(r.totalSteps ?? 0)" }].compactMap { $0 }
            print(String(format: "[progress] %7.1fs ", -progressStart.timeIntervalSinceNow) + r.phase.rawValue + (parts.isEmpty ? "" : " " + parts.joined(separator: " ")))
        }) { try await engine.run(request, package: pkgID) }
        : try await engine.run(request, package: pkgID)
    guard let resp = response as? ImageTo3DResponse else { fatalError("unexpected response \(type(of: response))") }
    try resp.mesh.data.write(to: URL(fileURLWithPath: outGLB))
    if let cam = resp.camera {
        print("[engine] response camera: fov \(cam.fovXDegrees ?? -1)° frame \(resp.frame?.rawValue ?? "nil") "
              + "c2w \(cam.cameraToWorld ?? [])")
        // RESPONSE_JSON (default <OUT_GLB>.response.json): the returned camera and frame as a host gets
        // them, for `pixal3deval --original` (AB-A-0395).
        let respPath = env["RESPONSE_JSON"] ?? outGLB + ".response.json"
        let obj: [String: Any] = ["camera": ["fovXDegrees": cam.fovXDegrees.map { $0 as Any } ?? NSNull(),
                                             "cameraToWorld": cam.cameraToWorld ?? []],
                                  "frame": resp.frame.map { $0.rawValue as Any } ?? NSNull()]
        try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: respPath))
    }
    // RUNS=N repeats the same request in this process (flows cached) and reports whether every GLB
    // is byte-identical to the first — the in-process half of the determinism check.
    let runs = env["RUNS"].flatMap { Int($0) } ?? 1
    if runs > 1 {
        for i in 2 ... runs {
            let again = try await engine.run(request, package: pkgID)
            guard let r = again as? ImageTo3DResponse else { fatalError("unexpected response") }
            try r.mesh.data.write(to: URL(fileURLWithPath: outGLB + ".run\(i).glb"))
            print("[engine] repeat \(i): \(r.mesh.data.count) bytes, identical to run 1: \(r.mesh.data == resp.mesh.data)")
        }
    }

    let gpuPeakRun = stagePeaksOn ? max(stageMems.map(\.gpuPeak).max() ?? 0, Double(Memory.peakMemory) / 1e9)
                                  : Double(Memory.peakMemory) / 1e9
    print(String(format: "[engine] run OK in %.0fs | GPU peak %.2f GB | peak phys %.2f GB",
                 -tRun.timeIntervalSinceNow, gpuPeakRun, peakPhys))
    if stagePeaksOn {
        print("================ STAGE MEMORY (GB; peak inside the stage, active/phys at its end) ================")
        print("  stage          secs   gpuPeak  activeEnd  cacheEnd  physPeak  physEnd")
        for m in stageMems {
            print(String(format: "  %-12@ %6.1f   %7.2f  %9.2f  %8.2f  %8.2f  %7.2f",
                         m.name as NSString, m.t, m.gpuPeak, m.activeEnd, m.cacheEnd, m.physPeak, m.physEnd))
        }
        let rows = stageMems.map { ["stage": $0.name, "seconds": $0.t, "gpu_peak_gb": $0.gpuPeak, "active_end_gb": $0.activeEnd,
                                    "cache_end_gb": $0.cacheEnd, "phys_peak_gb": $0.physPeak, "phys_end_gb": $0.physEnd] as [String: Any] }
        try JSONSerialization.data(withJSONObject: ["stages": rows, "gpu_peak_gb": gpuPeakRun, "phys_peak_gb": peakPhys],
                                   options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: outGLB + ".stages.json"))
    }
    // Post-run resident: the tier's lazily loaded flow DiTs are cached now; drop MLX's buffer pool
    // so phys shows what stays resident between jobs (BiRefNet included).
    MLX.Memory.clearCache()
    print(String(format: "[engine] post-run resident phys (cache cleared) %.2f GB", physFootprintGB()))
    print("[engine] mesh: verts=\(resp.mesh.vertexCount ?? -1) faces=\(resp.mesh.faceCount ?? -1) "
        + "vertexColors=\(resp.mesh.hasVertexColors) bytes=\(resp.mesh.data.count)")
    print("[engine] engine-charged footprint(imageTo3D)=\(gb((await engine.memory).residents[.imageTo3D] ?? 0))")
    print("[engine] wrote GLB → \(outGLB)")

    // Dump the stage-timing profile (the point of this harness): stages sorted by cost,
    // each with its share of the end-to-end wall clock. Measure before optimizing.
    if let data = FileManager.default.contents(atPath: metricsPath),
       let rec = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] {
        let e2e = (rec["e2e_total_s"] as? Double) ?? 0
        print("================ STAGE PROFILE (e2e \(String(format: "%.1f", e2e))s) ================")
        let stages = rec.filter { $0.key.hasSuffix("_s") && $0.key != "e2e_total_s" && $0.key != "generate_total_s" }
            .compactMap { k, v -> (String, Double)? in (v as? Double).map { (k, $0) } }
            .sorted { $0.1 > $1.1 }
        for (k, s) in stages where s > 0.05 {
            let pct = e2e > 0 ? s / e2e * 100 : 0
            print(String(format: "  %-26@ %7.1fs  %5.1f%%", k as NSString, s, pct))
        }
        print("========================================================")
    } else {
        print("[engine] no metrics record at \(metricsPath)")
    }

    await engine.evict(.imageTo3D, package: pkgID)
    if let m = mattePkgID { await engine.evict(.matting, package: m) }
    print("[engine] evicted. resident now \(gb(await engine.memory.residentBytes))")
    print("================ DONE — engine path validated ================")
} catch {
    print("[engine] FAILED: \(error)")
    exit(1)
}
