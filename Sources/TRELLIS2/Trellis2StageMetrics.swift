import Foundation

/// Structured per-stage timing for one `Trellis2Pipeline.generate` call — the
/// full-workflow metrics harness (BENCHMARKS.md; UV-UNWRAP-METAL-PLAN.md).
///
/// All `*S` fields are wall-clock SECONDS, measured with `Date()` deltas whose
/// windows each END on an `MLX.eval(...)` barrier — MLX is lazy, so a delta only
/// measures a stage if completion is forced inside its window. Every timer here
/// brackets an existing eval in `generate()`/`MeshBake.run`; do NOT add a timer
/// without a matching barrier or its cost silently migrates to the next eval.
///
/// This is generate()-SCOPE only: DINOv3 conditioning and GLB export happen in
/// the package around generate() and are added to the flat record by the caller.
public struct BakeStageMetrics: Codable, Sendable {
    // sub-stage seconds (MeshBake.run)
    public var rawDualgridS = 0.0      // DualGridMesh.extract + raw-shell BVH build
    public var remeshS = 0.0           // remeshDualContouring
    public var simplifyS = 0.0         // QEM simplify to face budget (0 if under budget)
    public var unwrapS = 0.0           // uvUnwrapParallel / provenanceUnwrap
    public var rasterizeS = 0.0        // 5-pass jittered rasterize @2× supersample
    public var bakeSampleS = 0.0       // BVH closest-point remap + GridSample3d trilinear
    public var writeDownsampleS = 0.0  // supersample write + box-average down
    public var inpaintS = 0.0          // dilateInpaint to completion
    // counts
    public var rawFaces = 0
    public var remeshFaces = 0
    public var simplifyFaces = 0       // == remeshFaces when no simplify ran
    public var simplifyStage = "none"  // simplify(hardCeiling:) stage that met the target (AB-A-0265)
    public var simplifyDroppedComponents = 0
    public var simplifyDroppedFaces = 0
    public var finalFaces = 0
    public var charts = 0
    public var coveredTexelWrites = 0  // K (5-pass conservative)
    public var coverage: Float = 0     // texels filled before inpaint
    public var detail: DetailMapMetrics? = nil   // opt-in normal/AO maps; nil when none were baked

    public init() {}
}

/// Per-stage timing for one full generation (generate() scope).
public struct Trellis2StageMetrics: Codable, Sendable {
    public var tier = ""
    public var hrResolution = 0
    public var seed: UInt64 = 0
    public var backend = ""
    public var xatlasLane = "swift-vendored-parallel"   // BENCHMARKS.md hard rule: always state the lane
    public var stepsSS = 12            // FlowEulerSampler.sampleSS default
    public var stepsSLat = 12          // FlowEulerSampler.sampleSLat default
    public var slatCfgSdpa = "fp32"    // SDPA precision of the CFG shape flows (state-the-lane)
    public var texSdpa = "fp32"        // SDPA precision of the CFG-free tex flow
    public var slatCfgInterval = "0.6,1.0"   // CFG guidance interval of the shape flows
    public var slatNegEvery = 1        // CFG cache stride (1 = off, vNeg recomputed every CFG step)
    public var hrTokenCap = 49_152     // effective HR token cap (budget-derived; cascade only)

    // stage seconds (see generate() [1]..[7])
    public var ssSampleS = 0.0         // [1a] SS flow Euler sampler (fp32 CFG)
    public var ssDecodeS = 0.0         // [1b] SS decoder → occupancy coords @32³
    public var shapeSlatS = 0.0        // [2] shape SLat flow (LR pass on cascade, final on res512)
    public var upsampleRequantizeS: Double? = nil   // [2b] cascade only
    public var shapeSlatHrS: Double? = nil          // [2c] cascade only (HR shape flow)
    public var shapeDecodeS = 0.0      // [3] shape decoder → dual-grid voxels
    public var texSlatS: Double? = nil // [4] tex SLat flow (nil when texture off)
    public var texDecodeS: Double? = nil            // [5] tex decoder → base color
    public var meshbakeS = 0.0         // [6] MeshBake.run total
    public var yupS = 0.0              // [7] Y-up reorientation (negligible)

    // counts
    public var voxels32 = 0            // occupancy voxels @32³ (SS output)
    public var shapeTokens = 0         // LR SLat tokens
    public var hrTokens = 0            // HR SLat tokens (== shapeTokens on res512)
    public var decodedVoxels = 0       // shape decoder output voxel count
    /// Planarity of the 32³ structure coords (AB-T-0048, AB-R-0059 §Q3): smallest/largest
    /// axis extent, and smallest/largest principal standard deviation. A card-collapsed run
    /// shows near zero here, before the SLat flows and the decode; healthy runs ≈ 0.4 / 0.3.
    public var structMinMaxExtent: Double? = nil
    public var structPcaThinMajor: Double? = nil
    /// The structure gate (AB-T-0754): "off", "pass", "reseeded" or "exhausted"; the resamples it
    /// took; and the seed the returned mesh was made with (== `seed` unless reseeded).
    public var structureGate = "off"
    public var structureRetries = 0
    public var seedUsed: UInt64? = nil

    public var bake = BakeStageMetrics()

    public init() {}

    /// Sum of the generate()-scope stage timers (excludes DINO/GLB, added by the caller).
    public var generateTotalS: Double {
        ssSampleS + ssDecodeS + shapeSlatS + (upsampleRequantizeS ?? 0) + (shapeSlatHrS ?? 0)
            + shapeDecodeS + (texSlatS ?? 0) + (texDecodeS ?? 0) + meshbakeS + yupS
    }

    /// Flat `[String: Any]` record for JSONSerialization (sortedKeys) — the
    /// unwrapbench/bakeab house convention. The package merges DINO/GLB/total
    /// bookends + mesh/memory context on top before emitting the `JSON ` line.
    public func flatRecord() -> [String: Any] {
        var r: [String: Any] = [
            "tier": tier, "hr_resolution": hrResolution, "seed": seed, "backend": backend,
            "xatlas_lane": xatlasLane, "steps_ss": stepsSS, "steps_slat": stepsSLat,
            "slat_cfg_sdpa": slatCfgSdpa, "tex_sdpa": texSdpa,
            "slat_cfg_interval": slatCfgInterval, "slat_neg_every": slatNegEvery,
            "hr_token_cap": hrTokenCap,
            "ss_sample_s": ssSampleS, "ss_decode_s": ssDecodeS,
            "shape_slat_s": shapeSlatS, "shape_decode_s": shapeDecodeS,
            "meshbake_s": meshbakeS, "yup_s": yupS,
            "generate_total_s": generateTotalS,
            "voxels_32": voxels32, "shape_tokens": shapeTokens, "hr_tokens": hrTokens,
            "decoded_voxels": decodedVoxels,
            // bake sub-stages
            "bake_raw_dualgrid_s": bake.rawDualgridS, "bake_remesh_s": bake.remeshS,
            "bake_simplify_s": bake.simplifyS, "bake_unwrap_s": bake.unwrapS,
            "bake_rasterize_s": bake.rasterizeS, "bake_sample_s": bake.bakeSampleS,
            "bake_write_downsample_s": bake.writeDownsampleS, "bake_inpaint_s": bake.inpaintS,
            "bake_raw_faces": bake.rawFaces, "bake_remesh_faces": bake.remeshFaces,
            "bake_simplify_faces": bake.simplifyFaces, "bake_simplify_stage": bake.simplifyStage,
            "bake_simplify_dropped_components": bake.simplifyDroppedComponents,
            "bake_simplify_dropped_faces": bake.simplifyDroppedFaces, "bake_final_faces": bake.finalFaces,
            "bake_charts": bake.charts, "bake_covered_texel_writes": bake.coveredTexelWrites,
            "bake_coverage": bake.coverage,
        ]
        if let v = upsampleRequantizeS { r["upsample_requantize_s"] = v }
        if let v = shapeSlatHrS { r["shape_slat_hr_s"] = v }
        if let v = texSlatS { r["tex_slat_s"] = v }
        if let v = texDecodeS { r["tex_decode_s"] = v }
        if let v = structMinMaxExtent { r["struct_minmax_extent"] = v }
        if let v = structPcaThinMajor { r["struct_pca_thin_major"] = v }
        r["structure_gate"] = structureGate
        if structureGate != "off" { r["structure_retries"] = structureRetries }
        if let v = seedUsed { r["seed_used"] = v }
        if let d = bake.detail {   // only when detail maps were asked for (records stay as before otherwise)
            r["bake_tangents_s"] = d.tangentsS
            r["bake_normal_map_s"] = d.normalMapS
            r["bake_normal_map_texels"] = d.normalMapTexels
            r["bake_normal_map_ray_hit_frac"] = d.normalMapRayHitFrac
            r["bake_normal_map_flat_frac"] = d.normalMapFlatFrac
            r["bake_ao_map_s"] = d.aoMapS
            r["bake_ao_map_texels"] = d.aoMapTexels
            r["bake_ao_mean"] = d.aoMean
        }
        return r
    }
}

extension Trellis2StageMetrics {
    /// Planarity of a structure point set: `xyz` holds N points as x, y, z triples (the last
    /// three columns of the [N, 4] batch-x-y-z coords). Extents are max − min per axis, as the
    /// July oracle probe measured them; the PCA ratio is √(λmin/λmax) of the 3×3 covariance.
    public static func planarity(xyz: [Int32]) -> (minMaxExtent: Double, pcaThinMajor: Double)? {
        let n = xyz.count / 3
        guard n >= 2 else { return nil }
        var lo = [Double](repeating: .infinity, count: 3), hi = [Double](repeating: -.infinity, count: 3)
        var mean = [0.0, 0.0, 0.0]
        for i in 0 ..< n {
            for a in 0 ..< 3 {
                let v = Double(xyz[i * 3 + a])
                lo[a] = min(lo[a], v); hi[a] = max(hi[a], v); mean[a] += v
            }
        }
        for a in 0 ..< 3 { mean[a] /= Double(n) }
        let ext = (0 ..< 3).map { hi[$0] - lo[$0] }
        let ratio = ext.min()! / max(ext.max()!, 1e-12)
        var c = [[Double]](repeating: [0, 0, 0], count: 3)
        for i in 0 ..< n {
            let d = (0 ..< 3).map { Double(xyz[i * 3 + $0]) - mean[$0] }
            for a in 0 ..< 3 { for b in 0 ..< 3 { c[a][b] += d[a] * d[b] } }
        }
        for a in 0 ..< 3 { for b in 0 ..< 3 { c[a][b] /= Double(n - 1) } }
        let w = symmetricEigenvalues3(c)
        let pca = (max(w.min()!, 0)).squareRoot() / max(max(w.max()!, 0).squareRoot(), 1e-12)
        return (ratio, pca)
    }

    /// Eigenvalues of a symmetric 3×3 matrix, closed form (trigonometric method).
    static func symmetricEigenvalues3(_ m: [[Double]]) -> [Double] {
        let p1 = m[0][1] * m[0][1] + m[0][2] * m[0][2] + m[1][2] * m[1][2]
        if p1 == 0 { return [m[0][0], m[1][1], m[2][2]] }
        let q = (m[0][0] + m[1][1] + m[2][2]) / 3
        let p2 = (m[0][0] - q) * (m[0][0] - q) + (m[1][1] - q) * (m[1][1] - q) + (m[2][2] - q) * (m[2][2] - q) + 2 * p1
        let p = (p2 / 6).squareRoot()
        var b = m
        for a in 0 ..< 3 { for k in 0 ..< 3 { b[a][k] = (m[a][k] - (a == k ? q : 0)) / p } }
        let detB = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
            - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
            + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0])
        let r = max(-1, min(1, detB / 2))
        let phi = acos(r) / 3
        let e1 = q + 2 * p * cos(phi)
        let e3 = q + 2 * p * cos(phi + 2 * Double.pi / 3)
        return [e1, 3 * q - e1 - e3, e3]
    }

    /// Planarity of [N, 4] structure coords (batch, x, y, z).
    static func planarity(coordsBXYZ flat: [Int32]) -> (minMaxExtent: Double, pcaThinMajor: Double)? {
        var xyz = [Int32](); xyz.reserveCapacity(flat.count / 4 * 3)
        stride(from: 0, to: flat.count - 3, by: 4).forEach { xyz += [flat[$0 + 1], flat[$0 + 2], flat[$0 + 3]] }
        return planarity(xyz: xyz)
    }
}
