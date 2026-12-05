import Foundation
import MLX

/// The card-collapse gate (AB-T-0754). On a low-coverage picture (thin limbs or a pole, a lot of
/// white), TRELLIS.2 sometimes flattens the sparse structure into a sheet, and everything after it
/// renders a zero-thickness card. The reference does it too (2 of 5 seeds on the app's input; this
/// port 3 of 5, AB-R-1258). The structure's planarity predicts it on every measured run: cards
/// score ≤ 0.032 min/max extent, healthy runs ≥ 0.355. So after the SS decode, a structure under
/// `threshold` is resampled with a derived seed, up to `maxRetries` times, before any SLat work.
/// Default 7: on the worst input measured (the app's collapsing picture) about 12 of 16 seeds
/// collapse in this port, so 7 retries leave about a 10 % chance of still ending flat (≈ 0.75⁸).
///
/// A retry re-runs the WHOLE generation under the derived seed (SS noise and the SLat draws), so
/// the output equals a plain run at `seedUsed` and stays deterministic for the requested seed.
public struct StructureGate: Sendable, Equatable {
    /// Smallest/largest structure extent below which the run is resampled.
    public var threshold: Double
    /// Resamples after the first attempt. When all fail, the least flat attempt (highest
    /// min/max) is kept and the gate reports `exhausted`.
    public var maxRetries: Int

    public init(threshold: Double = 0.1, maxRetries: Int = 7) {
        self.threshold = threshold
        self.maxRetries = max(0, maxRetries)
    }

    public static let `default` = StructureGate()

    /// The seed of retry `k` (k ≥ 1) for a requested seed: fixed, so a request always lands on the
    /// same retry seeds, and small (base + k·1,000,003), so `seedUsed` still fits a JSON number
    /// exactly and can be sent back as a plain seed.
    public static func seed(_ base: UInt64, retry k: Int) -> UInt64 {
        base &+ UInt64(k) &* 1_000_003
    }

    /// One structure attempt: its seed, latent, 32³ coords and planarity.
    struct Attempt {
        let seed: UInt64
        let zs: MLXArray
        let coords: MLXArray
        let minMax: Double?
        let pca: Double?
    }

    /// Runs `sample(seed)` (SS flow → decode → coords, each returning its eval-barriered seconds)
    /// under the gate and records the outcome in `metrics`. `gate == nil` runs exactly once.
    static func run(gate: StructureGate?, seed: UInt64, metrics: inout Trellis2StageMetrics,
                    log: (String) -> Void,
                    sample: (UInt64) throws -> (zs: MLXArray, coords: MLXArray, sampleS: Double, decodeS: Double)) rethrows -> Attempt {
        var best: Attempt? = nil
        var retries = 0
        var current = seed
        metrics.ssSampleS = 0; metrics.ssDecodeS = 0
        while true {
            let s = try sample(current)
            metrics.ssSampleS += s.sampleS; metrics.ssDecodeS += s.decodeS
            let p = Trellis2StageMetrics.planarity(coordsBXYZ: s.coords.asType(.int32).asArray(Int32.self))
            let a = Attempt(seed: current, zs: s.zs, coords: s.coords, minMax: p?.minMaxExtent, pca: p?.pcaThinMajor)
            if best == nil || (a.minMax ?? 0) > (best!.minMax ?? 0) { best = a }
            guard let gate else { metrics.structureGate = "off"; return finish(a, retries, &metrics) }
            if let r = a.minMax, r >= gate.threshold {
                metrics.structureGate = retries == 0 ? "pass" : "reseeded"
                return finish(a, retries, &metrics)
            }
            if retries >= gate.maxRetries {
                metrics.structureGate = "exhausted"
                log("  [1] structure gate: still flat after \(retries) reseed(s); keeping the best attempt (seed \(best!.seed))")
                return finish(best!, retries, &metrics)
            }
            retries += 1
            current = StructureGate.seed(seed, retry: retries)
            log(String(format: "  [1] structure gate: min/max %.4f < %.2f (flat); reseeding (%d/%d, seed %llu)",
                       a.minMax ?? 0, gate.threshold, retries, gate.maxRetries, current))
        }
    }

    private static func finish(_ a: Attempt, _ retries: Int, _ metrics: inout Trellis2StageMetrics) -> Attempt {
        metrics.structureRetries = retries
        metrics.seedUsed = a.seed
        metrics.voxels32 = a.coords.dim(0)
        metrics.structMinMaxExtent = a.minMax
        metrics.structPcaThinMajor = a.pca
        return a
    }
}
