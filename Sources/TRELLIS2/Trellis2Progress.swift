import Foundation

/// Coarse progress from inside a generation run, for a host to show while it waits.
///
/// A run reports its phase at each stage boundary and a step count after every flow-sampler step:
/// `denoise` (stage k of n: the sparse structure, the shape pass or passes, the texture pass, each
/// `steps` steps), `upsample` (the cascade's re-quantize), `decode` (stage 1 shape, 2 texture) and
/// `postprocess` (the mesh bake). The names are the engine's canonical `RunPhase` values, so
/// `Trellis2Package` forwards them to `RunProgress` unchanged.
///
/// Task-local: a sink bound around one run never sees another run's reports, and with no sink bound
/// every report is a no-op. Reporting reads nothing from the arrays and changes no output.
public enum Trellis2Progress {
    public struct Report: Sendable, Equatable {
        public var phase: String
        public var step: Int?
        public var totalSteps: Int?
        public var stage: Int?
        public var totalStages: Int?

        public init(phase: String, step: Int? = nil, totalSteps: Int? = nil, stage: Int? = nil, totalStages: Int? = nil) {
            self.phase = phase; self.step = step; self.totalSteps = totalSteps
            self.stage = stage; self.totalStages = totalStages
        }
    }

    /// Receives every report of the run it is bound around.
    @TaskLocal public static var sink: (@Sendable (Report) -> Void)?

    /// The denoise stage the sampler is in, so its step reports carry it.
    @TaskLocal static var denoiseStage: (stage: Int, of: Int)?

    static func report(_ phase: String, step: Int? = nil, totalSteps: Int? = nil,
                       stage: Int? = nil, totalStages: Int? = nil) {
        sink?(Report(phase: phase, step: step, totalSteps: totalSteps, stage: stage, totalStages: totalStages))
    }

    /// Runs one flow-sampler stage: reports its start, then each of its steps (from the sampler).
    static func denoise<T>(stage: Int, of total: Int, steps: Int, _ body: () throws -> T) rethrows -> T {
        guard sink != nil else { return try body() }
        report("denoise", step: 0, totalSteps: steps, stage: stage, totalStages: total)
        return try $denoiseStage.withValue((stage, total)) { try body() }
    }

    /// Called by the sampler after each step's eval barrier.
    static func step(_ step: Int, of steps: Int) {
        guard let sink else { return }
        let stage = denoiseStage
        sink(Report(phase: "denoise", step: step, totalSteps: steps, stage: stage?.stage, totalStages: stage?.of))
    }
}
