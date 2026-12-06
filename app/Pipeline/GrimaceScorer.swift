import CoreGraphics
import Foundation

// MARK: - The Mouse Grimace Scale

/// The five Mouse Grimace Scale action units.
///
/// The raw values are the exact strings used by `training/src/config.py`
/// (`ACTION_UNITS`) and by the per-action-unit label CSV. Head `i` of the
/// trained model always predicts `ActionUnit.allCases[i]`, so **the declaration
/// order here must match the order in the training config**. If training ever
/// reorders them, retrain and change this enum in the same commit, or the app
/// will silently swap "nose bulge" for "cheek bulge".
///
/// Each unit is scored 0 (normal), 1 (moderate) or 2 (strongly present) by a
/// human rater. Five units × 2 = a 0…10 total.
enum ActionUnit: String, CaseIterable, Identifiable, Sendable {
    case orbitalTightening = "orbital_tightening"
    case noseBulge = "nose_bulge"
    case cheekBulge = "cheek_bulge"
    case earPosition = "ear_position"
    case whiskerChange = "whisker_change"

    var id: String { rawValue }

    /// Sentence-case name for the UI.
    var displayName: String {
        switch self {
        case .orbitalTightening: return "Orbital tightening"
        case .noseBulge: return "Nose bulge"
        case .cheekBulge: return "Cheek bulge"
        case .earPosition: return "Ear position"
        case .whiskerChange: return "Whisker change"
        }
    }

    /// Plain-language description of what a human rater looks for. Used as
    /// VoiceOver help text so the number on screen is not a mystery.
    var plainLanguageDescription: String {
        switch self {
        case .orbitalTightening: return "How much the eyes are squeezed shut."
        case .noseBulge: return "How much the nose area bulges out."
        case .cheekBulge: return "How much the cheeks bulge."
        case .earPosition: return "Whether the ears flatten or fold back."
        case .whiskerChange: return "Whether the whiskers bunch up or point away."
        }
    }

    /// Highest value a single unit can take (0, 1 or 2).
    static let maximumScorePerUnit = 2

    /// Highest possible total (10), the scale used on the results screen.
    static let maximumTotalScore = maximumScorePerUnit * allCases.count
}

// MARK: - Per-frame result

/// What the scorer predicted for a single frame.
///
/// Kept separate from `ClipWelfareReport` because one frame on its own is not a
/// welfare result — it is one noisy opinion. The clip-level report aggregates
/// many of these.
struct FrameGrimaceScore: Sendable {
    /// Where in the clip this frame came from, in seconds.
    let timeInClip: Double
    /// One 0…2 score per action unit.
    let actionUnits: [ActionUnit: Int]
    /// 0…1. How sure the scorer is about *this frame*. A placeholder scorer
    /// reports a low number on purpose, because it is not a trained model.
    let confidence: Double
    /// `true` when the numbers came from a stub, not from a trained model.
    /// The UI must say so out loud rather than pretending.
    let isPlaceholder: Bool

    /// Sum of the five units, 0…10.
    var total: Int {
        ActionUnit.allCases.reduce(0) { $0 + (actionUnits[$1] ?? 0) }
    }
}

// MARK: - Activity and posture

/// What the animal was doing during the clip, measured from body masks.
///
/// The four bout shares come from `BehaviorFeatureExtractor`, which is
/// pixel-based (centroid movement, motion energy, mask shape). The thresholds
/// behind it are prototypes, not a validated behavioral classifier, so the
/// `note` always says where the numbers came from and how far to trust them.
struct ActivitySummary: Sendable {
    enum Bout: String, CaseIterable, Identifiable, Sendable {
        case active
        case resting
        case grooming
        case hunched

        var id: String { rawValue }

        var displayName: String {
            switch self {
            case .active: return "Active"
            case .resting: return "Resting"
            case .grooming: return "Grooming"
            case .hunched: return "Hunched"
            }
        }

        /// An SF Symbol per bout. Paired with the text label so the meaning is
        /// never carried by color alone (color-blind-safe rule).
        var systemImage: String {
            switch self {
            case .active: return "figure.run"
            case .resting: return "moon.zzz"
            case .grooming: return "hand.raised"
            case .hunched: return "arrow.down.right.and.arrow.up.left"
            }
        }
    }

    /// Share of the clip spent in each bout. Fractions sum to about 1.
    let fractions: [Bout: Double]
    /// One sentence explaining where these numbers came from.
    let note: String
    /// `true` when the numbers are illustrative rather than measured.
    let isPlaceholder: Bool
    /// Average centroid speed, in fractions of the frame per second.
    let meanSpeed: Double
    /// Total centroid distance travelled, in fractions of the frame.
    let totalDistance: Double
    /// Share of the clip where both the centroid and the pixels barely moved.
    let immobilityFraction: Double
    /// `true` when enough of the clip looked compact and still to flag a
    /// hunched posture. Prototype threshold, not a diagnosis.
    let isHunched: Bool

    init(
        fractions: [Bout: Double],
        note: String,
        isPlaceholder: Bool,
        meanSpeed: Double = 0,
        totalDistance: Double = 0,
        immobilityFraction: Double = 0,
        isHunched: Bool = false
    ) {
        self.fractions = fractions
        self.note = note
        self.isPlaceholder = isPlaceholder
        self.meanSpeed = meanSpeed
        self.totalDistance = totalDistance
        self.immobilityFraction = immobilityFraction
        self.isHunched = isHunched
    }

    func fraction(for bout: Bout) -> Double { fractions[bout] ?? 0 }

    /// Used when the clip is too short or no mask could be built. All shares
    /// read as 0%, which is honest: nothing was measured.
    static func unavailable(note: String) -> ActivitySummary {
        ActivitySummary(fractions: [:], note: note, isPlaceholder: true)
    }
}

// MARK: - Clip-level result

/// Everything the app knows about one analysed clip.
///
/// This is a plain `Sendable` struct on purpose: it is produced on a background
/// thread and then handed to the main actor to be displayed or saved. SwiftData
/// models are not `Sendable`, so the pipeline never touches them directly — it
/// returns this value and the UI decides what to store.
struct ClipWelfareReport: Sendable {
    /// Below this confidence the result is *not* presented as usable on its own;
    /// the UI shows a "needs a human look" banner. 0.65 is a prototype
    /// heuristic, not a validated cut-off. TODO(verify) against real model
    /// calibration once the trained model exists.
    static let confidenceThreshold: Double = 0.65

    /// Which animal this clip belongs to. A free-text label for now; there is no
    /// mouse database yet.
    let mouseLabel: String
    /// When the analysis finished.
    let createdAt: Date
    /// Median 0…2 score per action unit across all scored frames.
    let actionUnitMedians: [ActionUnit: Double]
    /// Median 0…10 total across all scored frames.
    let totalScore: Double
    /// 0…1, averaged over frames.
    let confidence: Double
    /// How many frames the scorer actually saw.
    let sampledFrameCount: Int
    /// How many sampled frames the quality check threw away as blurry or badly
    /// exposed before scoring.
    let skippedFrameCount: Int
    /// One sentence about frame quality, or empty when every frame was fine.
    let frameQualityNote: String
    /// Wall-clock seconds the analysis took, so speed claims can be measured
    /// instead of guessed.
    let analysisSeconds: Double
    /// `true` when a placeholder scorer produced this report.
    let isPlaceholder: Bool
    /// Activity bouts measured from body masks.
    let activity: ActivitySummary

    /// `true` when the result is too uncertain to act on without a person
    /// looking at the video.
    var needsHumanReview: Bool { confidence < Self.confidenceThreshold }

    func median(for unit: ActionUnit) -> Double {
        actionUnitMedians[unit] ?? 0
    }
}

// MARK: - The scorer interface

/// Anything that can turn one frame into one grimace score.
///
/// The app only ever talks to this protocol, so dropping in the real Core ML
/// model later (from `app/Models/GrimaceNet.mlpackage`) means adding one new
/// conforming type — no screen or pipeline code has to change.
///
/// `Sendable` is required because scoring happens off the main thread and the
/// scorer instance is captured by a background task.
protocol GrimaceScorer: Sendable {
    /// Name shown in the UI, e.g. "Placeholder scorer".
    var displayName: String { get }
    /// `true` while this is a stub rather than a trained model.
    var isPlaceholder: Bool { get }

    /// Scores a single frame. Throws if the frame cannot be read at all.
    func score(frame: CGImage) async throws -> FrameGrimaceScore
}

// MARK: - Placeholder scorer

/// A deliberately simple stand-in for the trained grimace model.
///
/// It does **not** look at the face. It downscales the frame to 48×48 grey
/// pixels and measures two crude properties — average brightness and how much
/// the pixels vary (standard deviation) — then maps those to 0/1/2 values with
/// fixed thresholds.
///
/// Why bother at all? Because the whole app (video reading, aggregation,
/// storage, charts, accessibility) can then be built and tested end to end
/// before the model exists. Every score it produces is deterministic — the same
/// frame always gives the same numbers — and every score is flagged
/// `isPlaceholder: true` so nothing on screen can be mistaken for a real
/// result.
///
/// Nothing here is a validated measurement. Replace this with a Core ML scorer
/// once `training/` has exported a model.
struct PlaceholderGrimaceScorer: GrimaceScorer {
    let displayName = "Placeholder scorer"
    let isPlaceholder = true

    /// Size the frame is shrunk to before measuring. Small on purpose: we only
    /// want two summary statistics, and 48×48 (2304 pixels) is fast even on an
    /// old phone.
    private static let sampleSide = 48

    func score(frame: CGImage) async throws -> FrameGrimaceScore {
        let (mean, spread) = Self.measureGreyStats(of: frame)

        // Both features squeezed into 0…1 so the thresholds below are readable.
        let brightness = min(1, max(0, mean / 255))
        let texture = min(1, max(0, spread / 64))

        // Five different blends of the same two features, so the five rows on
        // the results screen differ from each other. This is arbitrary by
        // design — it is a stub, not a model.
        let units: [ActionUnit: Int] = [
            .orbitalTightening: Self.level(texture),
            .noseBulge: Self.level(0.55 * texture + 0.45 * (1 - brightness)),
            .cheekBulge: Self.level(1 - texture),
            .earPosition: Self.level(0.35 + 0.65 * brightness),
            .whiskerChange: Self.level(0.5 * texture + 0.5 * brightness),
        ]

        // Capped at 0.55, i.e. always below `confidenceThreshold`. A stub must
        // never look trustworthy: every placeholder result should land in the
        // "needs a human look" path, which is also the honest UX for a
        // first-pass prototype.
        let confidence = 0.30 + 0.25 * texture

        return FrameGrimaceScore(
            timeInClip: 0, // filled in by `ClipAnalyzer`, which knows the time
            actionUnits: units,
            confidence: confidence,
            isPlaceholder: true
        )
    }

    /// Maps 0…1 onto the three allowed action-unit values (0, 1, 2).
    private static func level(_ value: Double) -> Int {
        let clamped = min(1, max(0, value))
        // 0…0.33 -> 0, 0.34…0.66 -> 1, 0.67…1 -> 2
        return min(ActionUnit.maximumScorePerUnit, Int((clamped * 3).rounded(.down)))
    }

    /// Shrinks the image to a small grey bitmap and returns its mean and
    /// standard deviation on a 0…255 scale.
    ///
    /// Drawing into a `DeviceGray` context is the cheapest way to get pixels:
    /// CoreGraphics does the color conversion for us, and we never allocate a
    /// full-resolution buffer.
    private static func measureGreyStats(of image: CGImage) -> (mean: Double, spread: Double) {
        let side = sampleSide
        var pixels = [UInt8](repeating: 0, count: side * side)
        let colorSpace = CGColorSpaceCreateDeviceGray()

        let didDraw: Bool = pixels.withUnsafeMutableBytes { buffer in
            guard
                let context = CGContext(
                    data: buffer.baseAddress,
                    width: side,
                    height: side,
                    bitsPerComponent: 8,
                    bytesPerRow: side,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.none.rawValue
                )
            else { return false }
            context.interpolationQuality = .low
            context.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))
            return true
        }

        // If the frame could not be drawn (a corner case we do not expect), fall
        // back to mid-grey so the caller gets a neutral, obviously boring score
        // rather than a crash.
        guard didDraw else { return (128, 0) }

        var sum = 0.0
        for byte in pixels { sum += Double(byte) }
        let mean = sum / Double(pixels.count)

        var squaredDifferenceSum = 0.0
        for byte in pixels {
            let difference = Double(byte) - mean
            squaredDifferenceSum += difference * difference
        }
        let spread = (squaredDifferenceSum / Double(pixels.count)).squareRoot()

        return (mean, spread)
    }
}

// MARK: - Progress reporting

/// Steps the analysis reports to the screen while it runs.
enum AnalysisUpdate: Sendable {
    /// `fraction` is 0…1 for the whole job; `stage` is user-facing text.
    case progress(fraction: Double, stage: String)
    /// Final result. Emitted once, after which the stream finishes.
    case finished(ClipWelfareReport)
}

// MARK: - Clip analyzer

/// Runs the whole job: sample frames, score each one, aggregate into a report.
///
/// The work happens off the main thread. `analyze` hands back an
/// `AsyncThrowingStream` rather than taking a completion closure: the stream is
/// `Sendable`, so a background task can write progress into it while the view
/// reads updates in a plain `for await` loop on the main actor. No shared
/// mutable state, no locking, nothing to race.
struct ClipAnalyzer: Sendable {
    let reader: VideoReader
    let scorer: any GrimaceScorer
    let bodyMasker: BodyMasker
    let activityExtractor: BehaviorFeatureExtractor

    init(
        reader: VideoReader = VideoReader(framesPerSecond: 5),
        scorer: any GrimaceScorer = GrimaceScorerFactory.makeDefault(),
        bodyMasker: BodyMasker = BodyMasker(),
        activityExtractor: BehaviorFeatureExtractor = BehaviorFeatureExtractor()
    ) {
        self.reader = reader
        self.scorer = scorer
        self.bodyMasker = bodyMasker
        self.activityExtractor = activityExtractor
    }

    /// Analyses one local video file.
    ///
    /// Progress budget: sampling 40% (I/O and decoding), quality check and
    /// scoring 45% (model work), body masking and activity 15%.
    func analyze(url: URL, mouseLabel: String) -> AsyncThrowingStream<AnalysisUpdate, Error> {
        AsyncThrowingStream { continuation in
            // Detached, so this never runs on the main thread even though the
            // caller starts it from a SwiftUI view.
            let task = Task.detached(priority: .userInitiated) {
                do {
                    let startedAt = Date()
                    continuation.yield(.progress(fraction: 0, stage: "Reading video…"))

                    let frames = try await reader.sampleFrames(from: url) { fraction in
                        continuation.yield(
                            .progress(
                                fraction: fraction * 0.40,
                                stage: "Sampling frames…"
                            )
                        )
                    }

                    // 1. Throw away frames that are too dark, blown out or blurry.
                    continuation.yield(.progress(fraction: 0.40, stage: "Checking frame quality…"))
                    let images = frames.map(\.image)
                    let selection = FaceSelector.select(from: images)

                    // 2. Score the frames that survived, using the centre-square crop (TODO(verify): no face detector yet).
                    var frameScores: [FrameGrimaceScore] = []
                    frameScores.reserveCapacity(selection.keptIndices.count)

                    for (position, index) in selection.keptIndices.enumerated() {
                        try Task.checkCancellation()
                        let frame = frames[index]

                        guard let crop = FaceSelector.centerSquareCrop(from: frame.image) else { continue }
                        let scored = try await scorer.score(frame: crop)

                        // The scorer does not know the timestamp, so attach it here.
                        frameScores.append(
                            FrameGrimaceScore(
                                timeInClip: frame.seconds,
                                actionUnits: scored.actionUnits,
                                confidence: scored.confidence,
                                isPlaceholder: scored.isPlaceholder
                            )
                        )

                        let done = Double(position + 1) / Double(selection.keptIndices.count)
                        continuation.yield(
                            .progress(
                                fraction: 0.40 + 0.45 * done,
                                stage: "Scoring frames…"
                            )
                        )
                    }

                    guard !frameScores.isEmpty else {
                        throw VideoReaderError.noFramesProduced
                    }

                    // 3. Body masks, then activity and posture from them.
                    continuation.yield(.progress(fraction: 0.85, stage: "Finding the mouse in each frame…"))
                    try Task.checkCancellation()
                    // The masker hands back the grey frames it already drew, so
                    // motion energy reuses them instead of redrawing every frame.
                    let maskResult = bodyMasker.masks(for: images)

                    try Task.checkCancellation()
                    continuation.yield(.progress(fraction: 0.92, stage: "Measuring activity and posture…"))
                    let activity = activityExtractor.summarize(
                        masks: maskResult.masks,
                        grays: maskResult.grays,
                        sampledFrameCount: images.count,
                        frameInterval: 1.0 / reader.framesPerSecond
                    )

                    let report = Self.buildReport(
                        frameScores: frameScores,
                        mouseLabel: mouseLabel,
                        elapsedSeconds: Date().timeIntervalSince(startedAt),
                        isPlaceholder: scorer.isPlaceholder,
                        activity: activity,
                        skippedFrameCount: frames.count - frameScores.count,
                        frameQualityNote: selection.note ?? "",
                        confidenceScale: selection.confidenceScale
                    )

                    continuation.yield(.progress(fraction: 1, stage: "Done"))
                    continuation.yield(.finished(report))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }

            // If the view goes away, stop the work instead of burning battery.
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Combines many noisy frame opinions into one report.
    ///
    /// Median, not mean: a couple of frames where the face is turned away or the
    /// mouse moved would drag an average around, but they barely move a median.
    /// That is the aggregation AGENTS.md section 3 asks for.
    private static func buildReport(
        frameScores: [FrameGrimaceScore],
        mouseLabel: String,
        elapsedSeconds: Double,
        isPlaceholder: Bool,
        activity: ActivitySummary,
        skippedFrameCount: Int,
        frameQualityNote: String,
        confidenceScale: Double
    ) -> ClipWelfareReport {
        var medians: [ActionUnit: Double] = [:]
        for unit in ActionUnit.allCases {
            let values = frameScores.map { Double($0.actionUnits[unit] ?? 0) }
            medians[unit] = median(of: values)
        }

        let totalMedians = frameScores.map { Double($0.total) }
        let meanConfidence = frameScores.map(\.confidence).reduce(0, +) / Double(frameScores.count)

        return ClipWelfareReport(
            mouseLabel: mouseLabel,
            createdAt: Date(),
            actionUnitMedians: medians,
            totalScore: median(of: totalMedians),
            // Averaging per-frame confidence keeps the report honest: if most
            // frames were ambiguous, the clip number is low too. `confidenceScale`
            // is below 1 when the quality check had to fall back to the sharpest
            // frames because nothing passed the strict threshold.
            // TODO(verify) replace with calibrated model probabilities once the
            // trained Core ML model exists.
            confidence: min(1, max(0, meanConfidence * confidenceScale)),
            sampledFrameCount: frameScores.count,
            skippedFrameCount: skippedFrameCount,
            frameQualityNote: frameQualityNote,
            analysisSeconds: elapsedSeconds,
            isPlaceholder: isPlaceholder,
            activity: activity
        )
    }

    /// Arithmetic median. Returns the middle value for an odd count and the mean
    /// of the two middle values for an even count.
    static func median(of values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let middle = sorted.count / 2
        if sorted.count.isMultiple(of: 2) {
            return (sorted[middle - 1] + sorted[middle]) / 2
        }
        return sorted[middle]
    }
}
