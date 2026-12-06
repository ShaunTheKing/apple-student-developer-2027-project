import Foundation
import SwiftData

/// One saved welfare report for one mouse.
///
/// SwiftData stores this on the device only — the app never syncs anywhere
/// (offline-only competition rule). The container is created with
/// `cloudKitDatabase: .none` in `MouseWelfareApp` to make that explicit rather
/// than relying on a default.
///
/// Why flat columns instead of a dictionary: SwiftData persists plain values
/// (String, Date, Double, Int, Bool). A `[ActionUnit: Double]` dictionary would
/// need a custom encoding step, so the five action units live as five named
/// properties. `actionUnitScore(for:)` hides that detail from the views.
@Model
final class WelfareRecord {
    /// Which animal this came from. Free text for now ("Demo clip"), because
    /// there is no mouse database yet.
    var mouseLabel: String

    /// When the analysis finished. Used for sorting and for the 7-day trend.
    var createdAt: Date

    /// Median 0…10 pain estimate for the clip.
    var totalScore: Double

    /// 0…1. Below `ClipWelfareReport.confidenceThreshold` the UI asks for a
    /// human to check the video.
    var confidence: Double

    /// `true` when a placeholder scorer produced this record, so the UI can say
    /// so instead of presenting it as a model result.
    var isPlaceholder: Bool

    /// `true` for the example history that ships with the app so the dashboard
    /// and chart are not empty. Always labelled "Sample data" in the UI; these
    /// are not measurements of any real animal.
    var isSample: Bool

    // The five Mouse Grimace Scale action units, each 0…2.
    var orbitalTightening: Double
    var noseBulge: Double
    var cheekBulge: Double
    var earPosition: Double
    var whiskerChange: Double

    // How the report was produced. Kept so speed and coverage claims can be
    // checked later instead of remembered.
    var sampledFrameCount: Int
    var analysisSeconds: Double

    // Placeholder activity bouts, as shares of the clip summing to ~1.
    var activeFraction: Double
    var restingFraction: Double
    var groomingFraction: Double
    var hunchedFraction: Double

    /// One plain-language paragraph describing how the activity numbers were
    /// measured (masking method, speed, hunched time, reliability).
    var activityNote: String

    /// Frames the quality check threw away as blurry or badly exposed before
    /// scoring. Zero for old records.
    var skippedFrameCount: Int = 0

    /// `true` when the activity fractions were measured from body masks rather
    /// than filled in with a placeholder pattern.
    var isActivityMeasured: Bool = false

    /// One sentence about frame quality (for example "kept the 12 sharpest
    /// frames"). Empty when every frame was fine.
    var frameQualityNote: String = ""

    init(
        mouseLabel: String,
        createdAt: Date = Date(),
        totalScore: Double,
        confidence: Double,
        isPlaceholder: Bool,
        isSample: Bool = false,
        orbitalTightening: Double,
        noseBulge: Double,
        cheekBulge: Double,
        earPosition: Double,
        whiskerChange: Double,
        sampledFrameCount: Int,
        analysisSeconds: Double,
        activeFraction: Double,
        restingFraction: Double,
        groomingFraction: Double,
        hunchedFraction: Double,
        activityNote: String,
        skippedFrameCount: Int = 0,
        isActivityMeasured: Bool = false,
        frameQualityNote: String = ""
    ) {
        self.mouseLabel = mouseLabel
        self.createdAt = createdAt
        self.totalScore = totalScore
        self.confidence = confidence
        self.isPlaceholder = isPlaceholder
        self.isSample = isSample
        self.orbitalTightening = orbitalTightening
        self.noseBulge = noseBulge
        self.cheekBulge = cheekBulge
        self.earPosition = earPosition
        self.whiskerChange = whiskerChange
        self.sampledFrameCount = sampledFrameCount
        self.analysisSeconds = analysisSeconds
        self.activeFraction = activeFraction
        self.restingFraction = restingFraction
        self.groomingFraction = groomingFraction
        self.hunchedFraction = hunchedFraction
        self.activityNote = activityNote
        self.skippedFrameCount = skippedFrameCount
        self.isActivityMeasured = isActivityMeasured
        self.frameQualityNote = frameQualityNote
    }

    /// Builds a record straight from a finished analysis.
    convenience init(report: ClipWelfareReport, isSample: Bool = false) {
        self.init(
            mouseLabel: report.mouseLabel,
            createdAt: report.createdAt,
            totalScore: report.totalScore,
            confidence: report.confidence,
            isPlaceholder: report.isPlaceholder,
            isSample: isSample,
            orbitalTightening: report.median(for: .orbitalTightening),
            noseBulge: report.median(for: .noseBulge),
            cheekBulge: report.median(for: .cheekBulge),
            earPosition: report.median(for: .earPosition),
            whiskerChange: report.median(for: .whiskerChange),
            sampledFrameCount: report.sampledFrameCount,
            analysisSeconds: report.analysisSeconds,
            activeFraction: report.activity.fraction(for: .active),
            restingFraction: report.activity.fraction(for: .resting),
            groomingFraction: report.activity.fraction(for: .grooming),
            hunchedFraction: report.activity.fraction(for: .hunched),
            activityNote: report.activity.note,
            skippedFrameCount: report.skippedFrameCount,
            isActivityMeasured: !report.activity.isPlaceholder,
            frameQualityNote: report.frameQualityNote
        )
    }

    /// Single lookup point for the five action units, so views can loop over
    /// `ActionUnit.allCases` instead of switching on each case.
    func actionUnitScore(for unit: ActionUnit) -> Double {
        switch unit {
        case .orbitalTightening: return orbitalTightening
        case .noseBulge: return noseBulge
        case .cheekBulge: return cheekBulge
        case .earPosition: return earPosition
        case .whiskerChange: return whiskerChange
        }
    }

    func activityFraction(for bout: ActivitySummary.Bout) -> Double {
        switch bout {
        case .active: return activeFraction
        case .resting: return restingFraction
        case .grooming: return groomingFraction
        case .hunched: return hunchedFraction
        }
    }

    /// Low confidence means the UI must ask a person to look at the video.
    var needsHumanReview: Bool { confidence < ClipWelfareReport.confidenceThreshold }
}

// MARK: - Sample history

/// Fills the dashboard with a week of clearly-labelled example data on first
/// launch.
///
/// The trend chart and the "pain is rising" alert cannot be demonstrated with a
/// single analysis, and judges only get three minutes with the app. So the first
/// run inserts seven records marked `isSample: true`; every screen that shows
/// them also shows a "Sample data" badge, and they are never described as
/// measurements of a real animal.
enum SampleHistory {
    /// Shared mouse label used for both the bundled demo clip and its seeded
    /// 7-day sample history so a judge sees the full trend right away.
    static let demoMouseLabel = "Sample mouse (demo)"

    /// Inserts the sample week only when the store is empty, so the user's own
    /// analyses are never mixed with it on later launches.
    @MainActor
    static func seedIfNeeded(in context: ModelContext) {
        var descriptor = FetchDescriptor<WelfareRecord>()
        // We only need to know whether anything exists at all.
        descriptor.fetchLimit = 1

        let existing = (try? context.fetch(descriptor)) ?? []
        guard existing.isEmpty else { return }

        let calendar = Calendar.current
        let today = calendar.startOfDay(for: Date())

        // Scores trend upward over the last three days so the rising-pain banner
        // has something to react to. The values are invented example data.
        let dailyTotals: [Double] = [1.5, 2.0, 1.5, 2.5, 3.0, 5.0, 6.0]
        let confidences: [Double] = [0.58, 0.55, 0.60, 0.54, 0.52, 0.57, 0.56]

        for (offset, total) in dailyTotals.enumerated() {
            // offset 0 is six days ago, offset 6 is today.
            let dayOffset = -(dailyTotals.count - 1 - offset)
            guard let day = calendar.date(byAdding: .day, value: dayOffset, to: today) else {
                continue
            }

            // Spread one total across the five units in 0.5-point steps so the
            // five per-unit values add up to `total` exactly.
            let units = splitTotalAcrossActionUnits(total)
            let activity = activityForTrend(total: total)

            context.insert(
                WelfareRecord(
                    mouseLabel: demoMouseLabel,
                    createdAt: day,
                    totalScore: total,
                    confidence: confidences[offset],
                    isPlaceholder: true,
                    isSample: true,
                    orbitalTightening: units[0],
                    noseBulge: units[1],
                    cheekBulge: units[2],
                    earPosition: units[3],
                    whiskerChange: units[4],
                    sampledFrameCount: 50,
                    analysisSeconds: 1.8,
                    activeFraction: activity.active,
                    restingFraction: activity.resting,
                    groomingFraction: activity.grooming,
                    hunchedFraction: activity.hunched,
                    activityNote: "Sample data that ships with the app so the trend chart has something to show. Not a real measurement."
                )
            )
        }

        try? context.save()
    }

    /// Distributes a 0...10 total across the 5 action units in 0.5-point steps
    /// (each clamped to 0...2) so the five unit scores sum to `total`.
    private static func splitTotalAcrossActionUnits(_ total: Double) -> [Double] {
        let count = ActionUnit.allCases.count
        var halfPointsRemaining = max(0, min(count * 4, Int((total * 2).rounded())))
        var halfPoints = Array(repeating: 0, count: count)
        var index = 0
        while halfPointsRemaining > 0 {
            if halfPoints[index] < 4 {
                halfPoints[index] += 1
                halfPointsRemaining -= 1
            }
            index = (index + 1) % count
        }
        return halfPoints.map { Double($0) / 2.0 }
    }

    /// Slightly more hunched time on the higher-pain example days, purely so the
    /// sample history looks coherent on screen.
    private static func activityForTrend(total: Double) -> (active: Double, resting: Double, grooming: Double, hunched: Double) {
        let hunched = min(0.4, 0.08 + total * 0.03)
        let active = max(0.2, 0.5 - total * 0.02)
        let remaining = max(0, 1 - hunched - active)
        return (active, remaining * 0.65, remaining * 0.35, hunched)
    }
}

private extension Double {
    /// Rounds to the nearest step, used only to keep the example action-unit
    /// values on the 0 / 0.5 / 1 / 1.5 / 2 grid a median can actually produce.
    func rounded(to step: Double) -> Double {
        guard step > 0 else { return self }
        return (self / step).rounded() * step
    }
}
