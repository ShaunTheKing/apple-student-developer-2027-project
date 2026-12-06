import Charts
import SwiftData
import SwiftUI

/// One report, turned into the screen described in AGENTS.md section 3:
/// pain estimate, the five action units, activity and posture, a seven day
/// trend, and the two alerts (low confidence, rising trend).
///
/// The screen is deliberately careful about words: it never says "diagnosis",
/// never claims accuracy, and always offers "check by eye" next to the number.
struct ResultsView: View {
    /// The report being displayed. Passed in as a saved model, so this screen
    /// always shows something that exists in the local store.
    let record: WelfareRecord

    /// Everything saved so far. The trend needs history, not just this record.
    /// Sorted newest first; the chart re-sorts by day.
    @Query(sort: \WelfareRecord.createdAt, order: .reverse)
    private var history: [WelfareRecord]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                banners
                painCard
                actionUnitsCard
                activityCard
                trendCard
                methodFooter
            }
            .padding()
        }
        .navigationTitle(record.mouseLabel)
        .navigationBarTitleDisplayMode(.inline)
    }

    // MARK: - Banners

    @ViewBuilder
    private var banners: some View {
        if record.isSample {
            InfoBanner(
                tone: .neutral,
                systemImage: "shippingbox",
                title: "Sample data",
                message: "This report is example data that ships with the app so the screens are not empty. It was not measured from a real animal."
            )
        }

        if record.isPlaceholder {
            InfoBanner(
                tone: .neutral,
                systemImage: "questionmark.diamond",
                title: "Placeholder scorer",
                message: "No trained model is bundled yet. These numbers come from simple brightness and contrast measurements, so they show the shape of a report — not a welfare result."
            )
        }

        if record.needsHumanReview {
            InfoBanner(
                tone: .warning,
                systemImage: "exclamationmark.triangle.fill",
                title: "Low confidence — check by eye",
                message: "Confidence is \(percentText(record.confidence)), below the \(percentText(ClipWelfareReport.confidenceThreshold)) this app needs before a result can stand on its own. Watch the clip before acting on this number."
            )
        }

        if !record.frameQualityNote.isEmpty {
            InfoBanner(
                tone: .neutral,
                systemImage: "camera.filters",
                title: "Frame quality",
                message: record.frameQualityNote
            )
        }

        if isTrendRising {
            InfoBanner(
                tone: .warning,
                systemImage: "chart.line.uptrend.xyaxis",
                title: "Pain estimate rising across last 3 reported days",
                message: risingMessage
            )
        }
    }

    // MARK: - Pain score

    private var painCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Pain estimate")
                .font(.headline)

            HStack(alignment: .firstTextBaseline, spacing: 6) {
                // `.largeTitle` scales with Dynamic Type, unlike a fixed point
                // size, so the number grows for larger text settings.
                Text(scoreText)
                    .font(.system(.largeTitle, design: .rounded).weight(.bold))
                    .monospacedDigit()
                Text("of 10")
                    .font(.title3)
                    .foregroundStyle(.secondary)
            }

            // The honest label. `Text` with the em dash is punctuation, not UI
            // copy invention: it is the wording AGENTS.md section 7 asks for.
            Text("First-pass estimate — check by eye")
                .font(.subheadline.weight(.medium))
                .foregroundStyle(.secondary)

            Text("Scored \(record.createdAt.formatted(date: .abbreviated, time: .shortened))")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.secondary.opacity(0.10), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        // Screen readers get one sentence instead of a number floating alone.
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Pain estimate")
        .accessibilityValue("\(scoreText) out of 10. First-pass estimate, check by eye.")
    }

    // MARK: - Action units

    private var actionUnitsCard: some View {
        SectionCard(title: "Mouse Grimace Scale") {
            Text("Five action units, each 0 to 2. A human rater scores the same five things, which is what makes the two comparable later.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            ForEach(ActionUnit.allCases) { unit in
                ScoreRow(
                    title: unit.displayName,
                    explanation: unit.plainLanguageDescription,
                    value: record.actionUnitScore(for: unit),
                    maximum: Double(ActionUnit.maximumScorePerUnit)
                )
            }
        }
    }

    // MARK: - Activity and posture

    private var activityCard: some View {
        SectionCard(title: "Activity and posture") {
            HStack(spacing: 8) {
                if record.isActivityMeasured {
                    TagChip(text: "Measured from video", systemImage: "video", tint: .green)
                } else {
                    TagChip(text: "Placeholder pattern", systemImage: "questionmark.diamond", tint: .orange)
                }
            }

            ForEach(ActivitySummary.Bout.allCases) { bout in
                let fraction = record.activityFraction(for: bout)
                ScoreRow(
                    title: bout.displayName,
                    explanation: nil,
                    value: fraction * 100,
                    maximum: 100,
                    valueText: percentText(fraction),
                    spokenValue: "\(percentText(fraction)) of the clip"
                )
            }

            if !record.activityNote.isEmpty {
                Text(record.activityNote)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    // MARK: - Seven day trend

    private var trendCard: some View {
        SectionCard(title: "7-day pain trend") {
            if trendPoints.isEmpty {
                Text("No reports for this mouse yet. Analyse a clip to start the trend.")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            } else {
                chart
                    .frame(height: 200)

                Text(trendCaption)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var chart: some View {
        Chart(trendPoints) { point in
            LineMark(
                x: .value("Day", point.day, unit: .day),
                y: .value("Pain estimate", point.score)
            )
            .interpolationMethod(.monotone)
            .foregroundStyle(Color.accentColor)

            PointMark(
                x: .value("Day", point.day, unit: .day),
                y: .value("Pain estimate", point.score)
            )
            .symbolSize(64)
            .foregroundStyle(Color.accentColor)
        }
        // The scale is fixed at the real 0…10 range, so the height of a point
        // means the same thing on every screen.
        .chartYScale(domain: 0...Double(ActionUnit.maximumTotalScore))
        .chartYAxis {
            AxisMarks(values: [0, 2, 4, 6, 8, 10]) {
                AxisGridLine()
                AxisValueLabel()
            }
        }
        .chartXAxis {
            AxisMarks(values: .stride(by: .day)) {
                AxisGridLine()
                AxisValueLabel(format: .dateTime.weekday(.narrow))
            }
        }
        // Axis labels are too small to read with a finger and the marks carry no
        // text, so the chart speaks its summary instead of exposing raw marks.
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("7-day pain estimate trend")
        .accessibilityValue(chartAccessibilitySummary)
    }

    private var trendCaption: String {
        if trendPoints.allSatisfy(\.isSample) {
            return "Every point here is sample data. A real trend appears once you analyse clips."
        }
        return "Each point is the average pain estimate for one day. Days without a report are left out."
    }

    // MARK: - Method footer

    private var methodFooter: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("How this number was made")
                .font(.footnote.weight(.semibold))
            Text("\(record.sampledFrameCount) frames were sampled at 5 per second and scored one by one. The per-unit numbers are medians across frames; medians keep a blink or a head turn from pulling the result around. The clip took \(durationText) to analyse on this device.")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if record.skippedFrameCount > 0 {
                Text("\(record.skippedFrameCount) more frames were skipped as blurry or badly exposed before scoring.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.top, 4)
    }

    // MARK: - Trend maths

    /// One day's average, ready for the chart.
    private struct DailyPoint: Identifiable {
        let day: Date
        let score: Double
        /// True when every report behind this point is sample data.
        let isSample: Bool
        var id: Date { day }
    }

    /// Today's day, taken from the record being shown rather than from "now", so
    /// the chart does not shift when an old report is opened.
    private var windowEnd: Date {
        Calendar.current.date(byAdding: .day, value: 1, to: windowStart) ?? Date()
    }

    private var windowStart: Date {
        Calendar.current.startOfDay(for: record.createdAt)
    }

    /// Averages reports for this mouse by day, over the seven days ending on this
    /// record's day. Days with no report are skipped rather than drawn as zero —
    /// a missing analysis is not evidence of no pain.
    private var trendPoints: [DailyPoint] {
        let calendar = Calendar.current
        let windowStart = calendar.date(byAdding: .day, value: -6, to: self.windowStart) ?? self.windowStart

        let inWindow = history.filter { candidate in
            candidate.mouseLabel == record.mouseLabel
                && candidate.createdAt >= windowStart
                && candidate.createdAt < windowEnd
        }

        let byDay = Dictionary(grouping: inWindow) { candidate in
            calendar.startOfDay(for: candidate.createdAt)
        }

        return byDay
            .map { day, records in
                let scores = records.map(\.totalScore)
                return DailyPoint(
                    day: day,
                    score: scores.reduce(0, +) / Double(scores.count),
                    isSample: records.allSatisfy(\.isSample)
                )
            }
            .sorted { $0.day < $1.day }
    }

    /// "Rising" means the last three days that have reports each go up. Three
    /// points is the smallest number that can show a direction, and requiring it
    /// keeps a single odd day from firing an alert.
    private var isTrendRising: Bool {
        let recent = trendPoints.suffix(3).map(\.score)
        guard recent.count == 3 else { return false }
        return recent[0] < recent[1] && recent[1] < recent[2]
    }

    private var risingMessage: String {
        let scores = trendPoints.suffix(3).map { $0.score.formatted(.number.precision(.fractionLength(1))) }
        let trend = scores.joined(separator: ", then ")
        let sampleNote = trendPoints.suffix(3).allSatisfy(\.isSample)
            ? " These days are sample data, so nothing is wrong with a real animal."
            : ""
        return "The last three days with reports average \(trend). Watch the animal by eye today and compare with the video.\(sampleNote)"
    }

    // MARK: - Text helpers

    private var scoreText: String {
        record.totalScore.formatted(.number.precision(.fractionLength(1)))
    }

    private var durationText: String {
        record.analysisSeconds.formatted(.number.precision(.fractionLength(1))) + " seconds"
    }

    private func percentText(_ value: Double) -> String {
        (value * 100).formatted(.number.precision(.fractionLength(0))) + "%"
    }

    /// One sentence describing the whole chart, so VoiceOver users get the same
    /// takeaway as people looking at the line.
    private var chartAccessibilitySummary: String {
        guard let first = trendPoints.first, let last = trendPoints.last else {
            return "No reports in the last 7 days."
        }

        let low = trendPoints.map(\.score).min() ?? first.score
        let high = trendPoints.map(\.score).max() ?? first.score

        var summary = "\(trendPoints.count) days with reports, from "
        summary += "\(first.score.formatted(.number.precision(.fractionLength(1)))) on "
        summary += "\(first.day.formatted(.dateTime.weekday(.wide))) to "
        summary += "\(last.score.formatted(.number.precision(.fractionLength(1)))) on "
        summary += "\(last.day.formatted(.dateTime.weekday(.wide))). "
        summary += "Lowest \(low.formatted(.number.precision(.fractionLength(1)))), "
        summary += "highest \(high.formatted(.number.precision(.fractionLength(1)))). "
        summary += isTrendRising ? "Rising over the last three days." : "Not rising over the last three days."

        if trendPoints.allSatisfy(\.isSample) {
            summary += " All points are sample data."
        }
        return summary
    }
}

#Preview {
    let container = PreviewData.makeContainer()
    let context = ModelContext(container)
    let descriptor = FetchDescriptor<WelfareRecord>(sortBy: [SortDescriptor(\.createdAt, order: .reverse)])
    let saved = (try? context.fetch(descriptor)) ?? []

    NavigationStack {
        ResultsView(record: saved.first ?? PreviewData.report())
    }
    .modelContainer(container)
}
