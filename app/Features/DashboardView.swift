import SwiftData
import SwiftUI

/// The dashboard: what has been analysed on this device, newest first.
///
/// It reads straight from the local SwiftData store with `@Query`, so a report
/// saved in Demo mode shows up here with no extra plumbing. Nothing leaves the
/// phone.
struct DashboardView: View {
    @Environment(\.modelContext) private var modelContext

    /// Every saved report, newest first.
    @Query(sort: \WelfareRecord.createdAt, order: .reverse)
    private var records: [WelfareRecord]

    var body: some View {
        NavigationStack {
            Group {
                if records.isEmpty {
                    emptyState
                } else {
                    list
                }
            }
            .navigationTitle("Dashboard")
            .task {
                // First launch only: a week of example reports, all marked as
                // sample data, so the trend chart has something to draw.
                SampleHistory.seedIfNeeded(in: modelContext)
            }
        }
    }

    // MARK: - List

    private var list: some View {
        List {
            if let latest = records.first {
                Section("Latest report") {
                    NavigationLink {
                        ResultsView(record: latest)
                    } label: {
                        row(for: latest)
                    }
                }
            }

            Section {
                ForEach(Array(records.prefix(20))) { record in
                    NavigationLink {
                        ResultsView(record: record)
                    } label: {
                        row(for: record)
                    }
                }
            } header: {
                Text("Recent reports")
            } footer: {
                if records.allSatisfy(\.isSample) {
                    Text("These are sample reports that ship with the app. Analyse a clip in the Demo tab to add a real one.")
                }
            }
        }
    }

    private func row(for record: WelfareRecord) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(record.mouseLabel)
                    .font(.headline)
                Spacer(minLength: 8)
                Text(scoreText(record.totalScore))
                    .font(.headline)
                    .monospacedDigit()
                Text("of 10")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 8) {
                Text(record.createdAt.formatted(date: .abbreviated, time: .shortened))
                    .font(.caption)
                    .foregroundStyle(.secondary)

                if record.needsHumanReview {
                    TagChip(text: "Check by eye", systemImage: "eye", tint: .orange)
                }
                if record.isSample {
                    TagChip(text: "Sample", systemImage: "shippingbox", tint: .secondary)
                }
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(rowAccessibilityLabel(for: record))
    }

    // MARK: - Empty state

    private var emptyState: some View {
        ContentUnavailableView {
            Label("No reports yet", systemImage: "waveform.path.ecg")
        } description: {
            Text("Open the Demo tab and analyse the bundled clip to create the first report.")
        }
    }

    // MARK: - Text

    private func scoreText(_ score: Double) -> String {
        score.formatted(.number.precision(.fractionLength(1)))
    }

    /// Everything in the row, as one sentence. "Check by eye" and "Sample" are
    /// spoken, not just shown, because on screen they are small chips.
    private func rowAccessibilityLabel(for record: WelfareRecord) -> String {
        var parts: [String] = [
            record.mouseLabel,
            "pain estimate \(scoreText(record.totalScore)) out of 10",
            record.createdAt.formatted(date: .long, time: .shortened)
        ]
        if record.needsHumanReview {
            parts.append("low confidence, check by eye")
        }
        if record.isSample {
            parts.append("sample data")
        }
        return parts.joined(separator: ", ")
    }
}

#Preview {
    DashboardView()
        .modelContainer(PreviewData.makeContainer())
}
