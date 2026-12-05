import SwiftData
import SwiftUI

/// Small helpers so Xcode previews show a screen with realistic content instead
/// of empty lists.
///
/// This file only builds in-memory data for the canvas. It is never used by the
/// running app and it does not touch the on-device store.
enum PreviewData {
    /// A store with a week of sample reports for one mouse.
    static func makeContainer() -> ModelContainer {
        // `isStoredInMemoryOnly` keeps preview data out of the real database.
        let configuration = ModelConfiguration(isStoredInMemoryOnly: true, cloudKitDatabase: .none)
        let container = try! ModelContainer(for: WelfareRecord.self, configurations: configuration)

        let context = ModelContext(container)
        let calendar = Calendar.current
        let totals: [Double] = [1.5, 2.0, 1.5, 2.5, 3.0, 5.0, 6.0]

        for (offset, total) in totals.enumerated() {
            let day = calendar.date(
                byAdding: .day,
                value: -(totals.count - 1 - offset),
                to: calendar.startOfDay(for: Date())
            ) ?? Date()

            let perUnit = total / Double(ActionUnit.allCases.count)
            context.insert(
                WelfareRecord(
                    mouseLabel: "Sample mouse (demo)",
                    createdAt: day,
                    totalScore: total,
                    confidence: 0.55,
                    isPlaceholder: true,
                    isSample: true,
                    orbitalTightening: perUnit,
                    noseBulge: perUnit,
                    cheekBulge: perUnit,
                    earPosition: perUnit,
                    whiskerChange: perUnit,
                    sampledFrameCount: 50,
                    analysisSeconds: 1.8,
                    activeFraction: 0.45,
                    restingFraction: 0.30,
                    groomingFraction: 0.15,
                    hunchedFraction: 0.10,
                    activityNote: "Placeholder pattern."
                )
            )
        }

        try? context.save()
        return container
    }

    /// The most recent sample report from `makeContainer`, for previews that show
    /// a single result.
    static func report() -> WelfareRecord {
        WelfareRecord(
            mouseLabel: "Sample mouse (demo)",
            totalScore: 6,
            confidence: 0.55,
            isPlaceholder: true,
            isSample: true,
            orbitalTightening: 1.5,
            noseBulge: 1,
            cheekBulge: 1.5,
            earPosition: 1,
            whiskerChange: 1,
            sampledFrameCount: 50,
            analysisSeconds: 1.8,
            activeFraction: 0.45,
            restingFraction: 0.30,
            groomingFraction: 0.15,
            hunchedFraction: 0.10,
            activityNote: "Placeholder pattern."
        )
    }
}
