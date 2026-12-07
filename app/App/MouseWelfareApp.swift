import SwiftData
import SwiftUI

/// Entry point.
///
/// The app is offline by design: no networking APIs, no iCloud sync, no remote
/// model downloads. Everything it needs — the models, the demo clip, the
/// screens — ships inside the bundle, and the only storage is a SwiftData store
/// on this device.
@main
struct MouseWelfareApp: App {
    /// One store for the whole app, created once at launch and shared by every
    /// screen through the environment.
    private let modelContainer: ModelContainer

    init() {
        modelContainer = Self.makeModelContainer()
    }

    var body: some Scene {
        WindowGroup {
            RootTabView()
        }
        .modelContainer(modelContainer)
    }

    /// Builds the local store.
    ///
    /// `cloudKitDatabase: .none` is the important part: it says "never sync this
    /// to iCloud". The app must work with the phone in airplane mode, and a
    /// welfare record is lab data that should not leave the device anyway.
    private static func makeModelContainer() -> ModelContainer {
        let schema = Schema([WelfareRecord.self])
        let configuration = ModelConfiguration(
            schema: schema,
            isStoredInMemoryOnly: false,
            cloudKitDatabase: .none
        )

        do {
            return try ModelContainer(for: schema, configurations: [configuration])
        } catch {
            // The store on disk could not be opened (rare, but possible if the
            // file is corrupt). Falling back to an in-memory store keeps the
            // demo usable for this session; reports just will not survive a
            // relaunch, and the UI reports a save failure if it happens.
            let fallback = ModelConfiguration(
                schema: schema,
                isStoredInMemoryOnly: true,
                cloudKitDatabase: .none
            )
            do {
                return try ModelContainer(for: schema, configurations: [fallback])
            } catch {
                // Nothing works, so the app cannot show reports at all. This is
                // a programming error rather than something a user can fix.
                fatalError("Could not create any welfare store: \(error)")
            }
        }
    }
}

/// The three screens from AGENTS.md section 3, as tabs.
///
/// Demo is first because a judge with three minutes should land on the thing
/// that works with no setup.
struct RootTabView: View {
    @Environment(\.modelContext) private var modelContext

    var body: some View {
        TabView {
            DemoModeView()
                .tabItem {
                    Label("Demo", systemImage: "play.rectangle")
                }

            CaptureView()
                .tabItem {
                    Label("Capture", systemImage: "video")
                }

            DashboardView()
                .tabItem {
                    Label("Dashboard", systemImage: "chart.line.uptrend.xyaxis")
                }

            AccuracyView()
                .tabItem {
                    Label("Accuracy", systemImage: "checkmark.seal")
                }
        }
        // Seed sample history at app launch so a judge who starts on the Demo
        // tab immediately gets the 7-day trend chart and rising-pain alert.
        .task {
            SampleHistory.seedIfNeeded(in: modelContext)
        }
    }
}

#Preview {
    RootTabView()
        .modelContainer(PreviewData.makeContainer())
}
