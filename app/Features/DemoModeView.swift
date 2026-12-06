import AVKit
import SwiftData
import SwiftUI

/// Demo mode: plays a clip that ships inside the app, then runs the analysis
/// pipeline on it.
///
/// This is the screen a judge will actually use, so it has to work with no mouse,
/// no camera, and no network. Everything it needs is in the app bundle.
struct DemoModeView: View {
    // Gives the screen a place to save finished reports. Local store only.
    @Environment(\.modelContext) private var modelContext

    /// `AVPlayer` is created on first appearance, not in a property initialiser,
    /// so the view can be constructed and previewed without touching a file.
    @State private var player: AVPlayer?

    // While an analysis runs: what to disable, what to show, and what went wrong.
    @State private var isAnalyzing = false
    @State private var progress: Double = 0
    @State private var stageText = "Ready"
    @State private var errorMessage: String?
    @State private var savedRecord: WelfareRecord?
    @State private var analysisTask: Task<Void, Never>?

    /// The scorer this screen will actually use: the trained model when it
    /// loads, the placeholder otherwise. Created once so the status chip and
    /// the analysis cannot disagree about which one is running.
    @State private var scorer: (any GrimaceScorer)?

    /// The one background job that loads the scorer. Kept so that the
    /// screen's `.task` and an early tap on "Analyze" await the *same* load
    /// instead of compiling the model twice.
    @State private var scorerLoadTask: Task<any GrimaceScorer, Never>?

    /// File name of the bundled clip. It must stay in sync with the resource
    /// `app/Demo/demo_mouse_clip.mp4` in the Xcode project.
    private let clipResourceName = "demo_mouse_clip"

    /// `nil` means the resource is missing from the bundle — a build mistake
    /// worth showing instead of crashing.
    private var clipURL: URL? {
        Bundle.main.url(forResource: clipResourceName, withExtension: "mp4")
    }

    /// Binding that drives the push to the results screen once a report is saved.
    /// Using a record (not a boolean) means the destination always has data.
    private var isShowingResults: Binding<Bool> {
        Binding(
            get: { savedRecord != nil },
            set: { isPresented in
                if !isPresented { savedRecord = nil }
            }
        )
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    intro
                    videoCard
                    analyzeSection
                    if let errorMessage {
                        InfoBanner(
                            tone: .warning,
                            systemImage: "exclamationmark.triangle.fill",
                            title: "Analysis did not finish",
                            message: errorMessage
                        )
                    }
                    placeholderNote
                }
                .padding()
            }
            .navigationTitle("Demo")
            .navigationBarTitleDisplayMode(.large)
            .navigationDestination(isPresented: isShowingResults) {
                if let savedRecord {
                    ResultsView(record: savedRecord)
                }
            }
            .task {
                preparePlayer()
                await prepareScorer()
            }
            .onDisappear {
                // Leaving the screen should stop background work rather than
                // finish an analysis nobody asked for any more.
                analysisTask?.cancel()
            }
        }
    }

    // MARK: - Sections

    private var intro: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Record 15 seconds, get a welfare report")
                .font(.title3.weight(.semibold))
            Text("This is a 10 second synthetic clip, not a real mouse. It is here so the whole flow can be tried without a lab, a camera, or a mouse.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder
    private var videoCard: some View {
        if player != nil {
            VideoPlayer(player: player)
                .aspectRatio(4.0 / 3.0, contentMode: .fit)
                .frame(maxWidth: .infinity)
                .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                .accessibilityLabel("Demo video")
                .accessibilityValue("A 10 second synthetic clip that stands in for a real mouse video.")
        } else {
            InfoBanner(
                tone: .warning,
                systemImage: "film.stack",
                title: "Demo clip is missing",
                message: "The video file \(clipResourceName).mp4 was not found in the app bundle. Rebuild the app so the resource is copied in."
            )
        }
    }

    private var analyzeSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Button {
                startAnalysis()
            } label: {
                Label(
                    isAnalyzing ? "Analyzing…" : "Analyze 10s demo clip",
                    systemImage: "waveform.path.ecg"
                )
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(isAnalyzing || clipURL == nil)
            .accessibilityHint("Samples frames from the bundled clip and estimates a pain score.")

            if isAnalyzing {
                VStack(alignment: .leading, spacing: 6) {
                    // Determinate bar: the pipeline reports real progress, so
                    // this moves at the speed of the actual work.
                    ProgressView(value: progress, total: 1)
                        .accessibilityLabel("Analysis progress")
                        .accessibilityValue("\(Int((progress * 100).rounded())) percent")

                    Text(stageText)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            } else {
                Text(stageText)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .accessibilityLabel("Status: \(stageText)")
            }
        }
    }

    private var placeholderNote: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                if isUsingPlaceholderScorer {
                    TagChip(text: "Placeholder scorer", systemImage: "questionmark.diamond", tint: .orange)
                } else {
                    TagChip(text: "Trained model", systemImage: "brain", tint: .green)
                }
                TagChip(text: "Works offline", systemImage: "wifi.slash", tint: .secondary)
            }

            if isUsingPlaceholderScorer {
                Text("No trained model is bundled yet. Scores here come from simple brightness and contrast measurements on each frame, so they are a shape for the screens to fill in — not a welfare result. Every report made with the placeholder is marked and asks for a human to check the video.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.top, 4)
    }

    /// Whether the scorer actually in use is the placeholder.
    ///
    /// This asks the loaded instance, not whether a model file exists: a
    /// bundled model that fails to load quietly falls back to the placeholder,
    /// and the UI must not keep claiming "Trained model" when that happens.
    /// Before the scorer is created we assume the placeholder, so the screen
    /// never over-claims.
    private var isUsingPlaceholderScorer: Bool {
        scorer?.isPlaceholder ?? true
    }

    // MARK: - Actions

    private func preparePlayer() {
        guard player == nil else { return }
        guard let clipURL else { return }
        let created = AVPlayer(url: clipURL)
        // Stop on the last frame instead of looping, so a paused player still
        // shows something useful.
        created.actionAtItemEnd = .pause
        player = created
        created.play()
    }

    /// Picks the scorer once per screen. Loading a Core ML model is not free,
    /// so we keep the instance for both the status chip and the analysis.
    ///
    /// The view runs on the main actor, so the load itself is pushed to a
    /// detached task: compiling the model must never freeze scrolling or the
    /// video player. Only the final assignment to `scorer` happens back here
    /// on the main actor, where `@State` lives.
    private func prepareScorer() async {
        if scorer != nil { return }
        let loaded = await scorerLoader().value
        if scorer == nil { scorer = loaded }
    }

    /// Returns the shared loading task, starting it the first time.
    ///
    /// `Task.detached` (not `Task {}`) so the work does not inherit the main
    /// actor. The result type `any GrimaceScorer` is `Sendable` because the
    /// protocol requires it, so it can cross back to the main actor safely.
    private func scorerLoader() -> Task<any GrimaceScorer, Never> {
        if let scorerLoadTask { return scorerLoadTask }
        let task = Task.detached(priority: .userInitiated) {
            GrimaceScorerFactory.makeDefault()
        }
        scorerLoadTask = task
        return task
    }

    /// Kicks off frame sampling and scoring.
    ///
    /// `Task { }` here inherits the main actor, so every `@State` write below is
    /// safe. The analysis itself is a separate detached task inside
    /// `ClipAnalyzer`, so the decoding and scoring happen off the main thread and
    /// the UI stays responsive.
    private func startAnalysis() {
        guard let clipURL, !isAnalyzing else { return }

        errorMessage = nil
        savedRecord = nil
        isAnalyzing = true
        progress = 0
        stageText = "Reading video…"

        analysisTask = Task {
            // Reuse the scorer the status chip describes. If the person tapped
            // before it finished loading, wait for that same background load
            // (never load on the main thread here).
            let activeScorer: any GrimaceScorer
            if let scorer {
                activeScorer = scorer
            } else {
                stageText = "Loading model…"
                activeScorer = await scorerLoader().value
                if scorer == nil { scorer = activeScorer }
            }

            let analyzer = ClipAnalyzer(
                reader: VideoReader(framesPerSecond: 5),
                scorer: activeScorer
            )

            do {
                for try await update in analyzer.analyze(url: clipURL, mouseLabel: SampleHistory.demoMouseLabel) {
                    switch update {
                    case .progress(let fraction, let stage):
                        progress = fraction
                        stageText = stage

                    case .finished(let report):
                        progress = 1
                        stageText = "Saving report on this device…"
                        save(report)
                        stageText = "Report saved"
                    }
                }
                if Task.isCancelled {
                    progress = 0
                    stageText = "Analysis stopped"
                }
            } catch is CancellationError {
                progress = 0
                stageText = "Analysis stopped"
            } catch {
                progress = 0
                stageText = "Ready"
                errorMessage = error.localizedDescription
            }
            isAnalyzing = false
        }
    }

    /// Saves the finished report as a SwiftData record and shows the results.
    private func save(_ report: ClipWelfareReport) {
        let record = WelfareRecord(report: report)
        modelContext.insert(record)

        do {
            try modelContext.save()
        } catch {
            // The record is still in memory and can be displayed, but the person
            // needs to know it will not be there next launch.
            errorMessage = "The report is ready to view but could not be saved: \(error.localizedDescription)"
        }
        savedRecord = record
    }
}

#Preview {
    DemoModeView()
        .modelContainer(for: WelfareRecord.self, inMemory: true)
}
