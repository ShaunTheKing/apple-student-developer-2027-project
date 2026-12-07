import AVKit
import CoreTransferable
import PhotosUI
import SwiftData
import SwiftUI
import UIKit
import UniformTypeIdentifiers

/// Capture or import a short clip, preview it, and run the same offline
/// analysis pipeline the Demo screen uses.
///
/// Everything stays on the device: recording writes a temporary file, the
/// Photos picker copies the chosen movie into a temporary file, and the
/// analyzer never touches the network (competition rule: fully offline).
struct CaptureView: View {
    // Gives the screen a place to save finished reports. Local store only.
    @Environment(\.modelContext) private var modelContext

    /// Existing reports, used only to offer quick-pick mouse labels. Sample
    /// data is filtered out so "Sample mouse (demo)" never becomes a real label.
    @Query(sort: \WelfareRecord.createdAt, order: .reverse)
    private var history: [WelfareRecord]

    /// What the person typed. Empty means "use the default label".
    @State private var mouseLabelInput = ""

    @State private var selectedPhotoItem: PhotosPickerItem?
    @State private var isShowingCamera = false

    /// The clip being previewed/analyzed, always a file in the temporary
    /// directory. `player` mirrors it for the `VideoPlayer`.
    @State private var clipURL: URL?
    @State private var player: AVPlayer?

    // While an analysis or Photos import runs: what to disable, what to show, and what went wrong.
    @State private var isImporting = false
    @State private var isAnalyzing = false
    @State private var progress: Double = 0
    @State private var stageText = "Ready"
    @State private var errorMessage: String?
    @State private var savedRecord: WelfareRecord?
    @State private var analysisTask: Task<Void, Never>?

    /// Maximum allowed duration for imported clips so frame sampling at 5 fps
    /// stays fast and well within device memory limits.
    private static let maxImportedClipSeconds: Double = 25.0

    /// The scorer this screen will actually use: the trained model when it
    /// loads, the placeholder otherwise. Created once so the status chip and
    /// the analysis cannot disagree about which one is running.
    @State private var scorer: (any GrimaceScorer)?

    /// The one background job that loads the scorer, shared by the screen's
    /// `.task` and an early tap on "Analyze clip" (never load Core ML on the
    /// main actor).
    @State private var scorerLoadTask: Task<any GrimaceScorer, Never>?

    /// Binding that drives the push to the results screen once a report is
    /// saved. Using a record (not a boolean) means the destination always has
    /// data.
    private var isShowingResults: Binding<Bool> {
        Binding(
            get: { savedRecord != nil },
            set: { isPresented in
                if !isPresented { savedRecord = nil }
            }
        )
    }

    /// The camera does not exist on the simulator (and on a few iPads), so the
    /// Record button is only offered when the device can actually record.
    private var isCameraAvailable: Bool {
        UIImagePickerController.isSourceTypeAvailable(.camera)
    }

    /// Trimmed input, or "Mouse 1" when the field is empty.
    private var effectiveMouseLabel: String {
        let trimmed = mouseLabelInput.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? "Mouse 1" : trimmed
    }

    /// Distinct labels already saved on this device, newest first, without the
    /// sample data. Offered as quick picks so a daily check of the same animal
    /// keeps the same name.
    private var knownMouseLabels: [String] {
        var seen = Set<String>()
        return history
            .filter { !$0.isSample }
            .map(\.mouseLabel)
            .filter { !$0.isEmpty && seen.insert($0).inserted }
    }

    /// Whether the scorer actually in use is the placeholder. Asks the loaded
    /// instance, not whether a model file exists, so a failed model load never
    /// keeps claiming "Trained model". Before loading we assume placeholder.
    private var isUsingPlaceholderScorer: Bool {
        scorer?.isPlaceholder ?? true
    }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    intro
                    labelCard
                    clipCard
                    if clipURL != nil {
                        previewCard
                        analyzeSection
                    }
                    if let errorMessage {
                        InfoBanner(
                            tone: .warning,
                            systemImage: "exclamationmark.triangle.fill",
                            title: "Something did not work",
                            message: errorMessage
                        )
                    }
                    placeholderNote
                }
                .padding()
            }
            .navigationTitle("Capture")
            .navigationBarTitleDisplayMode(.large)
            .navigationDestination(isPresented: isShowingResults) {
                if let savedRecord {
                    ResultsView(record: savedRecord)
                }
            }
            .task {
                await prepareScorer()
            }
            .task(id: selectedPhotoItem) {
                await importSelectedPhotoIfNeeded()
            }
            .onDisappear {
                // Pause playback when pushing ResultsView or switching tabs,
                // without deleting the clip (so coming back keeps the preview).
                player?.pause()
            }
            .fullScreenCover(isPresented: $isShowingCamera) {
                CameraRecorder { outcome in
                    isShowingCamera = false
                    handleCameraOutcome(outcome)
                }
                .ignoresSafeArea()
            }
        }
    }

    // MARK: - Sections

    private var intro: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Record 15 seconds, get a welfare report")
                .font(.title3.weight(.semibold))
            Text("Record a short clip of one mouse, or import one from Photos. The clip is analyzed on this device and saved with the label you choose.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    private var labelCard: some View {
        SectionCard(title: "Mouse label") {
            TextField("Mouse 1", text: $mouseLabelInput)
                .textFieldStyle(.roundedBorder)
                .textInputAutocapitalization(.words)
                .submitLabel(.done)
                .accessibilityLabel("Mouse label")
                .accessibilityHint("Names the mouse this report belongs to. Leave empty to use Mouse 1.")

            if !knownMouseLabels.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Recent mice")
                        .font(.caption)
                        .foregroundStyle(.secondary)

                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(knownMouseLabels, id: \.self) { label in
                                Button(label) {
                                    mouseLabelInput = label
                                }
                                .buttonStyle(.bordered)
                                .accessibilityHint("Reuses this label for another daily check of the same mouse.")
                            }
                        }
                    }
                }
            }
        }
    }

    private var clipCard: some View {
        SectionCard(title: "Clip") {
            if isCameraAvailable {
                Button {
                    isShowingCamera = true
                } label: {
                    Label("Record 15 seconds", systemImage: "video.fill")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .accessibilityHint("Opens the camera and records a clip of at most 15 seconds.")
            } else {
                InfoBanner(
                    tone: .neutral,
                    systemImage: "video.slash",
                    title: "Camera unavailable",
                    message: "This device has no camera. Import a clip from Photos instead."
                )
            }

            PhotosPicker(selection: $selectedPhotoItem, matching: .videos) {
                Label("Import from Photos", systemImage: "photo.on.rectangle")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.bordered)
            .controlSize(.large)
            .accessibilityHint("Opens your photo library. Only videos can be picked, and the file is copied on this device.")
        }
    }

    @ViewBuilder
    private var previewCard: some View {
        if let player {
            VStack(alignment: .trailing, spacing: 6) {
                VideoPlayer(player: player)
                    .aspectRatio(4.0 / 3.0, contentMode: .fit)
                    .frame(maxWidth: .infinity)
                    .clipShape(RoundedRectangle(cornerRadius: 14, style: .continuous))
                    .accessibilityElement(children: .contain)
                    .accessibilityLabel("Selected clip preview")

                Button(role: .destructive) {
                    clearClip()
                } label: {
                    Label("Clear clip", systemImage: "trash")
                        .font(.footnote)
                }
                .disabled(isAnalyzing || isImporting)
            }
        }
    }

    private var analyzeSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            Button {
                startAnalysis()
            } label: {
                Label(
                    isAnalyzing ? "Analyzing…" : "Analyze clip",
                    systemImage: "waveform.path.ecg"
                )
                .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .disabled(isAnalyzing || isImporting || clipURL == nil)
            .accessibilityHint("Samples frames from the selected clip and estimates a pain score.")

            if isImporting {
                HStack(spacing: 8) {
                    ProgressView()
                    Text("Importing video…")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
            } else if isAnalyzing {
                VStack(alignment: .leading, spacing: 6) {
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

    // MARK: - Clip selection and cleanup

    /// Shows a new clip and removes the previous temporary file.
    private func selectClip(at url: URL) {
        // A running analysis belongs to the old clip; stop it before swapping.
        analysisTask?.cancel()
        analysisTask = nil
        isAnalyzing = false
        savedRecord = nil
        errorMessage = nil
        progress = 0
        stageText = "Ready"

        removeClipFile()
        clipURL = url
        player = AVPlayer(url: url)
    }

    /// Clears the current clip and deletes its temporary file.
    private func clearClip() {
        analysisTask?.cancel()
        analysisTask = nil
        isAnalyzing = false
        savedRecord = nil
        errorMessage = nil
        progress = 0
        stageText = "Ready"
        removeClipFile()
    }

    /// Deletes the temporary clip, if any, and stops playback.
    private func removeClipFile() {
        player?.pause()
        player = nil
        if let clipURL {
            try? FileManager.default.removeItem(at: clipURL)
        }
        clipURL = nil
    }

    private func handleCameraOutcome(_ outcome: CameraCaptureOutcome) {
        switch outcome {
        case .recorded(let url):
            selectClip(at: url)
        case .cancelled:
            break
        case .failed:
            errorMessage = "The recorded video could not be read. Try recording again or import a clip from Photos."
        }
    }

    /// Copies the picked movie into a temporary file (done by
    /// `MovieTransferable`), verifies its duration, and previews it.
    private func importSelectedPhotoIfNeeded() async {
        guard let item = selectedPhotoItem else { return }
        isImporting = true
        errorMessage = nil
        defer {
            isImporting = false
            // Reset so picking the same Photos item a second time still triggers `.task(id:)`.
            if selectedPhotoItem == item {
                selectedPhotoItem = nil
            }
        }

        do {
            guard let movie = try await item.loadTransferable(type: MovieTransferable.self) else {
                errorMessage = "That item is not a video this app can read."
                return
            }

            if Task.isCancelled {
                try? FileManager.default.removeItem(at: movie.url)
                return
            }

            let asset = AVURLAsset(url: movie.url)
            let duration = try await asset.load(.duration)

            if Task.isCancelled {
                try? FileManager.default.removeItem(at: movie.url)
                return
            }

            let seconds = CMTimeGetSeconds(duration)
            if !seconds.isFinite || seconds <= 0 {
                try? FileManager.default.removeItem(at: movie.url)
                errorMessage = "Could not read the length of that video. Try another clip."
                return
            }
            if seconds > Self.maxImportedClipSeconds {
                try? FileManager.default.removeItem(at: movie.url)
                errorMessage = "This clip is \(Int(seconds.rounded())) seconds long. Please choose a clip of \(Int(Self.maxImportedClipSeconds)) seconds or less so analysis stays fast and fits in memory."
                return
            }

            selectClip(at: movie.url)
        } catch is CancellationError {
            // Another pick replaced this one; nothing to report.
        } catch {
            errorMessage = "The video could not be imported: \(error.localizedDescription)"
        }
    }

    // MARK: - Scorer loading

    /// Picks the scorer once per screen. Loading a Core ML model is not free,
    /// so the instance is kept for both the status chip and the analysis.
    private func prepareScorer() async {
        if scorer != nil { return }
        let loaded = await scorerLoader().value
        if scorer == nil { scorer = loaded }
    }

    /// Returns the shared loading task, starting it the first time.
    ///
    /// `Task.detached` (not `Task {}`) so the work does not inherit the main
    /// actor; only the final assignment back in the view touches `@State`.
    private func scorerLoader() -> Task<any GrimaceScorer, Never> {
        if let scorerLoadTask { return scorerLoadTask }
        let task = Task.detached(priority: .userInitiated) {
            GrimaceScorerFactory.makeDefault()
        }
        scorerLoadTask = task
        return task
    }

    // MARK: - Analysis

    /// Kicks off frame sampling and scoring on the selected clip.
    ///
    /// `Task { }` here inherits the main actor, so every `@State` write below is
    /// safe. `ClipAnalyzer` does the decoding and scoring in its own detached
    /// task, so the UI stays responsive.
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

            var didFinishReport = false
            do {
                for try await update in analyzer.analyze(url: clipURL, mouseLabel: effectiveMouseLabel) {
                    switch update {
                    case .progress(let fraction, let stage):
                        progress = fraction
                        stageText = stage

                    case .finished(let report):
                        progress = 1
                        stageText = "Saving report on this device…"
                        save(report)
                        stageText = "Report saved"
                        didFinishReport = true
                    }
                }
                if Task.isCancelled && !didFinishReport {
                    progress = 0
                    stageText = "Analysis stopped"
                }
            } catch is CancellationError {
                if !didFinishReport {
                    progress = 0
                    stageText = "Analysis stopped"
                }
            } catch {
                progress = 0
                stageText = "Ready"
                errorMessage = error.localizedDescription
            }
            isAnalyzing = false
            analysisTask = nil
        }
    }

    /// Saves the finished report as a SwiftData record and shows the results.
    private func save(_ report: ClipWelfareReport) {
        let record = WelfareRecord(report: report, isSample: false)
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

// MARK: - Camera

/// What came back from the camera sheet.
private enum CameraCaptureOutcome {
    case recorded(URL)
    case cancelled
    case failed
}

/// Thin wrapper around `UIImagePickerController` for camera video.
///
/// `UIImagePickerController` is the shortest path to a camera UI without
/// building an `AVCaptureSession` from scratch. It records at most 15 seconds at
/// medium quality, then the coordinator copies the system's temporary file into
/// our own temporary file so it survives the picker being dismissed.
private struct CameraRecorder: UIViewControllerRepresentable {
    let onFinish: (CameraCaptureOutcome) -> Void

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let picker = UIImagePickerController()
        picker.sourceType = .camera
        picker.mediaTypes = [UTType.movie.identifier]
        picker.cameraCaptureMode = .video
        picker.videoMaximumDuration = 15
        picker.videoQuality = .typeMedium
        picker.delegate = context.coordinator
        return picker
    }

    func updateUIViewController(_ uiViewController: UIImagePickerController, context: Context) {}

    func makeCoordinator() -> Coordinator {
        Coordinator(onFinish: onFinish)
    }

    @MainActor
    final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        private let onFinish: (CameraCaptureOutcome) -> Void

        init(onFinish: @escaping (CameraCaptureOutcome) -> Void) {
            self.onFinish = onFinish
        }

        func imagePickerController(
            _ picker: UIImagePickerController,
            didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]
        ) {
            // Let SwiftUI's fullScreenCover binding (`isShowingCamera = false`)
            // dismiss the picker once so UIKit and SwiftUI never double-dismiss.
            guard let source = info[.mediaURL] as? URL else {
                onFinish(.failed)
                return
            }

            if let copied = Self.copyToTemporaryFile(source) {
                onFinish(.recorded(copied))
            } else {
                onFinish(.failed)
            }
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) {
            onFinish(.cancelled)
        }

        /// The picker's file lives in a system temporary location that may be
        /// cleaned up, so keep our own copy with a unique name.
        private static func copyToTemporaryFile(_ source: URL) -> URL? {
            let fileManager = FileManager.default
            let destination = fileManager.temporaryDirectory
                .appendingPathComponent("recorded-\(UUID().uuidString)")
                .appendingPathExtension(source.pathExtension.isEmpty ? "mov" : source.pathExtension)

            do {
                try fileManager.copyItem(at: source, to: destination)
                return destination
            } catch {
                return nil
            }
        }
    }
}

// MARK: - Photos import

/// Turns a picked Photos video into a local file URL.
///
/// `FileRepresentation` asks Photos for the movie file and hands it to us; we
/// copy it into the app's temporary directory because the received file is
/// owned by the system and can disappear once the transfer completes.
private struct MovieTransferable: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { movie in
            SentTransferredFile(movie.url)
        } importing: { received in
            let destination = FileManager.default.temporaryDirectory
                .appendingPathComponent("imported-\(UUID().uuidString)")
                .appendingPathExtension(received.file.pathExtension.isEmpty ? "mov" : received.file.pathExtension)

            try FileManager.default.copyItem(at: received.file, to: destination)
            return MovieTransferable(url: destination)
        }
    }
}

#Preview {
    CaptureView()
        .modelContainer(for: WelfareRecord.self, inMemory: true)
}
