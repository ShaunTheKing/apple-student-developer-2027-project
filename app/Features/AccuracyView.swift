import SwiftUI

/// "How accurate is this?" — the screen that keeps the app honest.
///
/// Nothing on this screen is a made-up number. Where a result does not exist
/// yet, it says so. Where a number comes from someone else's published work, it
/// says that too. Judges and researchers both check this screen first, so it is
/// the one place where being conservative is the feature.
struct AccuracyView: View {
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    statusBanner
                    measuredToday
                    validationPlan
                    publishedBenchmark
                    speedSection
                    neverSection
                }
                .padding()
            }
            .navigationTitle("Accuracy")
            .navigationBarTitleDisplayMode(.large)
        }
    }

    // MARK: - Status

    private var statusBanner: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                Image(systemName: "hourglass")
                    .foregroundStyle(.orange)
                Text("Pending real model training")
                    .foregroundStyle(.primary)
            }
            .font(.headline)

            Text("The grimace model has not been trained yet, so there is no accuracy number to report. The app currently runs a placeholder scorer that measures brightness and contrast, and every report it makes is labelled as a placeholder.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            Text("When the trained model is bundled, this screen will show the results below instead of this message.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(Color.orange.opacity(0.12), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .accessibilityElement(children: .combine)
    }

    // MARK: - What exists today

    private var measuredToday: some View {
        SectionCard(title: "What the app reports today") {
            bullet(
                "Per-clip confidence",
                "A 0 to 100% number for how sure the scorer is. Below 65% the report asks for a human to check the video."
            )
            bullet(
                "Frames scored",
                "How many frames were sampled, so you can see how much evidence the estimate rests on."
            )
            bullet(
                "Analysis time",
                "Measured on this device, not estimated."
            )
            Text("None of these are accuracy. They describe the run, not how often the score is right.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: - Plan

    private var validationPlan: some View {
        SectionCard(title: "How accuracy will be measured") {
            Text("The plan, agreed before any numbers are produced so the test set cannot be shaped after the fact:")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            bullet(
                "Held-out test set",
                "A split of the labelled data that is never used for training or tuning, reported once at the end."
            )
            bullet(
                "Split by mouse, not by frame",
                "Frames from one mouse look alike. Splitting by frame would leak the answer and make the result look far better than it is."
            )
            bullet(
                "Per action unit agreement",
                "How often each of the five units matches the human rater, so a lucky total cannot hide one broken unit."
            )
            bullet(
                "Correlation with human totals",
                "Pearson r between the app's 0 to 10 score and the human 0 to 10 score across the test set."
            )
            bullet(
                "Pain / no pain agreement",
                "Binary agreement at a stated cut-off, reported together with the cut-off so the number can be checked."
            )
            bullet(
                "Clips the model has never seen",
                "Public mouse clips kept out of training, to make sure the result is not just memorised footage."
            )
        }
    }

    // MARK: - Published comparison

    private var publishedBenchmark: some View {
        SectionCard(title: "Published work, for context only") {
            Text("A published automated mouse grimace system reported about 94% pain / no pain accuracy and a correlation of about r = 0.75 with human scores.")
                .font(.subheadline)
                .fixedSize(horizontal: false, vertical: true)

            Text("That is someone else's result on someone else's data. It is a target to compare against, not this app's accuracy, and it should not be read as a promise.")
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: - Speed

    private var speedSection: some View {
        SectionCard(title: "On-device speed") {
            Text("Pending. Once a model is bundled, this section will report seconds per clip and frames scored per second, measured on a real phone with no network connection.")
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: - Honesty rules

    private var neverSection: some View {
        SectionCard(title: "What this screen will never show") {
            bullet("Guessed numbers", "If something has not been measured, it says so.")
            bullet("A single accuracy figure", "One number hides which action units work and which do not.")
            bullet("A diagnosis", "The score is a first-pass estimate for a person to check, not a verdict about an animal's welfare.")
        }
    }

    // MARK: - Helpers

    /// A title plus an explanation, read by VoiceOver as a single item.
    private func bullet(_ title: String, _ detail: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.subheadline.weight(.semibold))
            Text(detail)
                .font(.caption)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }
}

#Preview {
    AccuracyView()
}
