import SwiftUI

/// Small reusable pieces used by more than one screen.
///
/// Keeping them here means the accessibility rules (every badge and score has a
/// spoken label) are written once instead of copied into each view and drifting.

// MARK: - Banner

/// A message block for things a person must not miss: low confidence, sample
/// data, a rising trend, or an honest warning that a score is not a real
/// measurement.
///
/// The meaning never depends on color. Each banner always carries an SF Symbol
/// *and* a text title, so it still reads correctly in grayscale or with a
/// color-blindness palette.
struct InfoBanner: View {
    enum Tone {
        case info
        case warning
        case neutral

        /// Icon color only. Nothing is communicated by this alone.
        var iconColor: Color {
            switch self {
            case .info: return .blue
            case .warning: return .orange
            case .neutral: return .secondary
            }
        }

        var backgroundColor: Color {
            switch self {
            case .info: return Color.blue.opacity(0.10)
            case .warning: return Color.orange.opacity(0.12)
            case .neutral: return Color.secondary.opacity(0.10)
            }
        }
    }

    let tone: Tone
    let systemImage: String
    let title: String
    let message: String

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: systemImage)
                .imageScale(.large)
                .foregroundStyle(tone.iconColor)
                // The title text already says this; reading the symbol name too
                // would just be noise for VoiceOver.
                .accessibilityHidden(true)

            VStack(alignment: .leading, spacing: 4) {
                Text(title)
                    .font(.headline)
                    .foregroundStyle(.primary)
                Text(message)
                    .font(.subheadline)
                    // Secondary color still passes contrast on the tinted
                    // background; it is only a visual hierarchy hint.
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(tone.backgroundColor, in: RoundedRectangle(cornerRadius: 14, style: .continuous))
        // One swipe stops on the whole banner instead of three separate texts.
        .accessibilityElement(children: .combine)
    }
}

// MARK: - Chip

/// A tiny pill label such as "Placeholder scorer" or "Sample data".
///
/// Always symbol + words, never a bare colored dot.
struct TagChip: View {
    let text: String
    let systemImage: String
    var tint: Color = .secondary

    var body: some View {
        HStack(spacing: 4) {
            Image(systemName: systemImage)
                .foregroundStyle(tint)
            Text(text)
                .foregroundStyle(.primary)
        }
        .font(.caption.weight(.semibold))
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(tint.opacity(0.15), in: Capsule())
        // Read as one unit: "Placeholder scorer".
        .accessibilityElement(children: .combine)
    }
}

// MARK: - Score row

/// One labelled 0…N score with a bar.
///
/// Used for the five action units and the four activity bouts. The bar is
/// decorative; the number and the spoken value carry the meaning.
struct ScoreRow: View {
    let title: String
    let explanation: String?
    let value: Double
    let maximum: Double

    /// Shown instead of "x of y" when the number is a share rather than a score,
    /// for example "45%" in the activity breakdown.
    var valueText: String? = nil
    /// What VoiceOver should read instead of "x out of y" in that case.
    var spokenValue: String? = nil

    private var defaultValueText: String {
        value.formatted(.number.precision(.fractionLength(1)))
    }

    private var maximumText: String {
        maximum.formatted(.number.precision(.fractionLength(0)))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text(title)
                    .font(.subheadline.weight(.medium))
                Spacer(minLength: 8)
                Text(valueText ?? "\(defaultValueText) of \(maximumText)")
                    .font(.subheadline)
                    .monospacedDigit()
                    .foregroundStyle(.secondary)
            }

            ProgressView(value: value, total: maximum)
                .tint(.accentColor)

            if let explanation {
                Text(explanation)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        // The visual bar is not readable by VoiceOver, so state the numbers in
        // words and hide the separate texts from the reader.
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityValue(spokenValue ?? "\(defaultValueText) out of \(maximumText)")
        .accessibilityHint(explanation ?? "")
    }
}

// MARK: - Section card

/// A titled container so every screen has the same rhythm.
struct SectionCard<Content: View>: View {
    let title: String
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text(title)
                .font(.headline)
            content
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        // A translucent grey rather than a fixed light color, so the same card
        // looks right in dark mode without a separate palette.
        .background(Color.secondary.opacity(0.10), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}
