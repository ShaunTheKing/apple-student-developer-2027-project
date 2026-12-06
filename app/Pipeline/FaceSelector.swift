import CoreGraphics
import Foundation

// MARK: - Grayscale working image

/// A small 8-bit grayscale bitmap: one byte per pixel, row-major, 0 = black,
/// 255 = white.
///
/// Why a shared type? Three stages of the pipeline need the same cheap
/// operation: "draw this `CGImage` into a small grey buffer and give me the
/// bytes". Face selection measures sharpness, body masking compares frames
/// against a background, and behavior features measure frame-to-frame motion.
/// Writing the CoreGraphics drawing code once means the three stages cannot
/// disagree about pixel layout.
///
/// Row order: CoreGraphics' *drawing* coordinates put the origin at the
/// bottom-left, but a bitmap context stores the **top** row of the image first
/// in memory. So `pixels[0..<width]` is the top of the picture — the same row
/// order as a `CVPixelBuffer`, which lets Vision masks map straight onto these
/// buffers without flipping.
struct GrayImage: Sendable {
    let width: Int
    let height: Int
    let pixels: [UInt8]

    init(width: Int, height: Int, pixels: [UInt8]) {
        precondition(width > 0 && height > 0, "A grey image needs a positive size.")
        precondition(pixels.count == width * height, "Pixel count must match width × height.")
        self.width = width
        self.height = height
        self.pixels = pixels
    }

    /// Reads one pixel. Bounds are the caller's responsibility; the pipeline
    /// only ever loops inside `0..<width` and `0..<height`.
    subscript(x: Int, y: Int) -> UInt8 {
        pixels[y * width + x]
    }

    /// Average brightness on the 0…255 scale.
    var meanLuma: Double {
        guard !pixels.isEmpty else { return 0 }
        var total = 0.0
        for byte in pixels { total += Double(byte) }
        return total / Double(pixels.count)
    }

    /// Draws `image` into a grey buffer of exactly `width` × `height`.
    ///
    /// Returns `nil` only if CoreGraphics refuses to make the context, which
    /// would mean the requested size was invalid. Callers treat that as "this
    /// frame cannot be measured" instead of crashing.
    static func make(from image: CGImage, width: Int, height: Int) -> GrayImage? {
        guard width > 0, height > 0 else { return nil }

        var pixels = [UInt8](repeating: 0, count: width * height)
        let colorSpace = CGColorSpaceCreateDeviceGray()

        let didDraw: Bool = pixels.withUnsafeMutableBytes { buffer in
            guard
                let context = CGContext(
                    data: buffer.baseAddress,
                    width: width,
                    height: height,
                    bitsPerComponent: 8,
                    bytesPerRow: width,
                    space: colorSpace,
                    bitmapInfo: CGImageAlphaInfo.none.rawValue
                )
            else { return false }

            // Medium interpolation is a good compromise: enough smoothing that
            // a downscaled frame still looks like the scene, cheap enough to do
            // dozens of times per clip.
            context.interpolationQuality = .medium
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }

        guard didDraw else { return nil }
        return GrayImage(width: width, height: height, pixels: pixels)
    }

    /// Draws `image` into a grey buffer whose longest side is `maximumSide`,
    /// keeping the original aspect ratio.
    ///
    /// Sharpness is a local-contrast measure, so squashing a wide frame into a
    /// square would distort exactly the edges we are measuring. Fitting instead
    /// of stretching keeps the number comparable between portrait and landscape
    /// clips.
    static func make(from image: CGImage, fitting maximumSide: Int) -> GrayImage? {
        let longest = max(image.width, image.height)
        guard longest > 0, maximumSide > 0 else { return nil }

        let scale = Double(maximumSide) / Double(longest)
        let width = max(1, Int((Double(image.width) * scale).rounded()))
        let height = max(1, Int((Double(image.height) * scale).rounded()))
        return make(from: image, width: width, height: height)
    }
}

// MARK: - Frame quality

/// What the quality check thought of one sampled frame.
///
/// Every field is a real measurement, so the results screen can explain *why*
/// a frame was thrown away instead of silently hiding it.
struct FrameQuality: Sendable {
    /// Why a frame was rejected. `nil` means it was usable.
    enum SkipReason: String, Sendable {
        case tooDark
        case tooBright
        case blurry
        /// CoreGraphics could not draw the frame at all.
        case couldNotRead

        /// Short sentence-case phrase for a note or a debug label.
        var displayName: String {
            switch self {
            case .tooDark: return "too dark"
            case .tooBright: return "over-exposed"
            case .blurry: return "blurry"
            case .couldNotRead: return "unreadable"
            }
        }
    }

    /// Variance of the Laplacian response, in grey levels squared. Higher means
    /// more high-frequency detail, which is a cheap stand-in for "in focus".
    let sharpness: Double
    /// Average brightness, 0…255.
    let meanLuma: Double
    /// `true` when the frame passed both the exposure and sharpness checks.
    let isUsable: Bool
    /// Why not, when `isUsable` is false.
    let skipReason: SkipReason?
}

/// The outcome of checking every sampled frame.
struct FrameSelection: Sendable {
    /// One entry per input frame, in input order.
    let qualities: [FrameQuality]
    /// Indices (into the input array) that should be scored, in time order.
    let keptIndices: [Int]
    /// `true` when nothing passed the strict check and the sharpest frames were
    /// kept instead. The caller lowers confidence when this happens.
    let usedFallback: Bool
    /// Multiplier to apply to the clip confidence. 1 normally, below 1 after a
    /// fallback, because the evidence is weaker.
    let confidenceScale: Double
    /// One plain-language sentence for the report, or `nil` when every frame
    /// was fine.
    let note: String?
}

// MARK: - Face selector

/// Decides which frames are worth showing to the grimace model, and cuts the
/// centre-square crop the model expects (no face detector yet; see
/// `centerSquareCrop`).
///
/// Two cheap checks run on every frame:
///
/// 1. **Exposure** — a nearly black or blown-out frame contains no usable
///    detail. It is rejected before the more expensive sharpness pass.
/// 2. **Sharpness** — the variance of a 3×3 Laplacian filter. A sharp edge
///    produces a strong second derivative; a blurred or empty frame produces
///    almost nothing. This is the classic "blur detection" trick and needs no
///    model, no training data, and no network.
///
/// The thresholds are prototypes, tuned by eye on real clips. They are marked
/// `TODO(verify)` where a real mouse dataset should confirm them.
enum FaceSelector {
    /// Side length of the square crop fed to the model. Matches the 224×224
    /// input in `training/export/export_coreml.py`.
    static let modelInputSide = 224

    /// Longest side of the grey image used for the sharpness measurement.
    /// 96 px keeps the per-frame cost tiny while still showing edges.
    static let sharpnessSampleSide = 96

    /// Below this Laplacian variance a frame counts as blurry.
    /// TODO(verify) against labelled sharp/blurry mouse frames.
    static let strictSharpnessThreshold = 15.0

    /// How many frames the fallback keeps when nothing passes.
    static let fallbackFrameCount = 12

    /// Mean brightness below this is treated as "no signal".
    static let minimumMeanLuma = 8.0

    /// Mean brightness above this is treated as "blown out".
    static let maximumMeanLuma = 247.0

    // MARK: Evaluate one frame

    /// Measures one frame and decides whether it is usable.
    static func evaluate(_ image: CGImage) -> FrameQuality {
        guard let gray = GrayImage.make(from: image, fitting: sharpnessSampleSide) else {
            // The frame could not even be drawn, so treat it as unusable rather
            // than pretending it is fine.
            return FrameQuality(sharpness: 0, meanLuma: 0, isUsable: false, skipReason: .couldNotRead)
        }

        let meanLuma = gray.meanLuma

        if meanLuma < minimumMeanLuma {
            return FrameQuality(sharpness: 0, meanLuma: meanLuma, isUsable: false, skipReason: .tooDark)
        }
        if meanLuma > maximumMeanLuma {
            return FrameQuality(sharpness: 0, meanLuma: meanLuma, isUsable: false, skipReason: .tooBright)
        }

        let sharpness = laplacianVariance(of: gray)
        if sharpness < strictSharpnessThreshold {
            return FrameQuality(sharpness: sharpness, meanLuma: meanLuma, isUsable: false, skipReason: .blurry)
        }

        return FrameQuality(sharpness: sharpness, meanLuma: meanLuma, isUsable: true, skipReason: nil)
    }

    // MARK: Select frames

    /// Checks every frame and returns which ones to score.
    ///
    /// Graceful degradation matters here: the bundled demo clip is a very
    /// smooth synthetic animation, so *every* frame can fail the sharpness
    /// check. Rather than throwing, the selector then keeps the sharpest
    /// `fallbackFrameCount` frames, reports a lower confidence, and explains
    /// itself in the note. A valid clip never crashes the analysis.
    static func select(from images: [CGImage]) -> FrameSelection {
        guard !images.isEmpty else {
            return FrameSelection(qualities: [], keptIndices: [], usedFallback: false, confidenceScale: 1, note: nil)
        }

        let qualities = images.map(evaluate)
        let usableIndices = qualities.indices.filter { qualities[$0].isUsable }

        if !usableIndices.isEmpty {
            let skipped = images.count - usableIndices.count
            let note: String? = skipped == 0
                ? nil
                : "\(skipped) of \(images.count) frames were skipped (\(reasonSummary(for: qualities)))."
            return FrameSelection(
                qualities: qualities,
                keptIndices: usableIndices,
                usedFallback: false,
                confidenceScale: 1,
                note: note
            )
        }

        // Nothing passed. Keep the sharpest frames so the rest of the pipeline
        // still has evidence to work with, and sort them back into time order.
        let ranked = qualities.indices.sorted { qualities[$0].sharpness > qualities[$1].sharpness }
        let kept = Array(ranked.prefix(min(fallbackFrameCount, ranked.count))).sorted()
        let note = "None of the \(images.count) frames passed the quality check (\(reasonSummary(for: qualities))). Kept the \(kept.count) sharpest frames and lowered confidence."

        return FrameSelection(
            qualities: qualities,
            keptIndices: kept,
            usedFallback: true,
            confidenceScale: 0.75,
            note: note
        )
    }

    /// Counts skip reasons in plain words, e.g. "12 blurry, 3 too dark".
    ///
    /// Reported from the real reasons so the note never blames blur for a
    /// clip that was actually too dark, or the other way round.
    static func reasonSummary(for qualities: [FrameQuality]) -> String {
        var counts: [FrameQuality.SkipReason: Int] = [:]
        for reason in qualities.compactMap(\.skipReason) {
            counts[reason, default: 0] += 1
        }
        let order: [FrameQuality.SkipReason] = [.blurry, .tooDark, .tooBright, .couldNotRead]
        let parts = order.compactMap { reason -> String? in
            guard let count = counts[reason], count > 0 else { return nil }
            return "\(count) \(reason.displayName)"
        }
        return parts.isEmpty ? "no reason recorded" : parts.joined(separator: ", ")
    }

    // MARK: Sharpness

    /// Variance of the 3×3 Laplacian response over a grey image.
    ///
    /// The Laplacian kernel `[[0, 1, 0], [1, -4, 1], [0, 1, 0]]` measures how
    /// much a pixel differs from its four neighbours. In a flat region the
    /// response is ~0; on an edge it is large. Its variance over the whole
    /// frame is high when edges are crisp and low when the image is smooth.
    ///
    /// Written as one streaming loop (sum and sum of squares) so no intermediate
    /// array is allocated per frame.
    static func laplacianVariance(of gray: GrayImage) -> Double {
        guard gray.width > 2, gray.height > 2 else { return 0 }

        var sum = 0.0
        var sumOfSquares = 0.0
        var count = 0

        for y in 1..<(gray.height - 1) {
            for x in 1..<(gray.width - 1) {
                let center = Double(gray[x, y])
                let response = 4 * center
                    - Double(gray[x - 1, y])
                    - Double(gray[x + 1, y])
                    - Double(gray[x, y - 1])
                    - Double(gray[x, y + 1])
                sum += response
                sumOfSquares += response * response
                count += 1
            }
        }

        guard count > 0 else { return 0 }
        let mean = sum / Double(count)
        // E[x²] - E[x]² can go slightly negative from rounding; clamp at zero.
        return max(0, sumOfSquares / Double(count) - mean * mean)
    }

    // MARK: Model crop

    /// Short-side resize target used by training's evaluation transform:
    /// `int(round(224 * 1.14))` in `training/src/datasets.py`, which is **255**
    /// (224 × 1.14 = 255.36). The comment there says "224 -> 256", but the code
    /// computes 255, and the code is what the model was evaluated with.
    static let trainingResizeFactor = 1.14

    /// Resizes the frame, keeping its aspect ratio, then cuts the model's
    /// square input out of the **centre** of the frame.
    ///
    /// TODO(verify): no mouse face detector yet — currently uses a
    /// center-square crop. If the mouse's face is not near the middle of the
    /// frame, the model is shown body or background. Replace with a real face
    /// detector/crop before trusting per-frame scores.
    ///
    /// This mirrors the training evaluation preprocessing:
    /// `Resize(round(side × 1.14))` on the shortest side followed by
    /// `CenterCrop(side)`. The order matters. Cropping a square out of the raw
    /// frame and *then* resizing would show the model a wider field of view
    /// than it was trained on, which silently costs accuracy.
    ///
    /// Returns `nil` if the frame is degenerate (zero size) or CoreGraphics
    /// cannot allocate the intermediate bitmap.
    static func centerSquareCrop(from image: CGImage, side: Int = modelInputSide) -> CGImage? {
        let shortest = min(image.width, image.height)
        guard shortest > 0, side > 0 else { return nil }

        // Same rounding as Python's `round` for this value (255.36 -> 255).
        let resizeSide = Int((Double(side) * trainingResizeFactor).rounded())
        let scale = Double(resizeSide) / Double(shortest)
        let resizedWidth = max(1, Int((Double(image.width) * scale).rounded()))
        let resizedHeight = max(1, Int((Double(image.height) * scale).rounded()))

        guard
            let context = CGContext(
                data: nil,
                width: resizedWidth,
                height: resizedHeight,
                bitsPerComponent: 8,
                bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
            )
        else { return nil }

        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: resizedWidth, height: resizedHeight))
        guard let resized = context.makeImage() else { return nil }

        // Both sides are at least `resizeSide`, which is >= `side`, so this
        // guard is belt-and-braces for tiny inputs. Taking the crop from the
        // middle matches CenterCrop.
        guard resizedWidth >= side, resizedHeight >= side else { return nil }
        let crop = CGRect(
            x: (resizedWidth - side) / 2,
            y: (resizedHeight - side) / 2,
            width: side,
            height: side
        )
        return resized.cropping(to: crop)
    }
}
