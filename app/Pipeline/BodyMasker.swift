import CoreGraphics
import CoreVideo
import Foundation
import Vision

// MARK: - Mask method

/// How a body mask was produced. Recorded per frame so the report can say it
/// out loud instead of implying one method was used everywhere.
enum MaskMethod: String, Sendable {
    /// Pixel difference against a per-pixel median background. Works best with
    /// a fixed camera and a still background.
    case backgroundSubtraction
    /// Apple's on-device foreground segmentation (`VNGenerateForegroundInstanceMaskRequest`).
    case visionForeground
    /// No mask could be produced for this frame.
    case unavailable

    /// Sentence-case phrase for the activity note.
    var displayName: String {
        switch self {
        case .backgroundSubtraction: return "background subtraction (fixed camera)"
        case .visionForeground: return "Apple Vision foreground mask"
        case .unavailable: return "no mask"
        }
    }
}

// MARK: - Body mask

/// One frame's mouse-versus-background mask at the working resolution.
///
/// `pixels` holds exactly `width × height` bytes: `0` is background, `1` is
/// mouse. A binary mask (rather than probabilities) is all the activity
/// features need, and it keeps the arithmetic readable.
struct BodyMask: Sendable {
    let width: Int
    let height: Int
    let pixels: [UInt8]
    /// Share of pixels marked as mouse, 0…1.
    let foregroundFraction: Double
    /// Number of pixels marked as mouse.
    let foregroundPixelCount: Int
    let method: MaskMethod
    /// `false` when the coverage is outside the plausible range, which means
    /// the mask probably caught the whole scene or nothing. The numbers are
    /// still returned, but the report must call them unreliable.
    let coverageIsPlausible: Bool

    /// `true` when at least one pixel was marked as mouse.
    var hasForeground: Bool { foregroundPixelCount > 0 }
}

// MARK: - Clip mask result

/// Everything the masker produced for one clip.
///
/// The grey frames ride along with the masks so `ClipAnalyzer` can measure
/// motion energy from the very same pixels, instead of drawing every frame a
/// second time.
struct BodyMaskResult: Sendable {
    /// One mask per input frame, in input order. Empty when masking failed.
    let masks: [BodyMask]
    /// The grey working frames the masks were built from (same size, same
    /// order). Empty when masking failed.
    let grays: [GrayImage]
    /// The single method used for the whole clip.
    let method: MaskMethod

    static let empty = BodyMaskResult(masks: [], grays: [], method: .unavailable)
}

// MARK: - Body masker

/// Builds a mouse-versus-background mask for every sampled frame, without any
/// pose keypoints (AGENTS.md section 3.2).
///
/// Order of attempts, exactly as the brief asks:
///
/// 1. **Background subtraction.** With a fixed camera the background is the
///    same in every frame, so the per-pixel *median* across the clip estimates
///    it robustly (a moving mouse only covers a given pixel for a fraction of
///    the clip, so the median ignores it). Any pixel that differs from that
///    background by more than `differenceThreshold` is foreground.
/// 2. **Apple Vision foreground mask.** If too few subtraction masks have
///    plausible coverage (0.5%…65% of the frame), the camera or lighting
///    probably moved. Vision's on-device segmentation is then run on the clip.
///
/// **One method per clip.** Switching method frame by frame would make the
/// centroid jump between two different definitions of "the mouse", which reads
/// as fake movement. So the masker decides once, for the whole clip, and every
/// mask in the result carries that method.
///
/// If neither method is convincing, the masks are still returned with
/// `coverageIsPlausible == false` so the report can be honest instead of
/// pretending the numbers are good.
///
/// Everything runs on a small grid whose longest side is `maximumWorkingSide`
/// (default 160 px), **keeping the clip's aspect ratio**. Stretching a portrait
/// 9:16 phone clip into 160×120 would squash the mouse vertically and distort
/// the ellipse elongation used for the hunched flag by about 2.4×.
struct BodyMasker: Sendable {
    /// Longest side of the working grid, in pixels.
    let maximumWorkingSide: Int
    /// Shortest allowed side of the working grid, so very wide or very tall
    /// clips still have enough rows/columns to measure a shape.
    let minimumWorkingSide: Int
    /// Absolute grey-level difference that counts as foreground.
    /// TODO(verify) against real lab footage with a known background.
    let differenceThreshold: UInt8
    /// Below this foreground share the mask is treated as implausible.
    let minimumPlausibleCoverage: Double
    /// Above this foreground share the mask is treated as implausible.
    let maximumPlausibleCoverage: Double
    /// Share of frames whose subtraction mask must be plausible before the
    /// whole clip uses background subtraction. Prototype value.
    /// TODO(verify) on real lab clips.
    let minimumPlausibleFrameShare: Double

    init(
        maximumWorkingSide: Int = 160,
        minimumWorkingSide: Int = 16,
        differenceThreshold: UInt8 = 24,
        minimumPlausibleCoverage: Double = 0.005,
        maximumPlausibleCoverage: Double = 0.65,
        minimumPlausibleFrameShare: Double = 0.6
    ) {
        self.maximumWorkingSide = maximumWorkingSide > 0 ? maximumWorkingSide : 160
        self.minimumWorkingSide = max(1, min(minimumWorkingSide, self.maximumWorkingSide))
        self.differenceThreshold = differenceThreshold
        self.minimumPlausibleCoverage = minimumPlausibleCoverage
        self.maximumPlausibleCoverage = maximumPlausibleCoverage
        self.minimumPlausibleFrameShare = minimumPlausibleFrameShare
    }

    // MARK: Working size

    /// Grid size for a clip: longest side = `maximumWorkingSide`, aspect ratio
    /// kept, shortest side clamped to at least `minimumWorkingSide`.
    func workingSize(forWidth width: Int, height: Int) -> (width: Int, height: Int)? {
        guard width > 0, height > 0 else { return nil }
        let scale = Double(maximumWorkingSide) / Double(max(width, height))
        let scaledWidth = Int((Double(width) * scale).rounded())
        let scaledHeight = Int((Double(height) * scale).rounded())
        return (
            max(minimumWorkingSide, scaledWidth),
            max(minimumWorkingSide, scaledHeight)
        )
    }

    // MARK: Public entry point

    /// Produces one mask per frame, in the same order as `images`, plus the
    /// grey frames they came from.
    ///
    /// Returns `.empty` if any frame could not be drawn at the working size;
    /// callers treat that as "activity could not be measured".
    func masks(for images: [CGImage]) -> BodyMaskResult {
        // Every frame of one video has the same size, so the first frame sets
        // the grid for the whole clip. Using one grid keeps masks comparable.
        guard
            let first = images.first,
            let size = workingSize(forWidth: first.width, height: first.height)
        else { return .empty }

        let grays = images.compactMap { GrayImage.make(from: $0, width: size.width, height: size.height) }
        guard grays.count == images.count else { return .empty }

        // 1. Background subtraction for every frame.
        let background = medianBackground(of: grays)
        let subtracted = grays.map { subtractionMask(for: $0, background: background) }
        let subtractedShare = plausibleShare(of: subtracted)

        if subtractedShare >= minimumPlausibleFrameShare {
            return BodyMaskResult(masks: subtracted, grays: grays, method: .backgroundSubtraction)
        }

        // 2. Subtraction was not convincing for this clip. Run Vision on every
        //    frame so the whole clip uses one method. A frame where Vision finds
        //    nothing gets an empty, implausible mask rather than borrowing a
        //    subtraction mask (that would mix methods).
        let vision = images.map { image in
            visionMask(for: image, width: size.width, height: size.height)
                ?? emptyMask(width: size.width, height: size.height, method: .visionForeground)
        }
        let visionShare = plausibleShare(of: vision)

        // Keep whichever method gave more frames with *plausible* coverage.
        // Comparing plausibility (not raw foreground) means a subtraction mask
        // that lit up 80% of the frame with noise can never win just by being
        // "bigger". Ties go to subtraction, the cheaper, first-choice method.
        if visionShare > subtractedShare {
            return BodyMaskResult(masks: vision, grays: grays, method: .visionForeground)
        }
        return BodyMaskResult(masks: subtracted, grays: grays, method: .backgroundSubtraction)
    }

    /// Share of masks (0…1) with plausible coverage.
    private func plausibleShare(of masks: [BodyMask]) -> Double {
        guard !masks.isEmpty else { return 0 }
        return Double(masks.filter(\.coverageIsPlausible).count) / Double(masks.count)
    }

    // MARK: Background subtraction

    /// Per-pixel median of every sampled frame.
    ///
    /// Median instead of mean: a mouse walking through a pixel for half the
    /// clip would pull a mean halfway towards the mouse colour, but the median
    /// stays on the background as long as the background is there for most
    /// frames.
    private func medianBackground(of grays: [GrayImage]) -> [UInt8] {
        guard let first = grays.first else { return [] }

        let pixelCount = first.width * first.height
        var background = [UInt8](repeating: 0, count: pixelCount)

        // One reusable column buffer instead of allocating an array per pixel.
        var column = [UInt8](repeating: 0, count: grays.count)

        for pixel in 0..<pixelCount {
            for (frameIndex, gray) in grays.enumerated() {
                column[frameIndex] = gray.pixels[pixel]
            }
            column.sort()
            background[pixel] = column[column.count / 2]
        }

        return background
    }

    /// Applies a threshold to the absolute difference between one frame and
    /// the background.
    private func subtractionMask(for gray: GrayImage, background: [UInt8]) -> BodyMask {
        var pixels = [UInt8](repeating: 0, count: gray.pixels.count)

        for index in gray.pixels.indices {
            let difference = Int(gray.pixels[index]) - Int(background[index])
            if abs(difference) > Int(differenceThreshold) {
                pixels[index] = 1
            }
        }

        return makeMask(width: gray.width, height: gray.height, pixels: pixels, method: .backgroundSubtraction)
    }

    // MARK: Vision fallback

    /// Runs Apple's foreground instance mask and maps it onto the working grid.
    ///
    /// Reads `observation.instanceMask` directly. That buffer is Vision's own
    /// low-resolution label map covering the whole image (0 = background,
    /// 1…N = instance number), so it is cheap to read and needs no extra
    /// scaling pass the way `generateScaledMaskForImage` does.
    ///
    /// Returns `nil` when Vision finds nothing, throws, or returns a pixel
    /// format we do not understand.
    private func visionMask(for image: CGImage, width: Int, height: Int) -> BodyMask? {
        let request = VNGenerateForegroundInstanceMaskRequest()
        let handler = VNImageRequestHandler(cgImage: image, options: [:])

        do {
            try handler.perform([request])
        } catch {
            return nil
        }

        guard let observation = request.results?.first, !observation.allInstances.isEmpty else {
            return nil
        }

        return mask(from: observation.instanceMask, width: width, height: height, method: .visionForeground)
    }

    /// Nearest-neighbour resample of a one-channel mask buffer onto the grid.
    ///
    /// Both a `CVPixelBuffer` and our `GrayImage` store row 0 as the *top* of
    /// the picture, so rows map straight across without flipping. Sampling at
    /// pixel centres (`x + 0.5`) avoids a half-pixel shift towards the top-left.
    ///
    /// Supported formats:
    /// * `OneComponent8` — instance labels; any nonzero value is foreground.
    /// * `OneComponent32Float` — soft mask; values ≥ 0.5 are foreground.
    private func mask(from buffer: CVPixelBuffer, width: Int, height: Int, method: MaskMethod) -> BodyMask? {
        let format = CVPixelBufferGetPixelFormatType(buffer)
        guard format == kCVPixelFormatType_OneComponent8 || format == kCVPixelFormatType_OneComponent32Float else {
            return nil
        }

        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }

        guard let base = CVPixelBufferGetBaseAddress(buffer) else { return nil }

        let sourceWidth = CVPixelBufferGetWidth(buffer)
        let sourceHeight = CVPixelBufferGetHeight(buffer)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
        guard sourceWidth > 0, sourceHeight > 0 else { return nil }

        // Precompute which source column each grid column reads.
        let sourceColumns = (0..<width).map { x in
            min(sourceWidth - 1, Int((Double(x) + 0.5) * Double(sourceWidth) / Double(width)))
        }

        var pixels = [UInt8](repeating: 0, count: width * height)

        for y in 0..<height {
            let sourceY = min(sourceHeight - 1, Int((Double(y) + 0.5) * Double(sourceHeight) / Double(height)))
            // `bytesPerRow` may include padding, so step rows by bytes, not by
            // `sourceWidth`.
            let row = base.advanced(by: sourceY * bytesPerRow)

            for x in 0..<width {
                let sourceX = sourceColumns[x]
                let isForeground: Bool
                if format == kCVPixelFormatType_OneComponent8 {
                    isForeground = row.load(fromByteOffset: sourceX, as: UInt8.self) != 0
                } else {
                    let offset = sourceX * MemoryLayout<Float32>.stride
                    isForeground = row.load(fromByteOffset: offset, as: Float32.self) >= 0.5
                }
                if isForeground {
                    pixels[y * width + x] = 1
                }
            }
        }

        return makeMask(width: width, height: height, pixels: pixels, method: method)
    }

    // MARK: Helpers

    /// An all-background mask, always implausible.
    private func emptyMask(width: Int, height: Int, method: MaskMethod) -> BodyMask {
        makeMask(width: width, height: height, pixels: [UInt8](repeating: 0, count: width * height), method: method)
    }

    /// Wraps raw mask bytes with coverage statistics.
    private func makeMask(width: Int, height: Int, pixels: [UInt8], method: MaskMethod) -> BodyMask {
        let foregroundCount = pixels.reduce(0) { $0 + Int($1) }
        let fraction = Double(foregroundCount) / Double(max(1, pixels.count))

        return BodyMask(
            width: width,
            height: height,
            pixels: pixels,
            foregroundFraction: fraction,
            foregroundPixelCount: foregroundCount,
            method: method,
            coverageIsPlausible: fraction >= minimumPlausibleCoverage && fraction <= maximumPlausibleCoverage
        )
    }
}
