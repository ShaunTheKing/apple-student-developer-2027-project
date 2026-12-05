import AVFoundation
import CoreGraphics
import Foundation

/// One frame sampled out of a video, plus the moment in the clip it came from.
///
/// The `CGImage` is what the grimace scorer will look at later. Time is kept so
/// the app can say *when* in the clip something happened ("pain looks higher at
/// 4.5 s") instead of only reporting a clip-wide average.
///
/// ## Why `@unchecked Sendable` is here
/// `Sendable` is the compiler's marker for "safe to hand to another thread".
/// `CGImage` is a CoreGraphics C type the compiler cannot verify, so it is not
/// annotated. A `CGImage` is immutable once created, though — nobody can mutate
/// the pixels after the fact — so passing one to another thread (or to an
/// `async` function that may resume on a different thread) is genuinely safe.
/// `@unchecked` means "I checked this by hand, trust me", and that promise is
/// exactly what makes this type usable inside Swift 6 strict concurrency.
struct SampledFrame: @unchecked Sendable {
    /// 0-based position in the sample sequence, not in the original video.
    let index: Int
    /// Where in the clip this frame was taken from.
    let time: CMTime
    /// The decoded, already-downscaled image.
    let image: CGImage

    /// Convenience so callers do not have to deal with `CMTime` arithmetic.
    var seconds: Double { CMTimeGetSeconds(time) }
}

/// Errors that mean "this file cannot be read as a video", with messages that
/// are safe to show a user (UI copy rules: plain language, no jargon).
enum VideoReaderError: LocalizedError {
    case fileNotFound(URL)
    case unreadableDuration
    case noFramesProduced

    var errorDescription: String? {
        switch self {
        case .fileNotFound(let url):
            return "Could not find the video \(url.lastPathComponent)."
        case .unreadableDuration:
            return "The video's length could not be read."
        case .noFramesProduced:
            return "The video did not produce any frames."
        }
    }
}

/// Turns a video file into a list of evenly spaced frames.
///
/// It uses `AVAssetImageGenerator` instead of playing the video, because we do
/// not need smooth playback here — we need a handful of still frames the model
/// can score. Sampling at 5 frames per second is the plan from AGENTS.md: enough
/// frames to average out a blink or a head turn, few enough that a 10 s clip
/// only costs 50 model calls.
///
/// The whole type is `Sendable` (it only holds plain numbers), so it can be
/// captured by a background task and used off the main thread.
struct VideoReader: Sendable {
    /// How many frames to take per second of video. `5` matches AGENTS.md.
    let framesPerSecond: Double

    /// Longest edge of the sampled image, in pixels. 512 is comfortably larger
    /// than the 224 px face crops the model will train on, but small enough that
    /// decoding stays fast and memory stays low on a phone.
    let maximumEdgePixels: Int

    init(framesPerSecond: Double = 5, maximumEdgePixels: Int = 512) {
        // A zero or negative rate would mean "divide by zero" further down.
        self.framesPerSecond = framesPerSecond > 0 ? framesPerSecond : 5
        self.maximumEdgePixels = maximumEdgePixels > 0 ? maximumEdgePixels : 512
    }

    /// Samples the video at `framesPerSecond`.
    ///
    /// - Parameters:
    ///   - url: A local file URL. The app never reads a remote URL (offline-only
    ///     rule), so this is always something inside the app bundle or a file
    ///     the user picked.
    ///   - onProgress: Called after each frame with a 0…1 fraction. Marked
    ///     `@Sendable` because it is invoked from the background, and the caller
    ///     is responsible for hopping back to the main actor to touch the UI.
    /// - Returns: Frames in time order.
    func sampleFrames(
        from url: URL,
        onProgress: (@Sendable (Double) -> Void)? = nil
    ) async throws -> [SampledFrame] {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw VideoReaderError.fileNotFound(url)
        }

        let asset = AVURLAsset(url: url)

        // `load(.duration)` is the modern async replacement for the old
        // synchronous `asset.duration`, which is deprecated because it could
        // block for seconds while the file header was read.
        let duration = try await asset.load(.duration)
        let lengthInSeconds = CMTimeGetSeconds(duration)
        guard lengthInSeconds.isFinite, lengthInSeconds > 0 else {
            throw VideoReaderError.unreadableDuration
        }

        let generator = AVAssetImageGenerator(asset: asset)
        // Honour the rotation metadata, so a portrait clip is not sideways.
        generator.appliesPreferredTrackTransform = true
        // Zero tolerance = "give me the frame at exactly this time". Tolerances
        // let the generator snap to a nearby keyframe, which would make the
        // sampling slightly unpredictable; for a short clip the cost is fine.
        generator.requestedTimeToleranceBefore = .zero
        generator.requestedTimeToleranceAfter = .zero
        generator.maximumSize = CGSize(width: maximumEdgePixels, height: maximumEdgePixels)

        // Round down so the last request never lands past the end of the clip.
        let requestedCount = max(1, Int((lengthInSeconds * framesPerSecond).rounded(.down)))

        var frames: [SampledFrame] = []
        frames.reserveCapacity(requestedCount)

        for index in 0..<requestedCount {
            // Lets the caller cancel a long analysis (for example when the view
            // disappears) instead of finishing work nobody will see.
            try Task.checkCancellation()

            let time = CMTime(
                seconds: Double(index) / framesPerSecond,
                preferredTimescale: 600
            )
            let image = try await generator.image(at: time).image

            frames.append(SampledFrame(index: index, time: time, image: image))
            onProgress?(Double(index + 1) / Double(requestedCount))
        }

        guard !frames.isEmpty else {
            throw VideoReaderError.noFramesProduced
        }
        return frames
    }
}
