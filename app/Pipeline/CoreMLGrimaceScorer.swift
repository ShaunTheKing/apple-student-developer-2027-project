import CoreGraphics
import CoreML
import CoreVideo
import Foundation

// MARK: - Errors

/// Things that can go wrong loading or running the trained model.
///
/// Messages are plain language because they may end up in the demo screen's
/// error banner.
enum GrimaceScorerError: LocalizedError {
    case couldNotCreatePixelBuffer
    case unexpectedOutput(expected: String, actual: String)

    var errorDescription: String? {
        switch self {
        case .couldNotCreatePixelBuffer:
            return "The frame could not be prepared for the model."
        case .unexpectedOutput(let expected, let actual):
            return "The model returned \(actual) instead of \(expected). Re-export it with training/export/export_coreml.py."
        }
    }
}

// MARK: - Core ML scorer

/// The real grimace scorer: runs the exported `GrimaceNet.mlmodelc` on device.
///
/// ## The contract (kept in sync with `training/export/export_coreml.py`)
/// * input `image`: 224×224 RGB image.
/// * output `action_unit_logits`: shape `(1, 5, 3)` — for each of the five
///   action units, three raw logits for scores 0, 1 and 2.
///
/// The phone does the softmax (the model deliberately exports raw logits), turns
/// each unit's three probabilities into an expected score in 0…2, and reports
/// the mean of the winning probabilities as confidence.
///
/// Normalisation is already inside the exported graph (see
/// `CoreMLExportWrapper` in the export script), so this type only has to hand
/// Core ML a plain RGB image.
struct CoreMLGrimaceScorer: GrimaceScorer {
    static let modelResourceName = "GrimaceNet"
    static let modelExtension = "mlmodelc"
    static let imageInputName = "image"
    static let logitsOutputName = "action_unit_logits"
    /// Square input side expected by the exported model.
    static let inputSide = 224

    let displayName = "GrimaceNet (Core ML)"
    let isPlaceholder = false

    /// Owns the `MLModel`. An actor (not a shared reference) so two scoring
    /// calls can never run on the same model instance at the same time — for
    /// example when a cancelled analysis is still finishing a frame while a
    /// new one starts. Actors are `Sendable`, so this struct stays `Sendable`
    /// without any `@unchecked` promise.
    private let runner: GrimaceModelRunner

    /// Loads a compiled model from disk.
    ///
    /// - Parameter modelURL: a `.mlmodelc` inside the app bundle.
    init(modelURL: URL) throws {
        self.runner = try GrimaceModelRunner(modelURL: modelURL)
    }

    // MARK: GrimaceScorer

    func score(frame: CGImage) async throws -> FrameGrimaceScore {
        // `await` hops onto the runner actor; predictions are queued one at a
        // time there. The result is a plain `[[Double]]`, which is `Sendable`.
        let logits = try await runner.logits(for: frame)

        var units: [ActionUnit: Int] = [:]
        var confidenceSum = 0.0

        for (index, unit) in ActionUnit.allCases.enumerated() {
            let probabilities = Self.softmax(logits[index])

            // Expected score = Σ p(k) · k, which uses the whole distribution
            // instead of only the winning class. A confident 1.8 rounds to 2;
            // an uncertain split between 1 and 2 rounds to the nearer value.
            let expected = probabilities.enumerated().reduce(0.0) { total, entry in
                total + Double(entry.offset) * entry.element
            }
            units[unit] = min(
                ActionUnit.maximumScorePerUnit,
                max(0, Int(expected.rounded()))
            )
            confidenceSum += probabilities.max() ?? 0
        }

        return FrameGrimaceScore(
            timeInClip: 0, // filled in by ClipAnalyzer, which knows the timestamp
            actionUnits: units,
            confidence: confidenceSum / Double(ActionUnit.allCases.count),
            isPlaceholder: false
        )
    }

    /// Softmax that cannot overflow.
    ///
    /// Subtracting the maximum logit before `exp` leaves the probabilities
    /// unchanged mathematically, but keeps the largest exponent at `exp(0) = 1`
    /// instead of `exp(1000) = infinity`.
    static func softmax(_ logits: [Double]) -> [Double] {
        guard let maximum = logits.max() else { return [] }
        let exponentials = logits.map { Foundation.exp($0 - maximum) }
        let total = exponentials.reduce(0, +)
        guard total > 0 else { return logits.map { _ in 1 / Double(logits.count) } }
        return exponentials.map { $0 / total }
    }
}

// MARK: - Model runner (actor)

/// Serialises every prediction on one `MLModel`.
///
/// Why an actor? `MLModel` is not annotated `Sendable`, and sharing one
/// instance between overlapping tasks is exactly the kind of thing that works
/// in testing and races in a demo. Inside an actor only one call runs at a
/// time, and the compiler enforces it — no hand-written lock, no
/// `@unchecked Sendable`.
///
/// The prediction call is synchronous on purpose. Awaiting the async Core ML
/// API inside the actor would let a second call start while the first is
/// suspended (actor re-entrancy), which would undo the serialisation.
private actor GrimaceModelRunner {
    private let model: MLModel

    init(modelURL: URL) throws {
        let configuration = MLModelConfiguration()
        // `.all` lets Core ML use the Neural Engine when the model has layers it
        // supports, and fall back to GPU or CPU otherwise. No network involved.
        configuration.computeUnits = .all
        self.model = try MLModel(contentsOf: modelURL, configuration: configuration)
    }

    /// Runs the model on one frame and returns the raw logits as 5 rows of 3.
    func logits(for image: CGImage) throws -> [[Double]] {
        let pixelBuffer = try Self.makePixelBuffer(from: image)
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            CoreMLGrimaceScorer.imageInputName: MLFeatureValue(pixelBuffer: pixelBuffer)
        ])

        let prediction = try model.prediction(from: provider)
        let outputName = CoreMLGrimaceScorer.logitsOutputName

        guard let array = prediction.featureValue(for: outputName)?.multiArrayValue else {
            throw GrimaceScorerError.unexpectedOutput(
                expected: outputName,
                actual: "no output named \(outputName)"
            )
        }

        let unitCount = ActionUnit.allCases.count
        let scoresPerUnit = ActionUnit.maximumScorePerUnit + 1
        let shape = array.shape.map(\.intValue)
        guard shape == [1, unitCount, scoresPerUnit] else {
            throw GrimaceScorerError.unexpectedOutput(
                expected: "(1, 5, 3) logits",
                actual: "shape \(shape)"
            )
        }

        // Read each logit by its (batch, unit, score) index, not a flat offset.
        // When Core ML runs on the Neural Engine or GPU the output buffer can be
        // padded (for example the last axis rounded up to 16 or 32 elements),
        // so `unit * 3 + score` would silently read padding or the wrong unit.
        // The multi-dimensional subscript uses `array.strides`, which always
        // describes the real memory layout, and converts Float16/Float32 to
        // Double for us.
        var logits: [[Double]] = []
        logits.reserveCapacity(unitCount)
        for unit in 0..<unitCount {
            var row: [Double] = []
            row.reserveCapacity(scoresPerUnit)
            for score in 0..<scoresPerUnit {
                let index: [NSNumber] = [0, NSNumber(value: unit), NSNumber(value: score)]
                row.append(array[index].doubleValue)
            }
            logits.append(row)
        }
        return logits
    }

    /// Draws the frame into a 224×224 BGRA `CVPixelBuffer`, which is the image
    /// format Core ML accepts for an RGB image input.
    private static func makePixelBuffer(from image: CGImage) throws -> CVPixelBuffer {
        let side = CoreMLGrimaceScorer.inputSide
        var pixelBuffer: CVPixelBuffer?

        let attributes: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ]

        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            side,
            side,
            kCVPixelFormatType_32BGRA,
            attributes as CFDictionary,
            &pixelBuffer
        )

        guard status == kCVReturnSuccess, let pixelBuffer else {
            throw GrimaceScorerError.couldNotCreatePixelBuffer
        }

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else {
            throw GrimaceScorerError.couldNotCreatePixelBuffer
        }

        // BGRA in memory, little-endian, with the alpha byte first.
        let bitmapInfo = CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue

        guard
            let context = CGContext(
                data: base,
                width: side,
                height: side,
                bitsPerComponent: 8,
                bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer),
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: bitmapInfo
            )
        else {
            throw GrimaceScorerError.couldNotCreatePixelBuffer
        }

        context.interpolationQuality = .high
        context.draw(image, in: CGRect(x: 0, y: 0, width: side, height: side))

        return pixelBuffer
    }
}

// MARK: - Factory

/// Picks the best scorer the app bundle can support.
///
/// If a compiled `GrimaceNet.mlmodelc` is present it is used; otherwise the
/// placeholder keeps the app fully usable. Nothing is downloaded: a missing
/// model means placeholder, never a network request (competition rule).
enum GrimaceScorerFactory {
    /// Finds the compiled model in the bundle, checking the root and a
    /// `Models/` subdirectory (where `app/Models/` may be copied as a folder).
    static func modelURL(in bundle: Bundle = .main) -> URL? {
        bundle.url(
            forResource: CoreMLGrimaceScorer.modelResourceName,
            withExtension: CoreMLGrimaceScorer.modelExtension
        ) ?? bundle.url(
            forResource: CoreMLGrimaceScorer.modelResourceName,
            withExtension: CoreMLGrimaceScorer.modelExtension,
            subdirectory: "Models"
        )
    }

    /// `true` when a trained model ships with the app.
    static func isModelBundled(in bundle: Bundle = .main) -> Bool {
        modelURL(in: bundle) != nil
    }

    /// The real scorer when possible, the placeholder otherwise.
    ///
    /// Loading and compiling a Core ML model can take a noticeable fraction of
    /// a second, so call this off the main thread (see `DemoModeView`).
    static func makeDefault(in bundle: Bundle = .main) -> any GrimaceScorer {
        guard
            let url = modelURL(in: bundle),
            let scorer = try? CoreMLGrimaceScorer(modelURL: url)
        else {
            return PlaceholderGrimaceScorer()
        }
        return scorer
    }
}
