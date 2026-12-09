import CoreGraphics
import Foundation
import SwiftData
import XCTest

@testable import MouseWelfare

/// Deterministic unit tests for the offline analysis pipeline.
///
/// Everything here uses synthetic masks/images built in memory, apart from the
/// `ClipAnalyzer` end-to-end test, which replays the bundled demo clip. No
/// network, no randomness, no wall-clock assertions beyond "the analysis
/// finished".
final class PipelineTests: XCTestCase {

    // MARK: - Shared test fixtures

    /// Working grid used by the mask fixtures. 40×40 keeps the geometry easy
    /// to reason about while still clearing the 40-pixel minimum in
    /// `BehaviorFeatureExtractor` for the "plausible blob" cases.
    private static let maskSide = 40

    /// Builds a `BodyMask` the same way `BodyMasker.makeMask` does: binary
    /// pixels (1 = foreground), a foreground count/fraction, and plausibility
    /// using the masker's default coverage range (0.5%…65%).
    private func bodyMask(width: Int, height: Int, foreground: (Int, Int) -> Bool) -> BodyMask {
        var pixels = [UInt8](repeating: 0, count: width * height)
        for y in 0..<height {
            for x in 0..<width where foreground(x, y) {
                pixels[y * width + x] = 1
            }
        }
        let count = pixels.reduce(0) { $0 + Int($1) }
        let fraction = Double(count) / Double(max(1, pixels.count))
        return BodyMask(
            width: width,
            height: height,
            pixels: pixels,
            foregroundFraction: fraction,
            foregroundPixelCount: count,
            method: .backgroundSubtraction,
            coverageIsPlausible: fraction >= 0.005 && fraction <= 0.65
        )
    }

    /// A mask with one filled rectangle of `w`×`h` pixels at (`x`, `y`).
    private func rectMask(x: Int, y: Int, w: Int, h: Int, side: Int = maskSide) -> BodyMask {
        bodyMask(width: side, height: side) { px, py in
            px >= x && px < x + w && py >= y && py < y + h
        }
    }

    /// Mid-grey frames with zero change between them, so motion energy is 0
    /// and posture/speed alone decide the bout.
    private func stillGrays(count: Int, side: Int = maskSide) -> [GrayImage] {
        (0..<count).map { _ in
            GrayImage(width: side, height: side, pixels: [UInt8](repeating: 128, count: side * side))
        }
    }

    private func summarize(_ masks: [BodyMask]) -> ActivitySummary {
        BehaviorFeatureExtractor().summarize(
            masks: masks,
            grays: stillGrays(count: masks.count),
            sampledFrameCount: masks.count,
            frameInterval: 0.2
        )
    }

    /// A flat-fill RGB image of the given size and grey level.
    private func flatImage(width: Int, height: Int, grey: UInt8) -> CGImage {
        let context = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        )!
        let value = CGFloat(grey) / 255
        context.setFillColor(CGColor(red: value, green: value, blue: value, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        return context.makeImage()!
    }

    /// A high-contrast checkerboard: mean luma ~127 and a very large Laplacian
    /// variance, so it passes the sharpness check by a wide margin.
    private func checkerImage(side: Int = 64, cell: Int = 8) -> CGImage {
        let context = CGContext(
            data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        )!
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: side, height: side))
        context.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        for row in 0..<(side / cell) {
            for column in 0..<(side / cell) where (row + column).isMultiple(of: 2) {
                context.fill(CGRect(x: column * cell, y: row * cell, width: cell, height: cell))
            }
        }
        return context.makeImage()!
    }

    // MARK: - BehaviorFeatures: degenerate masks

    func testEmptyMaskGeometryIsDegenerate() {
        let mask = bodyMask(width: Self.maskSide, height: Self.maskSide) { _, _ in false }
        let geometry = BehaviorFeatureExtractor().geometry(of: mask)

        XCTAssertTrue(geometry.centroid == nil, "An empty mask must not invent a centre-of-frame centroid")
        XCTAssertEqual(geometry.elongation, 1.0, accuracy: 1e-9)
        XCTAssertFalse(geometry.shapeIsMeasurable)
        XCTAssertFalse(geometry.isUsable)
    }

    func testSinglePixelMaskGeometryIsDegenerate() {
        let mask = bodyMask(width: Self.maskSide, height: Self.maskSide) { x, y in x == 5 && y == 5 }
        let geometry = BehaviorFeatureExtractor().geometry(of: mask)

        XCTAssertEqual(geometry.elongation, 1.0, accuracy: 1e-9)
        XCTAssertFalse(geometry.shapeIsMeasurable)
        XCTAssertFalse(geometry.isUsable, "One pixel is below the minimum trusted foreground count")
    }

    func testCollinearMaskGeometryIsDegenerateAndNeverHunched() {
        // 40 pixels in a single row: enough to be "usable" by coverage, but a
        // perfectly collinear shape has no measurable minor axis.
        let line = bodyMask(width: Self.maskSide, height: Self.maskSide) { _, y in y == 20 }
        XCTAssertEqual(line.foregroundPixelCount, 40)

        let geometry = BehaviorFeatureExtractor().geometry(of: line)
        XCTAssertEqual(geometry.elongation, 1.0, accuracy: 1e-9)
        XCTAssertFalse(geometry.shapeIsMeasurable)

        let summary = summarize(Array(repeating: line, count: 5))
        XCTAssertEqual(summary.fraction(for: .hunched), 0, accuracy: 1e-9)
        XCTAssertFalse(summary.isHunched)
    }

    // MARK: - BehaviorFeatures: bout classification

    func testCompactImmobileBlobIsHunched() {
        // 9×9 square (81 px, elongation ~1) that never moves.
        let blob = rectMask(x: 15, y: 15, w: 9, h: 9)
        let summary = summarize(Array(repeating: blob, count: 6))

        XCTAssertEqual(summary.fraction(for: .hunched), 1, accuracy: 1e-9)
        XCTAssertTrue(summary.isHunched)
        XCTAssertEqual(summary.totalDistance, 0, accuracy: 1e-9)
    }

    func testElongatedImmobileBlobIsRestingNotHunched() {
        // 30×6 rectangle (180 px, elongation ~5) that never moves.
        let blob = rectMask(x: 5, y: 17, w: 30, h: 6)
        let summary = summarize(Array(repeating: blob, count: 6))

        XCTAssertEqual(summary.fraction(for: .resting), 1, accuracy: 1e-9)
        XCTAssertEqual(summary.fraction(for: .hunched), 0, accuracy: 1e-9)
        XCTAssertFalse(summary.isHunched)
    }

    func testMovingBlobIsActive() {
        // Same compact blob stepping 4 px right per frame on a 40 px grid:
        // displacement 0.1 of the frame per 0.2 s = 0.5/s, well above the
        // 0.06/s active threshold, even though the grey frames are identical.
        let masks = (0..<5).map { rectMask(x: 2 + $0 * 4, y: 15, w: 9, h: 9) }
        let summary = summarize(masks)

        XCTAssertEqual(summary.fraction(for: .active), 1, accuracy: 1e-9)
        XCTAssertGreaterThan(summary.totalDistance, 0)
        XCTAssertGreaterThan(summary.meanSpeed, 0.06)
    }

    func testEmptyMaskGapsAddNoFakeDisplacement() {
        // Usable blob, then an empty mask, then the blob far away. If the
        // empty frame invented a (0.5, 0.5) centroid, total distance would be
        // large; correctly, neither interval is measurable, so distance is 0.
        let near = rectMask(x: 2, y: 15, w: 9, h: 9)
        let empty = bodyMask(width: Self.maskSide, height: Self.maskSide) { _, _ in false }
        let far = rectMask(x: 29, y: 15, w: 9, h: 9)

        let summary = summarize([near, empty, far])
        XCTAssertEqual(summary.totalDistance, 0, accuracy: 1e-9)
        XCTAssertEqual(summary.meanSpeed, 0, accuracy: 1e-9)
    }

    func testShortClipAndEmptyMaskClipHaveDistinctNotes() {
        let extractor = BehaviorFeatureExtractor()

        let tooShort = extractor.summarize(
            masks: [rectMask(x: 15, y: 15, w: 9, h: 9)],
            grays: stillGrays(count: 1),
            sampledFrameCount: 1,
            frameInterval: 0.2
        )
        XCTAssertEqual(tooShort.note, "The clip was too short to measure activity.")
        XCTAssertTrue(tooShort.isPlaceholder)

        let noMasks = extractor.summarize(
            masks: [],
            grays: [],
            sampledFrameCount: 5,
            frameInterval: 0.2
        )
        XCTAssertEqual(
            noMasks.note,
            "No body masks could be built for this clip, so activity and posture were not measured."
        )
        XCTAssertNotEqual(tooShort.note, noMasks.note)

        // Masks exist but none is believable: a third, distinct explanation.
        let empty = bodyMask(width: Self.maskSide, height: Self.maskSide) { _, _ in false }
        let noneBelievable = summarize([empty, empty, empty])
        XCTAssertTrue(noneBelievable.note.contains("none showed a believable mouse shape"), noneBelievable.note)
        XCTAssertTrue(noneBelievable.isPlaceholder)
    }

    // MARK: - FaceSelector

    func testSharpHighContrastImagePassesQualityCheck() {
        let quality = FaceSelector.evaluate(checkerImage())
        XCTAssertTrue(quality.isUsable)
        XCTAssertNil(quality.skipReason)
        XCTAssertGreaterThanOrEqual(quality.sharpness, FaceSelector.strictSharpnessThreshold)
        XCTAssertGreaterThan(quality.meanLuma, FaceSelector.minimumMeanLuma)
        XCTAssertLessThan(quality.meanLuma, FaceSelector.maximumMeanLuma)
    }

    func testFlatUniformImageIsRejectedAsBlurry() {
        let quality = FaceSelector.evaluate(flatImage(width: 64, height: 64, grey: 128))
        XCTAssertFalse(quality.isUsable)
        XCTAssertEqual(quality.skipReason, .blurry)
        XCTAssertLessThan(quality.sharpness, FaceSelector.strictSharpnessThreshold)
    }

    func testDarkImageIsRejectedAsTooDark() {
        let quality = FaceSelector.evaluate(flatImage(width: 64, height: 64, grey: 0))
        XCTAssertFalse(quality.isUsable)
        XCTAssertEqual(quality.skipReason, .tooDark)
    }

    func testCenterSquareCropIs224SquareForLandscapeAndPortrait() {
        let landscape = flatImage(width: 320, height: 160, grey: 200)
        let portrait = flatImage(width: 160, height: 320, grey: 60)

        for image in [landscape, portrait] {
            let crop = FaceSelector.centerSquareCrop(from: image)
            XCTAssertNotNil(crop)
            XCTAssertEqual(crop?.width, 224)
            XCTAssertEqual(crop?.height, 224)
        }
        XCTAssertEqual(FaceSelector.modelInputSide, 224)
    }

    func testFallbackPreservesTopKFramesAndListsActualSkipReasons() {
        // 15 flat (blurry) frames + 3 black (too dark) frames: nothing passes.
        var images = (0..<15).map { _ in flatImage(width: 64, height: 64, grey: 128) }
        images.append(contentsOf: (0..<3).map { _ in flatImage(width: 64, height: 64, grey: 0) })

        let selection = FaceSelector.select(from: images)

        XCTAssertTrue(selection.usedFallback)
        XCTAssertEqual(selection.confidenceScale, 0.75, accuracy: 1e-9)
        XCTAssertEqual(selection.keptIndices.count, FaceSelector.fallbackFrameCount)
        XCTAssertEqual(selection.keptIndices, selection.keptIndices.sorted(), "Kept frames stay in time order")
        XCTAssertEqual(Set(selection.keptIndices).count, selection.keptIndices.count, "No index is kept twice")

        let note = selection.note ?? ""
        XCTAssertTrue(note.contains("None of the 18 frames passed the quality check"), note)
        XCTAssertTrue(note.contains("blurry"), note)
        XCTAssertTrue(note.contains("too dark"), note)
        XCTAssertTrue(note.contains("Kept the 12 sharpest frames"), note)
    }

    // MARK: - GrimaceScorer / ClipAnalyzer

    func testActionUnitOrderMatchesTrainingConfig() {
        // Must match training/src/config.py ACTION_UNITS exactly, in order:
        // head i of the model predicts allCases[i].
        XCTAssertEqual(
            ActionUnit.allCases.map(\.rawValue),
            ["orbital_tightening", "nose_bulge", "cheek_bulge", "ear_position", "whisker_change"]
        )
        XCTAssertEqual(ActionUnit.maximumScorePerUnit, 2)
        XCTAssertEqual(ActionUnit.maximumTotalScore, 10)
    }

    func testMedianHandlesOddEvenSingleAndEmpty() {
        XCTAssertEqual(ClipAnalyzer.median(of: [3, 1, 2]), 2, accuracy: 1e-9)
        XCTAssertEqual(ClipAnalyzer.median(of: [4, 1, 3, 2]), 2.5, accuracy: 1e-9)
        XCTAssertEqual(ClipAnalyzer.median(of: [7]), 7, accuracy: 1e-9)
        XCTAssertEqual(ClipAnalyzer.median(of: []), 0, accuracy: 1e-9)
        // Order of the input must not matter.
        XCTAssertEqual(ClipAnalyzer.median(of: [2, 3, 1]), 2, accuracy: 1e-9)
    }

    func testPlaceholderScorerIsDeterministicAndCapsConfidence() async throws {
        let scorer = PlaceholderGrimaceScorer()
        let first = try await scorer.score(frame: checkerImage())
        let second = try await scorer.score(frame: checkerImage())

        XCTAssertEqual(first.actionUnits, second.actionUnits)
        XCTAssertEqual(first.confidence, second.confidence, accuracy: 1e-12)
        XCTAssertEqual(first.total, second.total)
        XCTAssertTrue(first.isPlaceholder)
        XCTAssertEqual(Set(first.actionUnits.keys), Set(ActionUnit.allCases))
        XCTAssertTrue(first.actionUnits.values.allSatisfy { (0...2).contains($0) })

        // Documented cap: 0.30 + 0.25 * texture <= 0.55, always below the
        // 0.65 "needs a human look" threshold, so a stub never looks trusted.
        XCTAssertLessThanOrEqual(first.confidence, 0.55)
        XCTAssertLessThan(first.confidence, ClipWelfareReport.confidenceThreshold)
    }

    func testClipAnalyzerProducesValidReportForBundledDemoClip() async throws {
        // Hard failure, not a skip: the clip is a shipped app resource, so its
        // absence means a Resources regression that must fail the suite.
        let url = try XCTUnwrap(
            Bundle.main.url(forResource: "demo_mouse_clip", withExtension: "mp4"),
            "Bundled demo clip must be present in the host app bundle"
        )

        // Explicit placeholder scorer so the test is deterministic regardless
        // of whether a trained model happens to be bundled.
        let analyzer = ClipAnalyzer(scorer: PlaceholderGrimaceScorer())
        var report: ClipWelfareReport?
        for try await update in analyzer.analyze(url: url, mouseLabel: "Test mouse") {
            if case .finished(let finished) = update {
                report = finished
            }
        }

        let finished = try XCTUnwrap(report, "ClipAnalyzer must finish with a report for the demo clip")
        XCTAssertEqual(finished.mouseLabel, "Test mouse")
        XCTAssertTrue(finished.isPlaceholder)
        XCTAssertGreaterThan(finished.sampledFrameCount, 0)
        XCTAssertGreaterThanOrEqual(finished.totalScore, 0)
        XCTAssertLessThanOrEqual(finished.totalScore, 10)
        XCTAssertGreaterThanOrEqual(finished.confidence, 0)
        XCTAssertLessThanOrEqual(finished.confidence, 1)
        XCTAssertLessThan(finished.confidence, ClipWelfareReport.confidenceThreshold)
        XCTAssertTrue(finished.needsHumanReview, "Placeholder confidence must route to human review")

        XCTAssertEqual(finished.actionUnitMedians.count, ActionUnit.allCases.count)
        for unit in ActionUnit.allCases {
            let median = finished.median(for: unit)
            XCTAssertGreaterThanOrEqual(median, 0, "\(unit.rawValue) median below range")
            XCTAssertLessThanOrEqual(median, 2, "\(unit.rawValue) median above range")
        }
    }

    // MARK: - SampleHistory

    @MainActor
    func testSeededSampleHistorySumsToDailyTotalsAndIsMarkedSample() throws {
        let container = try ModelContainer(
            for: WelfareRecord.self,
            configurations: ModelConfiguration(isStoredInMemoryOnly: true)
        )
        let context = container.mainContext

        SampleHistory.seedIfNeeded(in: context)
        // Seeding is idempotent: a second call must not duplicate the week.
        SampleHistory.seedIfNeeded(in: context)

        let records = try context.fetch(
            FetchDescriptor<WelfareRecord>(sortBy: [SortDescriptor(\WelfareRecord.createdAt)])
        )
        XCTAssertEqual(records.count, 7)
        XCTAssertTrue(records.allSatisfy { $0.isSample }, "Every seeded record must be labelled sample data")
        XCTAssertTrue(records.allSatisfy { $0.mouseLabel == SampleHistory.demoMouseLabel })

        // The five per-unit values of each seeded record sum to its daily
        // total (splitTotalAcrossActionUnits spreads the total in 0.5 steps).
        for record in records {
            let unitSum = ActionUnit.allCases.reduce(0.0) { $0 + record.actionUnitScore(for: $1) }
            XCTAssertEqual(unitSum, record.totalScore, accuracy: 1e-9)
            for unit in ActionUnit.allCases {
                let value = record.actionUnitScore(for: unit)
                XCTAssertGreaterThanOrEqual(value, 0)
                XCTAssertLessThanOrEqual(value, 2)
            }
        }
    }
}
