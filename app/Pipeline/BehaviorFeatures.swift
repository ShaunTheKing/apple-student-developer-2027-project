import CoreGraphics
import Foundation

// MARK: - Behavior features

/// Turns body masks and grey frames into the activity and posture summary the
/// results screen shows.
///
/// What is measured, all pixel-based (no pose keypoints):
///
/// * **Centroid** of the foreground mask, normalised to 0…1. Its frame-to-frame
///   displacement gives distance travelled and speed.
/// * **Immobility** when both the centroid barely moves and the pixels barely
///   change.
/// * **Area** (foreground share) and **elongation** from the second-order
///   central moments: the eigenvalues of the 2×2 covariance matrix are the
///   squared semi-axes of the best-fit ellipse, so `sqrt(λmajor / λminor)` is
///   how stretched the shape is. A compact, round blob has a low elongation.
/// * **Motion energy**: mean absolute pixel change between consecutive frames,
///   which catches movement that does not move the centroid (grooming,
///   scratching, breathing).
///
/// The bout classifier below is a small set of fixed thresholds. It is a
/// **prototype**, not a validated behavioral classifier: the thresholds were
/// chosen to be readable, and every one of them should be re-tuned against
/// labelled video before any result is trusted.
struct BehaviorFeatureExtractor: Sendable {
    /// Tunable cut-offs. Defaults are documented as prototypes on purpose.
    struct Thresholds: Sendable {
        /// Centroid speed (fraction of the frame per second) above which a
        /// bout counts as active.
        var activeSpeed: Double = 0.06
        /// Motion energy above which a bout counts as active even if the
        /// centroid is still (for example a fast turn in place).
        var activeEnergy: Double = 0.05
        /// Motion energy that suggests grooming: local movement without travel.
        var groomingEnergy: Double = 0.012
        /// Centroid speed below which the animal counts as staying put.
        var immobileSpeed: Double = 0.01
        /// Centroid displacement (fraction of the frame) below which an
        /// interval counts as immobile.
        var immobileDisplacement: Double = 0.01
        /// Motion energy below which an interval counts as immobile.
        var immobileEnergy: Double = 0.008
        /// Ellipse axis ratio below which the shape counts as compact.
        var compactElongation: Double = 1.8
        /// Share of the clip spent hunched before the hunched flag is raised.
        var hunchedFractionFlag: Double = 0.2
        /// A mask needs at least this many foreground pixels (on the ~160 px
        /// working grid) before its centroid or shape is trusted. Smaller blobs
        /// are usually stray subtraction noise, and a 5-pixel speck is always
        /// "compact", which would fire the hunched flag for no reason.
        var minimumForegroundPixels: Int = 40
    }

    let thresholds: Thresholds

    init(thresholds: Thresholds = Thresholds()) {
        self.thresholds = thresholds
    }

    // MARK: Summary

    /// Computes the activity summary for one clip.
    ///
    /// - Parameters:
    ///   - masks: one body mask per sampled frame (may be empty if masking
    ///     failed).
    ///   - grays: the same frames at the same working resolution, used for
    ///     motion energy. If the count differs from `masks`, motion reads as 0.
    ///   - sampledFrameCount: how many frames the video reader produced. Used
    ///     to tell "the clip was too short" apart from "masking failed".
    ///   - frameInterval: seconds between samples (1 / frames per second).
    func summarize(
        masks: [BodyMask],
        grays: [GrayImage],
        sampledFrameCount: Int,
        frameInterval: Double
    ) -> ActivitySummary {
        guard sampledFrameCount >= 2, frameInterval > 0 else {
            return .unavailable(note: "The clip was too short to measure activity.")
        }
        guard masks.count >= 2 else {
            return .unavailable(
                note: "No body masks could be built for this clip, so activity and posture were not measured."
            )
        }

        let geometries = masks.map(geometry(of:))
        let usableFrameCount = geometries.filter(\.isUsable).count
        let methodText = methodText(for: masks)

        guard usableFrameCount > 0 else {
            return .unavailable(
                note: "Body masks were built for \(masks.count) frames using \(methodText), but none showed a believable mouse shape, so activity and posture were not measured. Check the video by eye."
            )
        }

        let intervalCount = masks.count - 1

        // Motion energy for interval i is the change between frame i-1 and i.
        // It is whole-frame, so it does not depend on the mask being good.
        let energies: [Double] = (1..<masks.count).map { index in
            guard grays.count == masks.count else { return 0 }
            return motionEnergy(between: grays[index - 1], and: grays[index])
        }

        var boutCounts: [ActivitySummary.Bout: Int] = [:]
        var distance = 0.0
        var measuredIntervals = 0
        var immobileIntervals = 0

        for index in 1..<masks.count {
            let previous = geometries[index - 1]
            let current = geometries[index]
            let energy = energies[index - 1]

            // Only measure travel when *both* frames have a believable mouse.
            // Otherwise the centroid of an empty or noise mask would add fake
            // distance (e.g. jumping to the frame centre and back).
            var speed: Double?
            if previous.isUsable, current.isUsable,
               let from = previous.centroid, let to = current.centroid {
                let dx = to.x - from.x
                let dy = to.y - from.y
                let displacement = (dx * dx + dy * dy).squareRoot()
                speed = displacement / frameInterval
                distance += displacement
                measuredIntervals += 1
                if displacement < thresholds.immobileDisplacement && energy < thresholds.immobileEnergy {
                    immobileIntervals += 1
                }
            }

            let bout = classify(
                speed: speed,
                energy: energy,
                elongation: current.elongation,
                canJudgePosture: previous.isUsable && current.isUsable && current.shapeIsMeasurable
            )
            boutCounts[bout, default: 0] += 1
        }

        let measuredDuration = Double(measuredIntervals) * frameInterval
        let meanSpeed = measuredDuration > 0 ? distance / measuredDuration : 0
        let immobilityFraction = measuredIntervals > 0
            ? Double(immobileIntervals) / Double(measuredIntervals)
            : 0

        var fractions: [ActivitySummary.Bout: Double] = [:]
        for bout in ActivitySummary.Bout.allCases {
            fractions[bout] = Double(boutCounts[bout] ?? 0) / Double(intervalCount)
        }
        let hunchedFraction = fractions[.hunched] ?? 0
        let isHunched = hunchedFraction >= thresholds.hunchedFractionFlag

        let averageCoverage = masks.map(\.foregroundFraction).reduce(0, +) / Double(masks.count)

        return ActivitySummary(
            fractions: fractions,
            note: note(
                frameCount: masks.count,
                usableFrameCount: usableFrameCount,
                methodText: methodText,
                meanSpeed: meanSpeed,
                immobilityFraction: immobilityFraction,
                hunchedFraction: hunchedFraction,
                averageCoverage: averageCoverage
            ),
            isPlaceholder: false,
            meanSpeed: meanSpeed,
            totalDistance: distance,
            immobilityFraction: immobilityFraction,
            isHunched: isHunched
        )
    }

    // MARK: Bout classifier

    /// Rule-based bout label for one frame interval.
    ///
    /// Order matters and mirrors how a person would describe the clip:
    /// big movement wins; a compact shape that is staying put is "hunched";
    /// local motion without travel is "grooming"; everything else is resting.
    ///
    /// `speed` is `nil` when travel could not be measured for this interval
    /// (one of the two masks was unusable). Then only motion energy decides,
    /// and "hunched" is never chosen, because staying put was not shown.
    private func classify(
        speed: Double?,
        energy: Double,
        elongation: Double,
        canJudgePosture: Bool
    ) -> ActivitySummary.Bout {
        if (speed ?? 0) > thresholds.activeSpeed || energy > thresholds.activeEnergy {
            return .active
        }

        if canJudgePosture, let speed, speed < thresholds.immobileSpeed,
           elongation < thresholds.compactElongation {
            return .hunched
        }

        if energy > thresholds.groomingEnergy {
            return .grooming
        }

        return .resting
    }

    // MARK: Per-frame geometry

    /// Centroid and elongation of one mask, plus how far to trust them.
    /// Internal (not `private`) so `@testable` unit tests can assert the
    /// degenerate-shape contract (elongation 1.0, unmeasurable) directly.
    struct FrameGeometry {
        /// Normalised 0…1 centroid, or `nil` when the mask has no foreground.
        /// Deliberately *not* defaulted to the frame centre: a made-up (0.5, 0.5)
        /// would turn an empty frame into fake movement.
        var centroid: (x: Double, y: Double)?
        /// Ellipse axis ratio, ≥ 1. A degenerate shape reports 1.0 (neutral)
        /// together with `shapeIsMeasurable == false`.
        var elongation: Double = 1
        /// `false` for 0–1 pixel masks and perfectly collinear pixels, where an
        /// ellipse fit means nothing.
        var shapeIsMeasurable = false
        /// Coverage is plausible *and* there are enough pixels to trust the
        /// centroid and shape.
        var isUsable = false
    }

    /// Computes the centroid and shape stretch of a single mask.
    ///
    /// Two passes over the foreground pixels: the first finds the centroid, the
    /// second accumulates the covariance around it. Both are O(pixels), which at
    /// ~160 px on the long side is trivial.
    func geometry(of mask: BodyMask) -> FrameGeometry {
        var count = 0
        var sumX = 0.0
        var sumY = 0.0

        for y in 0..<mask.height {
            for x in 0..<mask.width where mask.pixels[y * mask.width + x] != 0 {
                sumX += Double(x)
                sumY += Double(y)
                count += 1
            }
        }

        guard count > 0 else { return FrameGeometry() }

        let meanX = sumX / Double(count)
        let meanY = sumY / Double(count)
        let isUsable = mask.coverageIsPlausible && count >= thresholds.minimumForegroundPixels
        let centroid = (x: meanX / Double(mask.width), y: meanY / Double(mask.height))

        // One pixel has no shape.
        guard count >= 2 else {
            return FrameGeometry(centroid: centroid, elongation: 1, shapeIsMeasurable: false, isUsable: isUsable)
        }

        var varianceX = 0.0
        var varianceY = 0.0
        var covariance = 0.0

        for y in 0..<mask.height {
            for x in 0..<mask.width where mask.pixels[y * mask.width + x] != 0 {
                let dx = Double(x) - meanX
                let dy = Double(y) - meanY
                varianceX += dx * dx
                varianceY += dy * dy
                covariance += dx * dy
            }
        }

        varianceX /= Double(count)
        varianceY /= Double(count)
        covariance /= Double(count)

        // Eigenvalues of [[varX, cov], [cov, varY]] in closed form.
        let trace = varianceX + varianceY
        let determinant = varianceX * varianceY - covariance * covariance
        let half = trace / 2
        let root = max(0, half * half - determinant).squareRoot()
        let major = max(0, half + root)
        let minor = half - root

        // Collinear pixels give a zero minor axis: the ratio would be infinite
        // and meaningless. Report the neutral 1.0 and mark the shape unusable,
        // so it can neither look "stretched" nor "compact".
        guard minor > 1e-6 else {
            return FrameGeometry(centroid: centroid, elongation: 1, shapeIsMeasurable: false, isUsable: isUsable)
        }

        // Axis ratio = sqrt(λmajor / λminor). Capped so a hairline mask cannot
        // produce a huge number.
        let elongation = min(10, (major / minor).squareRoot())

        return FrameGeometry(
            centroid: centroid,
            elongation: elongation,
            shapeIsMeasurable: true,
            isUsable: isUsable
        )
    }

    // MARK: Motion energy

    /// Mean absolute grey-level change between two frames, normalised to 0…1.
    private func motionEnergy(between previous: GrayImage, and current: GrayImage) -> Double {
        guard
            previous.width == current.width,
            previous.height == current.height,
            !previous.pixels.isEmpty
        else { return 0 }

        var total = 0
        for index in previous.pixels.indices {
            total += abs(Int(previous.pixels[index]) - Int(current.pixels[index]))
        }
        return Double(total) / Double(previous.pixels.count) / 255
    }

    // MARK: Note text

    /// Which masking method(s) were used, in plain words.
    private func methodText(for masks: [BodyMask]) -> String {
        let methods = Set(masks.map(\.method))
        if methods.count == 1, let method = methods.first {
            return method.displayName
        }
        return "a mix of background subtraction and Apple Vision masks"
    }

    /// One honest paragraph describing where the numbers came from.
    private func note(
        frameCount: Int,
        usableFrameCount: Int,
        methodText: String,
        meanSpeed: Double,
        immobilityFraction: Double,
        hunchedFraction: Double,
        averageCoverage: Double
    ) -> String {
        func percent(_ value: Double) -> String {
            (value * 100).formatted(.number.precision(.fractionLength(0))) + "%"
        }

        var text = "Activity measured from \(frameCount) frames using \(methodText). "
        text += "Mean speed \(meanSpeed.formatted(.number.precision(.fractionLength(3)))) of the frame per second; "
        text += "still for \(percent(immobilityFraction)) of the time it could be measured."

        if hunchedFraction > 0 {
            text += " Compact, hunched posture for \(percent(hunchedFraction)) of the clip."
        }

        if usableFrameCount < frameCount {
            text += " Only \(usableFrameCount) of \(frameCount) frames had a believable mouse mask "
            text += "(it covered \(percent(averageCoverage)) of the frame on average), "
            text += "so movement and posture come from those frames only and are a rough estimate."
        }

        text += " Bouts come from fixed prototype thresholds, not a validated classifier."
        return text
    }
}
