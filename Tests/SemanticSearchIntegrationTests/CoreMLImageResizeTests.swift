import Foundation
import SemanticSearchApple
import XCTest

@testable import FluidUseEmbeddingGemma2

/// The Core ML runtime's image resize against `ReferenceImage`'s.
///
/// The package holds two ports of Pillow's resampler: the vendored runtime
/// depends on none of this package's own targets, so it carries its own. The
/// one in `SemanticSearchApple` is held to SHA-256 digests of Pillow 13.0.0's output
/// (`ReferenceImageTests`); this holds the vendored one to it, on sizes either
/// side of Pillow 13's rule for which pass runs first, so the two EmbeddingGemma
/// 2 providers are shown the same pixels.
///
/// Loads no model and runs with every model gate off.
final class CoreMLImageResizeTests: XCTestCase {

    /// The high byte of each state of a linear congruential generator.
    private func noise(_ count: Int, seed: UInt32) -> [UInt8] {
        var state = seed
        var bytes = [UInt8](repeating: 0, count: count)
        var index = 0
        while index < count {
            state = state &* 1_664_525 &+ 1_013_904_223
            bytes[index] = UInt8(state >> 24)
            index += 1
        }
        return bytes
    }

    func testVendoredResizeGivesTheReferenceResamplersBytes() {
        // (width, height) to (width, height); the height loses more than
        // twice the width's pixels in the cases marked vertical first.
        let cases: [(from: (Int, Int), to: (Int, Int), verticalFirst: Bool)] = [
            ((128, 96), (48, 48), false),
            ((48, 48), (96, 144), false),
            ((40, 100), (20, 100), false),
            ((850, 1_100), (672, 912), false),
            ((100, 140), (90, 120), false),
            ((100, 141), (90, 120), true),
            ((100, 40), (100, 20), true),
            ((37, 53), (101, 29), true),
            ((144, 256), (128, 128), true),
            ((300, 2_100), (144, 1_008), true),
        ]
        for (index, (from, to, verticalFirst)) in cases.enumerated() {
            let name = "\(from.0)x\(from.1) to \(to.0)x\(to.1)"
            XCTAssertEqual(
                from.1 - to.1 > 0 && from.1 - to.1 > (from.0 - to.0) * 2, verticalFirst, name)

            let rgb = noise(from.0 * from.1 * 3, seed: UInt32(100 + index))
            var rgbx = [UInt8](repeating: 255, count: from.0 * from.1 * 4)
            var pixel = 0
            while pixel < from.0 * from.1 {
                rgbx[pixel * 4] = rgb[pixel * 3]
                rgbx[pixel * 4 + 1] = rgb[pixel * 3 + 1]
                rgbx[pixel * 4 + 2] = rgb[pixel * 3 + 2]
                pixel += 1
            }

            let vendored = EmbeddingGemma2Vision.resized(
                rgbx, width: from.0, height: from.1, to: to.0, to.1)
            let reference = ReferenceImage.Pixels(width: from.0, height: from.1, rgb: Data(rgb))
                .resized(width: to.0, height: to.1, filter: .bicubic)

            XCTAssertEqual(vendored.count, to.0 * to.1 * 4, name)
            guard vendored.count == to.0 * to.1 * 4 else { continue }
            var differing = 0
            pixel = 0
            while pixel < to.0 * to.1 {
                for channel in 0..<3
                where vendored[pixel * 4 + channel] != reference.rgb[pixel * 3 + channel] {
                    differing += 1
                }
                pixel += 1
            }
            XCTAssertEqual(differing, 0, "\(name): values that differ")
        }
    }
}
