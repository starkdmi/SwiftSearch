import CoreGraphics
import CoreImage
import Foundation
import ImageIO
import SemanticSearch
import UniformTypeIdentifiers
import XCTest

@testable import SemanticSearchMLX

/// The pixels `EmbeddingGemma2Provider` hands its image processor, read back
/// without a model.
///
/// Nothing here is gated: it needs no weights and runs no MLX, so it runs
/// wherever the bundle does. The embedding tests that would notice a picture
/// decoded wrongly are opt-in and load the model; these notice it on a machine
/// that has downloaded nothing.
///
/// The images are made here, so every expected value is known. PNG stores
/// them exactly.
final class EmbeddingGemmaImageDecodingTests: XCTestCase {

    private let width = 16
    private let height = 9

    /// RGBA8 with red rising across, green rising down and blue falling
    /// across: no two pixels alike, and none of them black.
    private func pattern(alpha: (_ x: Int, _ y: Int) -> UInt8 = { _, _ in 255 }) -> [UInt8] {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        for y in 0..<height {
            for x in 0..<width {
                let index = (y * width + x) * 4
                bytes[index] = UInt8(40 + x * 13)
                bytes[index + 1] = UInt8(30 + y * 25)
                bytes[index + 2] = UInt8(250 - x * 11)
                bytes[index + 3] = alpha(x, y)
            }
        }
        return bytes
    }

    private func encoded(_ rgba: [UInt8], as type: UTType, alpha: CGImageAlphaInfo) throws
        -> Data
    {
        let space = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let provider = try XCTUnwrap(CGDataProvider(data: Data(rgba) as CFData))
        let image = try XCTUnwrap(
            CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4, space: space,
                bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue), provider: provider,
                decode: nil, shouldInterpolate: false, intent: .defaultIntent))
        let data = NSMutableData()
        let destination = try XCTUnwrap(
            CGImageDestinationCreateWithData(data, type.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(
            destination, image,
            [kCGImageDestinationLossyCompressionQuality: 1.0] as CFDictionary)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return data as Data
    }

    /// `image` as RGBA8 in sRGB, rows from the top, with no colour management
    /// between its values and the bytes.
    private func rendered(_ image: CIImage) -> [UInt8] {
        XCTAssertEqual(image.extent, CGRect(x: 0, y: 0, width: width, height: height))
        let context = CIContext(options: [.workingColorSpace: NSNull()])
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        context.render(
            image, toBitmap: &bytes, rowBytes: width * 4, bounds: image.extent,
            format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
        return bytes
    }

    private func colour(_ bytes: [UInt8]) -> [UInt8] {
        bytes.enumerated().filter { $0.offset % 4 != 3 }.map(\.element)
    }

    /// A PNG's pixels arrive as they were stored, from bytes and from a file.
    ///
    /// On macOS 27.2 they arrived as zeros: the decoded bitmap was relabelled
    /// sRGB by building a second image on ImageIO's data provider, which Core
    /// Image reads as black.
    func testPNGPixelsAreTheStoredValues() throws {
        let source = pattern()
        let data = try encoded(source, as: .png, alpha: .noneSkipLast)

        let fromBytes = rendered(
            try EmbeddingGemma2Provider.decodedImage(.encoded(data, contentType: "public.png")))
        XCTAssertEqual(colour(fromBytes), colour(source))

        let directory = try Integration.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("pattern.png")
        try data.write(to: url)
        let fromFile = rendered(try EmbeddingGemma2Provider.decodedImage(.fileURL(url)))
        XCTAssertEqual(colour(fromFile), colour(source))
    }

    /// A JPEG's pixels arrive as its decoder gives them: near the source,
    /// which is all a lossy format promises, and nowhere near black.
    func testJPEGPixelsAreTheDecodedValues() throws {
        let source = colour(pattern())
        let data = try encoded(pattern(), as: .jpeg, alpha: .noneSkipLast)
        let decoded = colour(
            rendered(
                try EmbeddingGemma2Provider.decodedImage(
                    .encoded(data, contentType: "public.jpeg"))))

        let difference = zip(decoded, source).map { abs(Int($0) - Int($1)) }
        XCTAssertLessThan(Double(difference.reduce(0, +)) / Double(difference.count), 4)
        XCTAssertLessThan(difference.max() ?? 255, 24)
    }

    /// A pixel under a straight alpha keeps the colour it was stored with,
    /// whatever its alpha: the reference drops the channel without
    /// compositing.
    func testColourUnderStraightAlphaIsKept() throws {
        let source = pattern { x, y in UInt8((x * 17 + y * 5) % 256) }
        let data = try encoded(source, as: .png, alpha: .last)
        let decoded = rendered(
            try EmbeddingGemma2Provider.decodedImage(.encoded(data, contentType: "public.png")))

        XCTAssertEqual(colour(decoded), colour(source))
        // And the picture handed on is opaque.
        XCTAssertTrue(
            stride(from: 3, to: decoded.count, by: 4).allSatisfy { decoded[$0] == 255 })
    }
}
