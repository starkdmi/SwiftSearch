import CoreGraphics
import CryptoKit
import Foundation
import Testing

@testable import SemanticSearch
@testable import SemanticSearchApple

/// `ReferenceImage` against Pillow, byte for byte.
///
/// `Fixtures/reference-images/manifest.json` holds the SHA-256 of what Pillow
/// 13.0.0 decodes from each file there and of what its `Image.resize` makes of
/// generated pixels; `make-fixtures.py` beside it wrote both and checks them
/// against any other Pillow. A digest says equal or not and nothing about how
/// far: run that script when one of these fails.
@Suite("Reference image decode and resize")
struct ReferenceImageTests {

    // MARK: - Fixtures

    struct Manifest: Decodable, Sendable {
        struct File: Decodable, Sendable, CustomTestStringConvertible {
            let file: String
            let width: Int
            let height: Int
            let sequential: Bool
            let sha256: String
            var testDescription: String { file }
        }
        struct Resize: Decodable, Sendable, CustomTestStringConvertible {
            let width: Int
            let height: Int
            let seed: UInt32
            let toWidth: Int
            let toHeight: Int
            let filter: String
            let verticalFirst: Bool
            let sha256: String
            var testDescription: String {
                "\(width)x\(height) to \(toWidth)x\(toHeight), \(filter)"
            }
        }
        struct DecodedThenResized: Decodable, Sendable {
            let file: String
            let toWidth: Int
            let toHeight: Int
            let filter: String
            let sha256: String
        }
        let files: [File]
        let resizes: [Resize]
        let decodedThenResized: [DecodedThenResized]
    }

    static func fixture(_ name: String) throws -> URL {
        try #require(
            Bundle.module.url(
                forResource: (name as NSString).deletingPathExtension,
                withExtension: (name as NSString).pathExtension,
                subdirectory: "Fixtures/reference-images"),
            "fixture reference-images/\(name) is not in the test bundle")
    }

    static let manifest: Manifest = {
        // A missing manifest is a broken checkout: every test here would
        // otherwise pass over no cases.
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        do {
            return try decoder.decode(
                Manifest.self, from: Data(contentsOf: fixture("manifest.json")))
        } catch {
            fatalError("reference-images/manifest.json: \(error)")
        }
    }()

    /// The high byte of each state of a linear congruential generator, as
    /// `noise` in `make-fixtures.py`.
    static func noise(_ count: Int, seed: UInt32) -> Data {
        var state = seed
        var bytes = Data(count: count)
        for index in 0..<count {
            state = state &* 1_664_525 &+ 1_013_904_223
            bytes[index] = UInt8(state >> 24)
        }
        return bytes
    }

    static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    static func filter(_ name: String) throws -> ReferenceImage.Pixels.Filter {
        switch name {
        case "bicubic": .bicubic
        case "lanczos": .lanczos
        default: throw FixtureError.unknownFilter(name)
        }
    }

    enum FixtureError: Error { case unknownFilter(String) }

    // MARK: - Decode

    @Test("A file decodes to the bytes Pillow reads from it", arguments: manifest.files)
    func decodesAsPillow(_ file: Manifest.File) throws {
        let pixels = try ReferenceImage.pixels(.fileURL(Self.fixture(file.file)))
        #expect(pixels.width == file.width)
        #expect(pixels.height == file.height)
        // A JPEG the sequential decoder leaves to ImageIO is ImageIO's
        // picture of it: close to Pillow's, never equal.
        if file.sequential || !file.file.hasSuffix(".jpg") {
            #expect(Self.digest(pixels.rgb) == file.sha256)
        }
    }

    @Test("Encoded bytes decode as their file does")
    func encodedBytesDecodeAsTheFile() throws {
        for name in ["ycc420-q75-61x47.jpg", "orientation-6-24x16.jpg", "rgba-40x30.png"] {
            let url = try Self.fixture(name)
            let type = name.hasSuffix(".png") ? "public.png" : "public.jpeg"
            #expect(
                try ReferenceImage.pixels(.encoded(Data(contentsOf: url), contentType: type))
                    == ReferenceImage.pixels(.fileURL(url)), "\(name)")
        }
    }

    @Test(
        "The sequential decoder takes what it covers and leaves the rest to ImageIO",
        arguments: manifest.files.filter { $0.file.hasSuffix(".jpg") })
    func sequentialDecoderCoverage(_ file: Manifest.File) throws {
        let data = try Data(contentsOf: Self.fixture(file.file))
        #expect(SequentialJPEG.isJPEG(data))
        let decoded = SequentialJPEG.decode(data)
        #expect((decoded != nil) == file.sequential)
        // Stored order, before the orientation: the sides as the frame
        // header gives them.
        if let decoded {
            #expect(decoded.rgb.count == decoded.width * decoded.height * 3)
            #expect(decoded.width * decoded.height == file.width * file.height)
        }
    }

    /// Pillow opens no JPEG that ends early, not even one missing only its
    /// last marker, so there are no reference pixels for one.
    @Test("A stream cut short anywhere is refused, not read past its end")
    func truncatedStreamsAreRefused() throws {
        for name in [
            "ycc420-q75-61x47.jpg", "ycc420-restart-53x41.jpg", "ycc420-scans-45x38.jpg",
        ] {
            let data = try Data(contentsOf: Self.fixture(name))
            #expect(SequentialJPEG.decode(data) != nil, "\(name)")
            for length in 0..<data.count {
                #expect(
                    SequentialJPEG.decode(data.prefix(length)) == nil,
                    "\(name) cut to \(length) bytes")
            }
        }
    }

    /// The decoder reads untrusted files through unchecked pointers: a byte
    /// changed anywhere — a table length, a sampling factor, a Huffman count,
    /// the entropy-coded data — must end in pixels of the frame's size or in
    /// `nil`. Only a sanitizer sees a read or write out of bounds, so this is
    /// the case to run under `swift test --sanitize=address`; there, every
    /// fixture with eight values a byte, 311,110 streams, decoded clean.
    @Test("A corrupted stream decodes to a frame or to nothing")
    func corruptedStreamsDoNotTrap() throws {
        for name in ["ycc411-q85-45x38.jpg", "ycc420-restart-53x41.jpg", "gray-q80-50x37.jpg"] {
            let original = try Data(contentsOf: Self.fixture(name))
            var state: UInt32 = 7
            for offset in 2..<original.count {
                state = state &* 1_664_525 &+ 1_013_904_223
                var data = original
                data[offset] = UInt8(state >> 24)
                if let decoded = SequentialJPEG.decode(data) {
                    #expect(decoded.rgb.count == decoded.width * decoded.height * 3)
                }
            }
        }
    }

    @Test("A frame larger than Pillow would open is left to ImageIO")
    func oversizedFramesAreRefused() throws {
        var data = try Data(contentsOf: Self.fixture("gray-q80-50x37.jpg"))
        // SOF0: marker, length, precision, then height and width, 16 bits each.
        let frame = try #require(data.firstRange(of: Data([0xFF, 0xC0])))
        for offset in 5...8 { data[frame.lowerBound + offset] = 0xFF }
        #expect(SequentialJPEG.decode(data) == nil)
    }

    @Test("What is not an image is an error, and a missing file its own")
    func undecodableInputThrows() throws {
        #expect(throws: SemanticSearchError.self) {
            try ReferenceImage.pixels(
                .encoded(Data("not an image".utf8), contentType: "public.png"))
        }
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("missing-\(UUID().uuidString).jpg")
        do {
            _ = try ReferenceImage.pixels(.fileURL(missing))
            Issue.record("a missing file decoded")
        } catch let error as SemanticSearchError {
            guard case .mediaUnavailable = error else {
                Issue.record("expected mediaUnavailable, got \(error)")
                return
            }
        }
    }

    @Test("The image over the pixels draws back as the same values")
    func cgImageKeepsTheValues() throws {
        let pixels = try ReferenceImage.pixels(.fileURL(Self.fixture("ycc444-q90-64x48.jpg")))
        let image = try ReferenceImage.decode(.fileURL(Self.fixture("ycc444-q90-64x48.jpg")))
        #expect(image.width == pixels.width)
        #expect(image.height == pixels.height)

        let sRGB = try #require(CGColorSpace(name: CGColorSpace.sRGB))
        var drawn = [UInt8](repeating: 0, count: image.width * image.height * 4)
        try drawn.withUnsafeMutableBytes { buffer in
            let context = try #require(
                CGContext(
                    data: buffer.baseAddress, width: image.width, height: image.height,
                    bitsPerComponent: 8, bytesPerRow: image.width * 4, space: sRGB,
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
            context.draw(
                image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        }
        let rgb = Data(drawn.enumerated().filter { $0.offset % 4 != 3 }.map(\.element))
        #expect(rgb == pixels.rgb)
    }

    // MARK: - Resize

    @Test("A resize gives the bytes of Pillow's Image.resize", arguments: manifest.resizes)
    func resizesAsPillow(_ resize: Manifest.Resize) throws {
        let pixels = ReferenceImage.Pixels(
            width: resize.width, height: resize.height,
            rgb: Self.noise(resize.width * resize.height * 3, seed: resize.seed))
        let resized = pixels.resized(
            width: resize.toWidth, height: resize.toHeight,
            filter: try Self.filter(resize.filter))
        #expect(resized.width == resize.toWidth)
        #expect(resized.height == resize.toHeight)
        #expect(Self.digest(resized.rgb) == resize.sha256)
    }

    /// The cases where Pillow 13 runs the vertical pass first are the ones
    /// an earlier Pillow resizes differently; the manifest has to hold some
    /// on each side of the rule, and the two at its edge.
    @Test("The manifest covers both orders of the passes")
    func bothPassOrdersAreCovered() {
        let resizes = Self.manifest.resizes
        #expect(resizes.contains { $0.verticalFirst && $0.toWidth != $0.width })
        #expect(resizes.contains { !$0.verticalFirst && $0.toHeight < $0.height })
        // Height down by exactly twice the width's ten pixels, and by one more.
        #expect(
            resizes.contains { $0.height == 140 && $0.toHeight == 120 && !$0.verticalFirst })
        #expect(resizes.contains { $0.height == 141 && $0.toHeight == 120 && $0.verticalFirst })
    }

    @Test("A decoded file resizes to Pillow's bytes")
    func decodedFileResizesAsPillow() throws {
        #expect(!Self.manifest.decodedThenResized.isEmpty)
        for expected in Self.manifest.decodedThenResized {
            let pixels = try ReferenceImage.pixels(.fileURL(Self.fixture(expected.file)))
            let resized = pixels.resized(
                width: expected.toWidth, height: expected.toHeight,
                filter: try Self.filter(expected.filter))
            #expect(Self.digest(resized.rgb) == expected.sha256, "\(expected.filter)")
        }
    }

    @Test("A resize to the same size is the image itself")
    func sameSizeIsACopy() {
        let pixels = ReferenceImage.Pixels(width: 9, height: 4, rgb: Self.noise(108, seed: 3))
        #expect(pixels.resized(width: 9, height: 4, filter: .bicubic) == pixels)
        #expect(pixels.resized(width: 9, height: 4, filter: .lanczos) == pixels)
    }

    @Test("A flat image stays flat at any size")
    func flatImageStaysFlat() {
        let flat = ReferenceImage.Pixels(
            width: 31, height: 17, rgb: Data(repeating: 200, count: 31 * 17 * 3))
        for (width, height) in [(7, 5), (64, 48), (31, 3), (3, 17), (1, 1)] {
            for filter in [ReferenceImage.Pixels.Filter.bicubic, .lanczos] {
                let resized = flat.resized(width: width, height: height, filter: filter)
                #expect(resized.rgb == Data(repeating: 200, count: width * height * 3))
            }
        }
    }
}
