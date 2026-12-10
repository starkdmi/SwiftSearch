import CryptoKit
import Foundation
import MLXVLM
import SemanticSearch
import XCTest

@testable import SemanticSearchMLX

/// What EmbeddingGemma 2's vision tower is given, against the reference's
/// image processor.
///
/// The digests are of the float32 values transformers'
/// `Gemma4ImageProcessorPil` makes of each picture, read as `load_image`
/// reads it, under the checkpoint's own `processor_config.json`
/// (`Fixtures/reference-images/image-tensors.py`, transformers 5.19.0, Pillow
/// 13.0.0). Equal digests are equal tensors: every stage in front of the
/// model — decode, orientation, resize, rescale — is then the reference's to
/// the bit, and what is left between two vectors is the model's arithmetic.
///
/// Loads no weights and runs with every model gate off.
final class EmbeddingGemmaImageTensorTests: XCTestCase {

    /// The image keys of google/embeddinggemma-2's `processor_config.json`.
    private static let processorConfiguration = """
        {
          "processor_class": "EmbeddingGemma2Processor",
          "image_processor": {
            "do_normalize": false,
            "image_seq_length": 280,
            "max_soft_tokens": 280,
            "patch_size": 16,
            "pooling_kernel_size": 3
          }
        }
        """

    private struct Expected {
        let fixture: String
        let height: Int
        let width: Int
        let sha256: String
    }

    private static let expected = [
        // A PNG, 850×1100, reduced.
        Expected(
            fixture: "library/bramble-recipe.png", height: 912, width: 672,
            sha256: "955d6928686a66bc40563fd2d10395029bd955ae3f8304e812341f2e274c6e57"),
        Expected(
            fixture: "library/oxford-timetable.png", height: 912, width: 672,
            sha256: "1d8e248f4d2f541e8b8510d3fe08eed98a3e81fa3b5323f23f13f66b460bbf9b"),
        // A 4:2:0 JPEG, 61×47, enlarged: the decode has to be libjpeg-turbo's.
        Expected(
            fixture: "reference-images/ycc420-q75-61x47.jpg", height: 672, width: 912,
            sha256: "9a7abe4a7dbc8d189c4a56cca4853fdcce866795799cb6c8bfafb931c3c6aaf6"),
        // Stored 24×16 with EXIF orientation 6: upright it is 16×24.
        Expected(
            fixture: "reference-images/orientation-6-24x16.jpg", height: 960, width: 624,
            sha256: "5ce4a48b6e0738b2061d37dfed54cc868d100800c9225d1629245c7c0c9707a1"),
    ]

    private func fixture(_ path: String) throws -> URL {
        let name = (path as NSString).lastPathComponent
        return try XCTUnwrap(
            Bundle.module.url(
                forResource: (name as NSString).deletingPathExtension,
                withExtension: (name as NSString).pathExtension,
                subdirectory: "Fixtures/" + (path as NSString).deletingLastPathComponent),
            "fixture \(path) is not in the test bundle")
    }

    func testImageValuesAreTheReferenceProcessors() throws {
        let configuration = try JSONDecoder().decode(
            Gemma4ProcessorConfiguration.self, from: Data(Self.processorConfiguration.utf8))
        for expected in Self.expected {
            let url = try fixture(expected.fixture)
            let image = try EmbeddingGemma2Provider.imageValues(.fileURL(url), configuration)
            XCTAssertEqual(image.height, expected.height, expected.fixture)
            XCTAssertEqual(image.width, expected.width, expected.fixture)
            XCTAssertEqual(image.values.count, expected.height * expected.width * 3)
            let digest = image.values.withUnsafeBufferPointer { values in
                SHA256.hash(data: Data(buffer: values))
            }
            XCTAssertEqual(
                digest.map { String(format: "%02x", $0) }.joined(), expected.sha256,
                expected.fixture)
        }
    }
}
