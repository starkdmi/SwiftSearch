import CoreGraphics
import CryptoKit
import Foundation
import SemanticSearch
import SemanticSearchApple
import XCTest

@testable import SemanticSearchMLX

/// The captioner on its own.
final class CaptionIntegrationTests: XCTestCase {

    /// Pure; runs without the gate. For a model whose tiles follow the
    /// image's size, a picture is brought down to a 1024 long side, and
    /// further when that leaves its short side just over a tile.
    func testCaptionImageSizeFitsTheVisionTiles() {
        func size(_ width: Int, _ height: Int) -> [Int]? {
            MLXImageCaptioner.preferredSize(width: width, height: height).map {
                [$0.width, $0.height]
            }
        }
        // 16:9 at a 1024 long side leaves the short side at 576 — just over
        // one 512 tile — so it is brought down to one tile row.
        XCTAssertEqual(size(1_920, 1_080), [896, 504])
        XCTAssertEqual(size(1_280, 720), [896, 504])
        XCTAssertEqual(size(1_080, 1_920), [504, 896])
        // 4:3 at 1024 is 768 short: two tile rows either way, so keep 1024.
        XCTAssertEqual(size(4_000, 3_000), [1_024, 768])
        // Never upscales.
        XCTAssertNil(size(800, 600))
        XCTAssertNil(size(512, 512))
    }

    /// Pure. Each model gets its own prompt unless one is given; any but
    /// LFM2-VL keeps the one every model had before.
    func testPromptsPerModel() async {
        typealias Configuration = MLXImageCaptioner.Configuration
        XCTAssertEqual(Configuration().prompt, "Provide a caption for an image.")
        XCTAssertEqual(
            Configuration(model: "mlx-community/Qwen2-VL-2B-Instruct-4bit").prompt,
            "Provide a caption for an image.")
        XCTAssertEqual(
            Configuration(model: MLXImageCaptioner.lfm25VL450M).prompt,
            "Describe this image in one sentence.")
        XCTAssertEqual(
            Configuration(model: MLXImageCaptioner.lfm25VL450M, prompt: "Describe this image.")
                .prompt,
            "Describe this image.")
        // Changing the model changes a prompt nobody chose, and only that.
        var configuration = Configuration()
        configuration.model = MLXImageCaptioner.lfm25VL450M
        XCTAssertEqual(configuration.prompt, "Describe this image in one sentence.")
        configuration.prompt = "Describe this image."
        configuration.model = MLXImageCaptioner.smolVLM2
        XCTAssertEqual(configuration.prompt, "Describe this image.")
        let captioner = ModelProfile.Captioning.captioner(model: MLXImageCaptioner.lfm25VL450M)
        let prompt = await captioner.configuration.prompt
        XCTAssertEqual(prompt, "Describe this image in one sentence.")
    }

    /// Pure. The canvas a SmolVLM image is put on, against transformers'
    /// `SmolVLMImageProcessorPil` under SmolVLM2's `preprocessor_config.json`:
    /// the sizes of its two resizes, and the SHA-256 of the canvas's bytes
    /// (`Fixtures/reference-images/smolvlm-canvas.py`, transformers 5.19.0,
    /// Pillow 13.0.0). The generated pictures are the script's
    /// `noise:<size>:<seed>`.
    func testTilingCanvasIsTheReferenceProcessors() throws {
        let canvas = MLXImageCaptioner.TilingCanvas(longestEdge: 2_048, tile: 512)
        func sizes(_ width: Int, _ height: Int) -> [Int] {
            let (fitted, whole) = MLXImageCaptioner.canvasSizes(
                width: width, height: height, canvas)
            return [fitted.width, fitted.height, whole.width, whole.height]
        }
        XCTAssertEqual(sizes(1_920, 1_080), [2_048, 1_152, 2_048, 1_536])
        XCTAssertEqual(sizes(1_024, 576), [2_048, 1_152, 2_048, 1_536])
        XCTAssertEqual(sizes(576, 1_024), [1_152, 2_048, 1_536, 2_048])
        XCTAssertEqual(sizes(4_032, 3_024), [2_048, 1_536, 2_048, 1_536])
        XCTAssertEqual(sizes(850, 1_100), [1_582, 2_048, 2_048, 2_048])
        // The short side is truncated and made even: 1,026, not 1,025.
        XCTAssertEqual(sizes(1_000, 501), [2_048, 1_026, 2_048, 1_536])
        // Two tiles high. The original's ratio would ask for 1,024.4 pixels.
        XCTAssertEqual(sizes(5_000, 2_501), [2_048, 1_024, 2_048, 1_024])
        XCTAssertEqual(sizes(300, 2_100), [292, 2_048, 512, 2_048])

        func noise(_ width: Int, _ height: Int, seed: UInt32) -> ReferenceImage.Pixels {
            var state = seed
            var bytes = [UInt8](repeating: 0, count: width * height * 3)
            var index = 0
            while index < bytes.count {
                state = state &* 1_664_525 &+ 1_013_904_223
                bytes[index] = UInt8(state >> 24)
                index += 1
            }
            return ReferenceImage.Pixels(width: width, height: height, rgb: Data(bytes))
        }
        func fixture(_ directory: String, _ name: String) throws -> ReferenceImage.Pixels {
            let url = try XCTUnwrap(
                Bundle.module.url(
                    forResource: (name as NSString).deletingPathExtension,
                    withExtension: (name as NSString).pathExtension,
                    subdirectory: "Fixtures/" + directory),
                "fixture \(directory)/\(name) is not in the test bundle")
            return try ReferenceImage.pixels(.fileURL(url))
        }
        let expected: [(name: String, pixels: ReferenceImage.Pixels, sha256: String)] = [
            // Enlarged: a page and a small JPEG.
            (
                "bramble-recipe.png", try fixture("library", "bramble-recipe.png"),
                "df77de52c43fcc68b15df2ac93859e41c1ce3361eb8430d6c7a65cb63f3809c2"
            ),
            (
                "ycc420-q75-61x47.jpg", try fixture("reference-images", "ycc420-q75-61x47.jpg"),
                "cf144eb399ff29b87f9e63057a7e66ccf0b5b254e7771f7deac1b47384a1c780"
            ),
            // Reduced, then its short side enlarged to whole tiles.
            (
                "noise 2600x1463", noise(2_600, 1_463, seed: 7),
                "244fadc37df93e7a52e7b458cdddfff711b2f6d396ce01e037f3e16cb8a7ed20"
            ),
            // A tall strip: Pillow 13 runs its vertical pass first here, and
            // an earlier Pillow gives other bytes.
            (
                "noise 300x2100", noise(300, 2_100, seed: 9),
                "acf099290dca1faa7041c6254ffbdb2eee663f46e25c2d9c9beb77b3cdaabe23"
            ),
        ]
        for (name, pixels, sha256) in expected {
            let placed = MLXImageCaptioner.onCanvas(pixels, canvas)
            let sizes = MLXImageCaptioner.canvasSizes(
                width: pixels.width, height: pixels.height, canvas)
            XCTAssertEqual(placed.width, sizes.canvas.width, name)
            XCTAssertEqual(placed.height, sizes.canvas.height, name)
            XCTAssertEqual(
                SHA256.hash(data: placed.rgb).map { String(format: "%02x", $0) }.joined(),
                sha256, name)
        }

    }

    /// Pure. Captions made before a tiling canvas was given the whole
    /// picture are not kept — whatever the checkpoint is called. Whether a
    /// model has a canvas is in its files, the fingerprint is asked for
    /// before they are read, and going by the name let a SmolVLM checkpoint
    /// in a directory called something else keep captions of the reduced
    /// picture beside new ones of the whole.
    func testEarlierCaptionsAreNotKeptUnderAnyName() async {
        let models: [ModelReference] = [
            MLXImageCaptioner.smolVLM2, MLXImageCaptioner.lfm25VL450M, "/models/captioner",
        ]
        for model in models {
            let configuration = MLXImageCaptioner.Configuration(model: model)
            // The fingerprint as it was computed before the change.
            let earlier = StableHash.of { hasher in
                hasher.append("mlx.caption.v1")
                hasher.append(configuration.model.identity)
                hasher.append(configuration.prompt)
                hasher.append(configuration.maximumTokens)
                hasher.append(configuration.maximumDimension)
                hasher.append("greedy")
            }
            let fingerprint = await MLXImageCaptioner(configuration: configuration)
                .configurationFingerprint
            XCTAssertNotEqual(fingerprint, earlier, configuration.model.identity)
        }
    }

    func testCaptionsARenderedScene() async throws {
        try XCTSkipUnless(
            Integration.runsCaptionTests,
            "set SEMANTIC_SEARCH_RUN_CAPTION_TESTS=1 to run the captioner")

        let size = 640
        let context = try XCTUnwrap(
            CGContext(
                data: nil, width: size, height: size, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: size, height: size))
        context.setFillColor(CGColor(red: 0.9, green: 0.05, blue: 0.05, alpha: 1))
        context.fillEllipse(in: CGRect(x: 160, y: 160, width: 320, height: 320))
        let data = try ImageDecoding.encode(try XCTUnwrap(context.makeImage()))

        let captioner = ModelProfile.Captioning.captioner(
            model: Integration.captionModel, prompt: Integration.captionPrompt)
        let loadStarted = ContinuousClock.now
        try await captioner.prepare()
        let loaded = ContinuousClock.now - loadStarted

        let started = ContinuousClock.now
        let first = try await captioner.caption(.encoded(data, contentType: "public.png"))
        let elapsed = ContinuousClock.now - started
        let second = try await captioner.caption(.encoded(data, contentType: "public.png"))
        await captioner.release()

        Integration.measure(
            "caption.rendered",
            [
                "load_ms": String(format: "%.0f", Integration.milliseconds(loaded)),
                "caption_ms": String(format: "%.0f", Integration.milliseconds(elapsed)),
                "caption": first,
                "peak_mb": String(format: "%.0f", Integration.peakFootprintMegabytes()),
            ])
        XCTAssertFalse(first.isEmpty)
        XCTAssertEqual(first, second, "greedy decoding should be deterministic")
        let words = Set(first.lowercased().split { !$0.isLetter }.map(String.init))
        XCTAssertFalse(
            words.isDisjoint(with: ["red", "circle", "ball", "dot", "sphere", "round"]),
            "caption should describe a red circle: \(first)")
    }

    /// The library's two pictures, a recipe card and a timetable: what the
    /// captioner says about each and how long it takes. Unscored but for
    /// saying something; the numbers in `MLXImageCaptioner`'s documentation
    /// come from here.
    func testCaptionsTheLibraryPictures() async throws {
        try XCTSkipUnless(
            Integration.runsCaptionTests,
            "set SEMANTIC_SEARCH_RUN_CAPTION_TESTS=1 to run the captioner")

        let captioner = ModelProfile.Captioning.captioner(
            model: Integration.captionModel, prompt: Integration.captionPrompt)
        let loadStarted = ContinuousClock.now
        try await captioner.prepare()
        let loaded = ContinuousClock.now - loadStarted
        for name in ["bramble-recipe.png", "oxford-timetable.png"] {
            let url = try Integration.library(name)
            // Once to warm the kernels, once timed.
            _ = try await captioner.caption(.fileURL(url))
            let started = ContinuousClock.now
            let caption = try await captioner.caption(.fileURL(url))
            let elapsed = ContinuousClock.now - started
            Integration.measure(
                "caption.library",
                [
                    "file": name,
                    "model": Integration.captionModel.identity,
                    "prompt": await captioner.configuration.prompt,
                    "load_ms": String(format: "%.0f", Integration.milliseconds(loaded)),
                    "caption_ms": String(format: "%.0f", Integration.milliseconds(elapsed)),
                    "caption": caption,
                    "peak_mb": String(format: "%.0f", Integration.peakFootprintMegabytes()),
                ])
            XCTAssertFalse(caption.isEmpty, name)
        }
        await captioner.release()
    }
}
