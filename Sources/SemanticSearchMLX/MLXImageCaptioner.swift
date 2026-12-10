import CoreImage
import Foundation
import MLXLMCommon
import MLXVLM
import SemanticSearch
import SemanticSearchApple

@preconcurrency import MLX

/// Captions images with an MLX vision-language model.
///
/// The default is SmolVLM2-500M with a short caption prompt, greedy decoding
/// and the whole picture on its tiling canvas. ``lfm25VL450M`` is the faster,
/// lighter alternative, under a licence with a revenue limit. Any VLM the MLX runtime
/// loads can be swapped in through ``Configuration/model`` and
/// ``Configuration/prompt``; both are part of the fingerprint, so changing
/// either re-captions on the next ingest.
public actor MLXImageCaptioner: ImageCaptioner {

    public struct Configuration: Sendable, Hashable {
        public var model: ModelReference
        /// The model's own (``defaultPrompt(for:)``) until one is set, so
        /// changing ``model`` changes it too.
        public var prompt: String {
            get { chosenPrompt ?? Self.defaultPrompt(for: model) }
            set { chosenPrompt = newValue }
        }
        private var chosenPrompt: String?
        public var maximumTokens: Int
        /// Longest side the image is reduced to before the model sees it.
        /// LFM2-VL's processor resizes what it gets to 64–256 tokens, or cuts
        /// an image over 2 × 512² pixels (~724²) into 512-pixel tiles and a
        /// thumbnail, so this bounds how many tiles a picture costs. SmolVLM's
        /// scales every image onto its full tiling canvas (2048 pixels,
        /// 512-pixel tiles) however small it is: reducing one first buys no
        /// tiles and loses their detail, so a model with a tiling canvas is
        /// given the image whole and this does not apply to it.
        public var maximumDimension: Int
        /// Language the model writes in. SmolVLM2 and LFM2.5-VL answer in
        /// English.
        public var language: String?
        public var runtime: MLXRuntime.Configuration

        /// One sentence for LFM2-VL checkpoints, SmolVLM2's caption prompt
        /// for every other model. Asked SmolVLM2's prompt, LFM2.5-VL answers
        /// in a few generic words; its own "Describe this image." writes a
        /// paragraph, several times the tokens and the time. Any other model
        /// keeps the prompt it had before there was a choice, and with it the
        /// fingerprint its captions were indexed under. Known by name: an
        /// LFM2-VL conversion in a directory not named for it needs `prompt`.
        public static func defaultPrompt(for model: ModelReference) -> String {
            isLFM2VL(model)
                ? "Describe this image in one sentence." : "Provide a caption for an image."
        }

        static func isLFM2VL(_ model: ModelReference) -> Bool {
            model.identity.lowercased().contains("lfm2")
        }

        static func isSmolVLM(_ model: ModelReference) -> Bool {
            model.identity.lowercased().contains("smolvlm")
        }

        /// `prompt` defaults to the model's own (``defaultPrompt(for:)``).
        public init(
            model: ModelReference = MLXImageCaptioner.defaultModel,
            prompt: String? = nil,
            maximumTokens: Int = 128,
            maximumDimension: Int = 1_024,
            language: String? = "en",
            runtime: MLXRuntime.Configuration = .fromEnvironment()
        ) {
            self.model = model
            self.chosenPrompt = prompt
            self.maximumTokens = max(1, maximumTokens)
            self.maximumDimension = max(64, maximumDimension)
            self.language = language
            self.runtime = runtime
        }
    }

    /// SmolVLM2-500M, 8-bit: ~0.75 s to load, ~1.4 s and ~14 tokens per
    /// caption on an M1 Pro. Apache-2.0.
    public static let smolVLM2: ModelReference =
        "starkdmi/SmolVLM2-500M-Video-Instruct-mlx-8bit@2e8ce1273bb560451061cf3e33e0361b6132521c"

    /// LiquidAI's 8-bit MLX conversion of LFM2.5-VL-450M, 536 MB. A picture
    /// LFM2-VL takes as one crop is captioned in about a fifth of SmolVLM2's
    /// time with half the memory: the first caption after loading in
    /// 0.3–0.4 s against 2.2–2.5 s, 1.1 GB against 2.2 GB at peak, for
    /// `CaptionIntegrationTests`' 640×640 picture on an M1 Pro (Debug).
    /// Larger ones are cut into tiles: a letter-size page went in as six
    /// tiles and a thumbnail, took 1.2–1.4 s against SmolVLM2's 2.1–2.3 s,
    /// and peaked at 2.5 GB — reading more of the page (a recipe's source
    /// and year, which SmolVLM2 left out). The tile-aware resize keeps a 16:9
    /// keyframe in one crop: at 896×504 it is under the size LFM2-VL tiles
    /// at, where at 1024×576 it went in as two tiles and a thumbnail, three
    /// times the image tokens for much the same caption.
    ///
    /// Its licence, the LFM Open License v1.0, allows commercial use only
    /// to a company under US$10 million in annual revenue; read it before
    /// shipping this model.
    public static let lfm25VL450M: ModelReference =
        "LiquidAI/LFM2.5-VL-450M-MLX-8bit@0ba813614426da55e118ee06cf5876519deb8095"

    /// ``smolVLM2``, whose licence puts no limit on who ships it.
    public static let defaultModel: ModelReference = smolVLM2

    public let configuration: Configuration
    private var container: ModelContainer?
    private var tilingCanvas: TilingCanvas?
    private let context = CIContext()

    public init(configuration: Configuration = Configuration()) {
        self.configuration = configuration
    }

    public var identifier: String { configuration.model.identity }

    public var configurationFingerprint: String {
        StableHash.of { hasher in
            hasher.append("mlx.caption.v1")
            hasher.append(configuration.model.identity)
            hasher.append(configuration.prompt)
            hasher.append(configuration.maximumTokens)
            hasher.append(configuration.maximumDimension)
            hasher.append("greedy")
            // SmolVLM's captions were of an image reduced before it was put
            // on the canvas; they are of the image itself now. Appended for
            // it alone, so the others' fingerprints stay as they were. By
            // the name, as the prompt is chosen: the canvas is only known
            // once the model's files are, and a fingerprint cannot wait for
            // them.
            if Configuration.isSmolVLM(configuration.model) {
                hasher.append("canvas.full-size")
            }
        }
    }

    public var language: String? { configuration.language }

    public var isPrepared: Bool { container != nil }

    public func prepare() async throws {
        guard container == nil else { return }
        MLXRuntime.apply(configuration.runtime)
        do {
            let downloader = MLXRuntime.downloader(configuration.runtime, for: .languageModel)
            let directory = try await resolve(
                configuration: configuration.model.runtimeConfiguration,
                from: downloader, useLatest: false, progressHandler: { _ in }
            ).modelDirectory
            var modelConfiguration = ModelConfiguration(directory: directory)
            if Self.modelType(in: directory) == "smolvlm" {
                // SmolVLM2's processor renders the prompt with Qwen2-VL's
                // message layout, text before the image; the model was trained
                // with the image first.
                modelConfiguration.messageGenerator = MediaFirstMessageGenerator()
            }
            let container = try await VLMModelFactory.shared.loadContainer(
                from: downloader, using: MLXRuntime.tokenizerLoader,
                configuration: modelConfiguration)
            tilingCanvas = Self.tilingCanvas(in: directory)
            self.container = container
        } catch {
            throw SemanticSearchError.modelUnavailable(
                configuration.model.identity, underlying: error)
        }
    }

    public func release() async {
        container = nil
        MLXRuntime.releaseCache()
    }

    public func caption(_ image: ImagePayload) async throws -> String {
        guard let container else {
            throw SemanticSearchError.providerNotPrepared(configuration.model.identity)
        }
        let prepared: CIImage
        if let tilingCanvas {
            let canvas = Self.onCanvas(try ReferenceImage.pixels(image), tilingCanvas)
            prepared = CIImage(cgImage: try canvas.cgImage())
        } else {
            prepared = try preparedImage(image)
        }
        let input = UserInput(chat: [.user(configuration.prompt, images: [.ciImage(prepared)])])
        let box = UncheckedBox(input)
        let lmInput = try await container.prepare(input: box.take())
        let stream = try await container.generate(
            input: lmInput,
            parameters: GenerateParameters(
                maxTokens: configuration.maximumTokens, temperature: 0))
        var text = ""
        for await generation in stream {
            if let chunk = generation.chunk { text += chunk }
        }
        return text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Image

    private func preparedImage(_ payload: ImagePayload) throws -> CIImage {
        let image: CIImage?
        switch payload {
        case .fileURL(let url):
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw SemanticSearchError.mediaUnavailable(url: url, itemID: nil)
            }
            image = CIImage(contentsOf: url, options: [.applyOrientationProperty: true])
        case .encoded(let data, _):
            image = CIImage(data: data, options: [.applyOrientationProperty: true])
        }
        guard let image else {
            throw SemanticSearchError.unsupportedContent(
                itemID: "image", detail: "image bytes could not be decoded")
        }
        let extent = image.extent.integral
        let origin = image.transformed(
            by: CGAffineTransform(translationX: -extent.minX, y: -extent.minY))
        guard
            let size = Self.preferredSize(
                width: Int(extent.width), height: Int(extent.height),
                maximumLongSide: configuration.maximumDimension)
        else { return origin }
        let scaled = origin.transformed(
            by: CGAffineTransform(
                scaleX: CGFloat(size.width) / extent.width,
                y: CGFloat(size.height) / extent.height))
        // Rendered once so the model's processor resamples a small bitmap
        // rather than re-running the filter graph on the full frame.
        guard
            let rendered = context.createCGImage(
                scaled, from: CGRect(x: 0, y: 0, width: size.width, height: size.height))
        else { return scaled }
        return CIImage(cgImage: rendered)
    }

    /// For a model that cuts 512-pixel tiles by the image's size: aim the long
    /// side at `maximumLongSide`, but if that leaves the short side just over
    /// one tile (512…640) shrink until it is one tile — the extra row of tiles
    /// costs as much as the first and sees a sliver. Never upscales; the long
    /// side lands on a 32-pixel grid. `nil` when the image is already small
    /// enough.
    static func preferredSize(
        width: Int, height: Int, maximumLongSide: Int = 1_024, tile: Int = 512,
        alignment: Int = 32
    ) -> (width: Int, height: Int)? {
        guard width > 0, height > 0 else { return nil }
        let longSide = Double(max(width, height))
        let shortSide = Double(min(width, height))
        let target = Double(maximumLongSide)
        let shortAtTarget = target * shortSide / longSide

        let desiredLong: Double
        if shortAtTarget > Double(tile), shortAtTarget < Double(tile) * 1.25 {
            desiredLong = Double(tile) * longSide / shortSide
        } else {
            desiredLong = target
        }
        let clamped = min(longSide, desiredLong)
        guard clamped < longSide * 0.999 else { return nil }

        let rounded = max(1, Int((clamped + 1e-6).rounded(.down)))
        let aligned = rounded - rounded % alignment
        let targetLong = min(Int(longSide), aligned > 0 ? aligned : rounded)
        guard targetLong < Int(longSide) else { return nil }
        let scaledShort = max(1, Int((shortSide * Double(targetLong) / longSide + 1e-6).rounded(.down)))
        return width >= height ? (targetLong, scaledShort) : (scaledShort, targetLong)
    }

    // MARK: - Tiling canvas

    /// The canvas an Idefics3-style processor (SmolVLM) cuts into tiles: the
    /// long side resized to `size.longest_edge`, both sides rounded up to a
    /// whole tile of `max_image_size.longest_edge`.
    struct TilingCanvas: Sendable, Equatable {
        var longestEdge: Int
        var tile: Int
    }

    static func modelType(in directory: URL) -> String? {
        struct Config: Decodable { let model_type: String? }
        return (try? Data(contentsOf: directory.appendingPathComponent("config.json")))
            .flatMap { try? JSONDecoder().decode(Config.self, from: $0).model_type }
    }

    /// Read from the model's `preprocessor_config.json`; `nil` for a model
    /// that does not split images.
    static func tilingCanvas(in directory: URL) -> TilingCanvas? {
        struct Edge: Decodable { let longest_edge: Int }
        struct Preprocessor: Decodable {
            let do_image_splitting: Bool?
            let size: Edge?
            let max_image_size: Edge?
        }
        guard
            let data = try? Data(
                contentsOf: directory.appendingPathComponent("preprocessor_config.json")),
            let preprocessor = try? JSONDecoder().decode(Preprocessor.self, from: data),
            preprocessor.do_image_splitting == true,
            let longest = preprocessor.size?.longest_edge,
            let tile = preprocessor.max_image_size?.longest_edge,
            longest > 0, tile > 0
        else { return nil }
        return TilingCanvas(longestEdge: longest, tile: tile)
    }

    /// The two sizes transformers' Idefics3 image processor resizes an image
    /// to before it cuts tiles: `fitted`, its long side at the canvas's
    /// longest edge (`resize`), then `canvas`, both sides up to whole tiles
    /// (`resize_for_vision_encoder`).
    ///
    /// Its arithmetic, step for step: the short side is truncated, not
    /// rounded, and made even, and the canvas is sized from the fitted
    /// image's aspect ratio, not the original's. A 5000×2501 picture is
    /// fitted to 2048×1024 and stays two tiles high, where the original's
    /// ratio asks for 1024.4 pixels and a third row.
    static func canvasSizes(width: Int, height: Int, _ canvas: TilingCanvas) -> (
        fitted: (width: Int, height: Int), canvas: (width: Int, height: Int)
    ) {
        // `_resize_output_size_rescale_to_max_len`.
        var fitted = (width: width, height: height)
        let aspectRatio = Double(width) / Double(height)
        if width >= height {
            fitted.width = canvas.longestEdge
            fitted.height = Int(Double(fitted.width) / aspectRatio)
            if fitted.height % 2 != 0 { fitted.height += 1 }
        } else {
            fitted.height = canvas.longestEdge
            fitted.width = Int(Double(fitted.height) * aspectRatio)
            if fitted.width % 2 != 0 { fitted.width += 1 }
        }
        fitted = (max(fitted.width, 1), max(fitted.height, 1))

        // `_resize_output_size_scale_below_upper_bound`: nothing past 4096,
        // whatever the configuration asks for.
        let upperBound = 4_096
        let fittedRatio = Double(fitted.width) / Double(fitted.height)
        if fitted.width >= fitted.height, fitted.width > upperBound {
            fitted = (upperBound, max(Int(Double(upperBound) / fittedRatio), 1))
        } else if fitted.height > fitted.width, fitted.height > upperBound {
            fitted = (max(Int(Double(upperBound) * fittedRatio), 1), upperBound)
        }

        // `resize_for_vision_encoder`.
        func wholeTiles(_ side: Int) -> Int {
            max((side + canvas.tile - 1) / canvas.tile, 1) * canvas.tile
        }
        let ratio = Double(fitted.width) / Double(fitted.height)
        var whole = fitted
        if fitted.width >= fitted.height {
            whole.width = wholeTiles(fitted.width)
            whole.height = wholeTiles(Int(Double(whole.width) / ratio))
        } else {
            whole.height = wholeTiles(fitted.height)
            whole.width = wholeTiles(Int(Double(whole.height) * ratio))
        }
        return (fitted, whole)
    }

    /// The image on the canvas, as the reference processor puts it there:
    /// two Lanczos resizes of the whole picture, each Pillow's.
    ///
    /// Hugging Face's processor scales every image to the canvas, smaller
    /// ones included, and so did mlx-swift-lm until 3.x stopped enlarging
    /// small ones (its #208): a 16:9 keyframe then goes in as 4 tiles
    /// instead of 12 and is captioned in half the time — and worse:
    /// searching paraphrases of what a frame shows found it measurably less
    /// often. Handed an image that is already the canvas, 3.x resamples it
    /// at scale 1 and cuts the reference's tiles.
    ///
    /// The whole picture, not one reduced to 1,024 pixels first, as it was:
    /// that put a 4,032-pixel photograph on the canvas from a quarter of
    /// its pixels a side, and a 1,024×576 frame from 896×504. And Pillow's
    /// resampler in the reference's two steps, not one pass of Core Image's
    /// Lanczos: the canvas is the reference's, byte for byte
    /// (`testTilingCanvasIsTheReferenceProcessors`).
    static func onCanvas(_ pixels: ReferenceImage.Pixels, _ canvas: TilingCanvas)
        -> ReferenceImage.Pixels
    {
        guard pixels.width > 0, pixels.height > 0 else { return pixels }
        let sizes = canvasSizes(width: pixels.width, height: pixels.height, canvas)
        return
            pixels
            .resized(width: sizes.fitted.width, height: sizes.fitted.height, filter: .lanczos)
            .resized(width: sizes.canvas.width, height: sizes.canvas.height, filter: .lanczos)
    }
}

/// The user's images and videos before their text, as SmolVLM2 was trained.
struct MediaFirstMessageGenerator: MessageGenerator {
    func generate(message: Chat.Message) -> MLXLMCommon.Message {
        var content: [MLXLMCommon.Message] = []
        if message.role == .user {
            content += message.images.map { _ in ["type": "image"] }
            content += message.videos.map { _ in ["type": "video"] }
            content += [["type": "text", "text": message.content]]
        } else {
            content += [["type": "text", "text": message.content]]
            content += message.images.map { _ in ["type": "image"] }
            content += message.videos.map { _ in ["type": "video"] }
        }
        return ["role": message.role.rawValue, "content": content]
    }
}
