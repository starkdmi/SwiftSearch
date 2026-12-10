import Foundation
import SemanticSearch
import XCTest

@testable import SemanticSearchMLX

/// The instruction Qwen3-VL-Embedding is prompted with, as its own script
/// (`scripts/qwen3_vl_embedding.py`, `format_model_input`) writes it: stripped,
/// and ended with a period unless its last character is Unicode punctuation.
///
/// Loads no weights and runs with every model gate off.
final class QwenVLInstructionTests: XCTestCase {

    func testAnInstructionIsEndedAsTheReferenceEndsIt() {
        let cases: [(given: String, embedded: String)] = [
            ("Find the product in this photo", "Find the product in this photo."),
            // Already ended, by any punctuation Unicode knows: left alone.
            ("Represent the user's input.", "Represent the user's input."),
            ("Which picture answers this question?", "Which picture answers this question?"),
            ("Retrieve images (or frames)", "Retrieve images (or frames)"),
            ("関連する画像を探す。", "関連する画像を探す。"),
            ("Find the quoted «phrase»", "Find the quoted «phrase»"),
            // Letters, digits and symbols are not punctuation.
            ("関連する画像を探す", "関連する画像を探す."),
            ("Pages from chapter 12", "Pages from chapter 12."),
            ("Anything priced in $", "Anything priced in $."),
            // Stripped first, as `str.strip()` strips it.
            ("  Find the receipt \n", "Find the receipt."),
            ("Find the receipt.\n", "Find the receipt."),
            ("", ""),
            (" \n ", ""),
        ]
        for (given, embedded) in cases {
            XCTAssertEqual(MLXEmbeddingProvider.punctuated(given), embedded, "\"\(given)\"")
        }
    }

    /// A document instruction is part of the space. The descriptor names it
    /// as it is embedded, so two spellings that embed alike are one space,
    /// and an index made before the period was appended is not mistaken for
    /// one made after.
    func testTheSpaceIsNamedByTheInstructionAsEmbedded() async {
        func descriptor(_ instruction: String?, multimodal: Bool) async
            -> EmbeddingSpaceDescriptor
        {
            await MLXEmbeddingProvider(
                configuration: MLXEmbeddingProvider.Configuration(
                    model: "example/Qwen3-VL-Embedding", documentInstruction: instruction,
                    dimensions: 2048, multimodal: multimodal)
            ).descriptor
        }

        let bare = await descriptor("Describe the picture", multimodal: true)
        let ended = await descriptor("Describe the picture.", multimodal: true)
        XCTAssertEqual(bare.documentInstruction, "Describe the picture.")
        XCTAssertEqual(bare.fingerprint, ended.fingerprint)

        // No instruction is still none: the default configuration's space
        // keeps its name.
        let none = await descriptor(nil, multimodal: true)
        XCTAssertNil(none.documentInstruction)
        XCTAssertNotEqual(none.fingerprint, ended.fingerprint)

        // Qwen3-Embedding's text prompt takes the instruction as written.
        let text = await descriptor("Describe the picture", multimodal: false)
        XCTAssertEqual(text.documentInstruction, "Describe the picture")
    }
}
