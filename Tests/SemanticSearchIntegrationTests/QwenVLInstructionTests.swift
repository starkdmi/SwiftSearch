import Foundation
import SemanticSearch
import XCTest

@testable import SemanticSearchMLX

/// The instruction Qwen3-VL-Embedding is prompted with, as its own script
/// (`scripts/qwen3_vl_embedding.py`, `format_model_input`) writes it: stripped,
/// ended with a period unless its last character is Unicode punctuation, and
/// the default when nothing is left.
///
/// Loads no weights and runs with every model gate off.
final class QwenVLInstructionTests: XCTestCase {

    private func descriptor(_ instruction: String?, multimodal: Bool = true) async
        -> EmbeddingSpaceDescriptor
    {
        await MLXEmbeddingProvider(
            configuration: MLXEmbeddingProvider.Configuration(
                model: "example/Qwen3-VL-Embedding", documentInstruction: instruction,
                dimensions: 2048, multimodal: multimodal)
        ).descriptor
    }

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

    /// `instruction or self.default_instruction`: none, and one that strips
    /// to nothing, are the default prompt.
    func testNoInstructionIsTheDefaultPrompt() {
        let standard = MLXEmbeddingProvider.qwen3VLDefaultInstruction
        XCTAssertEqual(MLXEmbeddingProvider.systemPrompt(for: nil), standard)
        XCTAssertEqual(MLXEmbeddingProvider.systemPrompt(for: ""), standard)
        XCTAssertEqual(MLXEmbeddingProvider.systemPrompt(for: " \n "), standard)
        XCTAssertEqual(
            MLXEmbeddingProvider.systemPrompt(for: "Find the receipt"), "Find the receipt.")
    }

    /// A document instruction is part of the space. The descriptor names it
    /// as it is embedded, so two spellings that embed alike are one space.
    func testTheSpaceIsNamedByTheInstructionAsEmbedded() async {
        let bare = await descriptor("Describe the picture")
        let ended = await descriptor("Describe the picture.")
        XCTAssertEqual(bare.documentInstruction, "Describe the picture.")
        XCTAssertEqual(bare.fingerprint, ended.fingerprint)

        let blank = await descriptor("")
        let spaces = await descriptor("  \n")
        let defaultPrompt = MLXEmbeddingProvider.qwen3VLDefaultInstruction
        let standard = await descriptor(defaultPrompt)
        XCTAssertEqual(blank.documentInstruction, defaultPrompt)
        XCTAssertEqual(blank.fingerprint, standard.fingerprint)
        XCTAssertEqual(spaces.fingerprint, standard.fingerprint)

        // Qwen3-Embedding's text prompt takes the instruction as written.
        let text = await descriptor("Describe the picture", multimodal: false)
        XCTAssertEqual(text.documentInstruction, "Describe the picture")
    }

    /// An index is opened when its space's fingerprint is the provider's.
    /// Until the instruction was formatted as the reference formats it, the
    /// descriptor recorded it as configured, so that is the fingerprint an
    /// existing index has. Where the system prompt is what it was, the
    /// fingerprint has to be too, or every vector is embedded again for
    /// nothing; where it is not, the fingerprint has to differ, or the index
    /// is opened and filled with vectors made under another prompt.
    func testAnEarlierIndexIsOpenedOnlyIfItsPromptIsUnchanged() async {
        // (as configured, whether the system prompt embedded under is the same)
        let cases: [(instruction: String?, promptUnchanged: Bool)] = [
            // None: the default prompt, then and now.
            (nil, true),
            // Already ended in punctuation: embedded as written, then and now.
            ("Describe the picture.", true),
            ("Represent the user's input.", true),
            // Embedded as written then, with a period now.
            ("Describe the picture", false),
            // An empty system message then, the default prompt now.
            ("", false),
            ("  \n", false),
        ]
        for (instruction, promptUnchanged) in cases {
            let current = await descriptor(instruction)
            var earlier = current
            earlier.documentInstruction = instruction
            XCTAssertEqual(
                current.fingerprint == earlier.fingerprint, promptUnchanged,
                "\(instruction.map { "\"\($0)\"" } ?? "no instruction")")
        }
    }
}
