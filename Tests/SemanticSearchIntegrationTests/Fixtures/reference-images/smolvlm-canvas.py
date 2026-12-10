#!/usr/bin/env python3
"""The canvas SmolVLM's reference image processor cuts into tiles.

    python smolvlm-canvas.py --model <SmolVLM2 checkpoint directory> picture.png noise:2600x1463:7

Loads no weights: only `preprocessor_config.json` and transformers' Pillow
image processor (`SmolVLMImageProcessorPil`), on pictures read as `load_image`
reads them, or on generated ones: `noise:<width>x<height>:<seed>` is the high
byte of each state of the linear congruential generator the Swift tests use.
Runs the two resizes the processor runs before it splits an image
— `resize` to the longest edge, then `resize_for_vision_encoder` up to whole
tiles — and prints the two sizes and the SHA-256 of the canvas's RGB bytes,
which `CaptionIntegrationTests.testTilingCanvasIsTheReferenceProcessors` holds
`MLXImageCaptioner.onCanvas` to.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import PIL
import transformers
from transformers.image_utils import PILImageResampling, SizeDict, load_image
from transformers.models.smolvlm.image_processing_pil_smolvlm import SmolVLMImageProcessorPil


def picture(name):
    """`[3, H, W]`, channels first, as the Pillow backend holds an image."""
    if not name.startswith("noise:"):
        return np.asarray(load_image(name)).transpose(2, 0, 1)
    size, seed = name.removeprefix("noise:").split(":")
    width, height = (int(side) for side in size.split("x"))
    # state = state * 1664525 + 1013904223 mod 2^32, its high byte kept.
    states = np.empty(width * height * 3, dtype=np.uint32)
    state = int(seed)
    for index in range(states.size):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        states[index] = state
    return (states >> 24).astype(np.uint8).reshape(height, width, 3).transpose(2, 0, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("pictures", nargs="+")
    arguments = parser.parse_args()

    config = json.loads((Path(arguments.model) / "preprocessor_config.json").read_text())
    longest_edge = config["size"]["longest_edge"]
    tile = config["max_image_size"]["longest_edge"]
    resample = PILImageResampling(config["resample"])
    processor = SmolVLMImageProcessorPil()
    print(
        f"transformers {transformers.__version__}, Pillow {PIL.__version__}; "
        f"longest edge {longest_edge}, tile {tile}, resample {resample.name}"
    )
    for name in arguments.pictures:
        image = picture(name)
        fitted = processor.resize(image, size=SizeDict(longest_edge=longest_edge), resample=resample)
        canvas = processor.resize_for_vision_encoder(fitted, tile, resample=resample)
        digest = hashlib.sha256(np.ascontiguousarray(canvas.transpose(1, 2, 0)).tobytes()).hexdigest()
        print(
            f"{Path(name).name}: {image.shape[2]}x{image.shape[1]} fitted {fitted.shape[2]}x{fitted.shape[1]} "
            f"canvas {canvas.shape[2]}x{canvas.shape[1]} {digest}"
        )


if __name__ == "__main__":
    main()
