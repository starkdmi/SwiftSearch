#!/usr/bin/env python3
"""The tensor the reference's Pillow image processor gives the vision tower.

    python image-tensors.py --model <google/embeddinggemma-2 directory> picture.png ...

Loads no weights: only `processor_config.json` and transformers' Pillow image
processor (`Gemma4ImageProcessorPil`), on pictures read as `load_image` reads
them. Prints each picture's height and width and the SHA-256 of its float32
values, row-major with three to a pixel, which `EmbeddingGemmaImageTensorTests`
holds the MLX provider's `imageValues` to. With `--against` it also says how
far the torchvision processor, which transformers picks when torchvision is
installed, is from that.

The Pillow processor is the one the Swift providers reproduce: its resize is
`Image.resize`, defined to the bit. torchvision's is PyTorch's antialiased
interpolation, a level or two of 255 away on a small share of the values.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import PIL
import transformers
from transformers.image_utils import load_image


def processor(model, backend):
    config = json.loads((Path(model) / "processor_config.json").read_text())
    arguments = dict(config.get("image_processor", config))
    arguments.pop("image_processor_type", None)
    if backend == "pil":
        from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil

        return Gemma4ImageProcessorPil(**arguments)
    from transformers.models.gemma4.image_processing_gemma4 import Gemma4ImageProcessor

    return Gemma4ImageProcessor(**arguments)


def tensor(image_processor, path):
    """`[H, W, 3]` float32: the patches the processor returns, put back in place."""
    image = load_image(str(path))
    out = image_processor(images=[image], return_tensors="np")
    patches = np.asarray(out["pixel_values"])[0]
    positions = np.asarray(out["image_position_ids"])[0]
    real = positions[:, 0] >= 0
    patches, positions = patches[real], positions[real]
    size = image_processor.patch_size
    width = (positions[:, 0].max() + 1) * size
    height = (positions[:, 1].max() + 1) * size
    pixels = np.zeros((height, width, 3), dtype=np.float32)
    for patch, (x, y) in zip(patches, positions):
        pixels[y * size : (y + 1) * size, x * size : (x + 1) * size] = patch.reshape(size, size, 3)
    return pixels


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--against", action="store_true", help="compare with torchvision's")
    parser.add_argument("pictures", nargs="+", type=Path)
    arguments = parser.parse_args()

    print(f"transformers {transformers.__version__}, Pillow {PIL.__version__}")
    pil = processor(arguments.model, "pil")
    fast = processor(arguments.model, "torchvision") if arguments.against else None
    for path in arguments.pictures:
        values = tensor(pil, path)
        digest = hashlib.sha256(values.astype("<f4").tobytes()).hexdigest()
        print(f"{path.name}: {values.shape[0]} x {values.shape[1]} {digest}")
        if fast is not None:
            other = tensor(fast, path)
            difference = np.abs(values - other) * 255
            print(
                f"  torchvision: {(difference > 0.5).mean() * 100:.2f}% of values differ, "
                f"largest {difference.max():.0f} of 255"
            )


if __name__ == "__main__":
    main()
