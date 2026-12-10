#!/usr/bin/env python3
"""Fixtures that hold the Swift image decode and resize to Pillow.

    python make-fixtures.py            # check the files here against this Pillow
    python make-fixtures.py --write    # write the files and manifest.json again

`ReferenceImageTests` decodes each file with `ReferenceImage.pixels` and resizes
generated pixels with `Pixels.resized`, and compares SHA-256 with what Pillow
gave here: `ImageOps.exif_transpose(Image.open(f)).convert("RGB").tobytes()` for
a file, `Image.resize(size, filter).tobytes()` for a resize.

The manifest was written with Pillow 13.0.0 (libjpeg-turbo 3.2.0) on macOS
arm64. Without `--write` nothing is written: the committed files are decoded
and the resizes run with whatever Pillow is installed, and every difference
from the manifest is listed. Pillow before 13.0.0 differs on the resizes
marked `vertical_first`, whose passes it runs in the other order, and on
nothing else; libjpeg-turbo 3.1.0 and 3.1.4.1 decode every file alike.

`--write` needs `cjpeg` (libjpeg-turbo) for what Pillow cannot encode: 4:4:0
and 4:1:1 subsampling, one component a scan, 16-bit quantisation tables. An
encoder of another version may write other bytes; the manifest then records
what Pillow decodes from those.

Everything is generated: gradients, flat saturated blocks, a disc and noise
from a linear congruential generator, the same generator the Swift tests use
for the resize inputs.
"""

import argparse
import hashlib
import io
import json
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

from PIL import Image, ImageOps, features
import PIL

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"


# MARK: generated pixels


def lcg(state):
    return (state * 1664525 + 1013904223) & 0xFFFFFFFF


def noise(count, seed):
    """`count` bytes: the high byte of each state. `noise` in ReferenceImageTests."""
    out = bytearray(count)
    state = seed
    for i in range(count):
        state = lcg(state)
        out[i] = state >> 24
    return bytes(out)


def picture(width, height):
    """An RGB picture with what a decoder can get wrong: smooth ramps, saturated
    blocks whose chroma changes every few pixels, an edge at every angle, noise."""
    out = bytearray(width * height * 3)
    state = 2026
    radius = max(min(width, height) // 4, 1)
    for y in range(height):
        for x in range(width):
            r = x * 255 // max(width - 1, 1)
            g = y * 255 // max(height - 1, 1)
            b = (x + y) * 255 // max(width + height - 2, 1)
            if x * 2 >= width and y * 2 < height:
                r, g, b = ((255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0))[
                    (x // 5 + y // 3) % 4
                ]
            if (x - width // 3) ** 2 + (y - 2 * height // 3) ** 2 < radius**2:
                r, g, b = 255 - r, 40, 255 - b
            if x * 2 >= width and y * 2 >= height:
                state = lcg(state)
                offset = (state >> 24) // 4 - 32
                r, g, b = (min(255, max(0, c + offset)) for c in (r, g, b))
            at = (y * width + x) * 3
            out[at : at + 3] = bytes((r, g, b))
    return Image.frombytes("RGB", (width, height), bytes(out))


# MARK: files


def pillow_jpeg(image, **options):
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", **options)
    return buffer.getvalue()


def cjpeg(image, *arguments):
    ppm = io.BytesIO()
    image.save(ppm, "PPM")
    return subprocess.run(
        ["cjpeg", *arguments], input=ppm.getvalue(), capture_output=True, check=True
    ).stdout


def oriented(image, orientation):
    exif = Image.Exif()
    exif[0x0112] = orientation
    return pillow_jpeg(image, quality=90, subsampling=2, exif=exif)


def png(image, **options):
    buffer = io.BytesIO()
    image.save(buffer, "PNG", **options)
    return buffer.getvalue()


def with_chunks(data, *chunks):
    """`data`, a PNG, with `chunks` after its IHDR."""
    end = 8 + 8 + 13 + 4
    extra = b"".join(
        struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
        for kind, body in chunks
    )
    return data[:end] + extra + data[end:]


def files():
    """name -> (bytes, whether SequentialJPEG decodes it)."""
    scans = HERE / ".scans"
    scans.write_text("0: 0 63 0 0;\n1: 0 63 0 0;\n2: 0 63 0 0;\n")
    try:
        one_component_a_scan = cjpeg(
            picture(45, 38), "-quality", "85", "-sample", "2x2", "-scans", str(scans)
        )
    finally:
        scans.unlink()

    rgba = picture(40, 30).convert("RGBA")
    # Alpha from opaque to none across the picture: the colours under it stay.
    rgba.putalpha(Image.frombytes("L", (40, 30), bytes(x * 255 // 39 for _ in range(30) for x in range(40))))
    gray = picture(40, 30).convert("L")
    gray_alpha = gray.convert("LA")
    gray_alpha.putalpha(rgba.getchannel("A"))
    # Wide primaries and a gamma of 1.8 and no profile: ImageIO builds a colour
    # space from the chunks, Pillow ignores them.
    wide = with_chunks(
        png(picture(40, 30)),
        (b"gAMA", struct.pack(">I", 55556)),
        (b"cHRM", struct.pack(">8I", 31270, 32900, 68000, 32000, 26500, 69000, 15000, 6000)),
    )

    out = {
        "ycc444-q90-64x48.jpg": (pillow_jpeg(picture(64, 48), quality=90, subsampling=0), True),
        "ycc422-q85-61x47.jpg": (pillow_jpeg(picture(61, 47), quality=85, subsampling=1), True),
        "ycc420-q75-61x47.jpg": (pillow_jpeg(picture(61, 47), quality=75, subsampling=2), True),
        "ycc420-q30-97x33.jpg": (pillow_jpeg(picture(97, 33), quality=30, subsampling=2), True),
        "ycc420-q95-optimized-48x48.jpg": (
            pillow_jpeg(picture(48, 48), quality=95, subsampling=2, optimize=True),
            True,
        ),
        "ycc420-restart-53x41.jpg": (
            pillow_jpeg(picture(53, 41), quality=80, subsampling=2, restart_marker_blocks=3),
            True,
        ),
        "ycc422-restart-rows-40x40.jpg": (
            pillow_jpeg(picture(40, 40), quality=80, subsampling=1, restart_marker_rows=1),
            True,
        ),
        # Eleven restart markers: they count RST0 to RST7 and start over.
        "ycc420-restart-each-64x48.jpg": (
            pillow_jpeg(picture(64, 48), quality=80, subsampling=2, restart_marker_blocks=1),
            True,
        ),
        "gray-q80-50x37.jpg": (pillow_jpeg(picture(50, 37).convert("L"), quality=80), True),
        "rgb-q90-33x29.jpg": (pillow_jpeg(picture(33, 29), quality=90, keep_rgb=True), True),
        "ycc420-7x5.jpg": (pillow_jpeg(picture(7, 5), quality=90, subsampling=2), True),
        "ycc420-3x3.jpg": (pillow_jpeg(picture(3, 3), quality=90, subsampling=2), True),
        "ycc422-5x1.jpg": (pillow_jpeg(picture(5, 1), quality=90, subsampling=1), True),
        "ycc444-1x1.jpg": (pillow_jpeg(picture(1, 1), quality=90, subsampling=0), True),
        "ycc440-q85-45x38.jpg": (cjpeg(picture(45, 38), "-quality", "85", "-sample", "1x2"), True),
        "ycc411-q85-45x38.jpg": (cjpeg(picture(45, 38), "-quality", "85", "-sample", "4x1"), True),
        "ycc420-scans-45x38.jpg": (one_component_a_scan, True),
        "ycc420-q5-16bit-tables-45x38.jpg": (cjpeg(picture(45, 38), "-quality", "5"), True),
        "ycc420-progressive-45x38.jpg": (
            pillow_jpeg(picture(45, 38), quality=85, subsampling=2, progressive=True),
            False,
        ),
        "rgba-40x30.png": (png(rgba), False),
        "gray-40x30.png": (png(gray), False),
        "gray-alpha-40x30.png": (png(gray_alpha), False),
        "palette-40x30.png": (png(picture(40, 30).quantize(64)), False),
        "wide-gamut-chunks-40x30.png": (wide, False),
    }
    for orientation in range(2, 9):
        out[f"orientation-{orientation}-24x16.jpg"] = (oriented(picture(24, 16), orientation), True)
    return out


# MARK: expectations


def decoded(data):
    image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return image.size, hashlib.sha256(image.tobytes()).hexdigest()


# (width, height) -> (width, height). Pillow 13 runs the vertical pass first when
# the height shrinks by more than twice as many pixels as the width.
RESIZES = [
    ((128, 96), (48, 48)),
    ((48, 48), (96, 144)),
    ((40, 100), (20, 100)),
    ((100, 40), (100, 20)),
    ((64, 64), (64, 64)),
    ((1, 1), (5, 7)),
    ((5, 7), (1, 1)),
    ((200, 3), (48, 3)),
    ((3, 200), (3, 48)),
    ((37, 53), (101, 29)),
    ((144, 256), (128, 128)),
    ((60, 600), (48, 480)),
    ((100, 140), (90, 120)),
    ((100, 141), (90, 120)),
    ((640, 360), (896, 504)),
    ((850, 1100), (672, 864)),
]
FILTERS = {"bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS}


def resizes():
    out = []
    for index, ((width, height), (to_width, to_height)) in enumerate(RESIZES):
        seed = 1000 + index
        image = Image.frombytes("RGB", (width, height), noise(width * height * 3, seed))
        for name, resample in FILTERS.items():
            resized = image.resize((to_width, to_height), resample)
            out.append(
                {
                    "width": width,
                    "height": height,
                    "seed": seed,
                    "to_width": to_width,
                    "to_height": to_height,
                    "filter": name,
                    "vertical_first": height - to_height > 0
                    and height - to_height > (width - to_width) * 2,
                    "sha256": hashlib.sha256(resized.tobytes()).hexdigest(),
                }
            )
    return out


def manifest(contents):
    entries = []
    for name, (data, sequential) in sorted(contents.items()):
        (width, height), digest = decoded(data)
        entries.append(
            {
                "file": name,
                "width": width,
                "height": height,
                "sequential": sequential,
                "sha256": digest,
            }
        )
    # One decoded file through each filter: a picture, not noise, at the size
    # an image processor would ask for.
    photo = Image.open(io.BytesIO(contents["ycc420-q75-61x47.jpg"][0])).convert("RGB")
    return {
        "pillow": PIL.__version__,
        "libjpeg_turbo": features.version("libjpeg_turbo"),
        "files": entries,
        "resizes": resizes(),
        "decoded_then_resized": [
            {
                "file": "ycc420-q75-61x47.jpg",
                "to_width": 48,
                "to_height": 32,
                "filter": name,
                "sha256": hashlib.sha256(photo.resize((48, 32), resample).tobytes()).hexdigest(),
            }
            for name, resample in FILTERS.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="write the files and the manifest")
    arguments = parser.parse_args()

    if arguments.write:
        if not shutil.which("cjpeg"):
            sys.exit("cjpeg (libjpeg-turbo) is needed to write the fixtures")
        contents = files()
        for stale in list(HERE.glob("*.jpg")) + list(HERE.glob("*.png")):
            stale.unlink()
        for name, (data, _) in contents.items():
            (HERE / name).write_bytes(data)
        MANIFEST.write_text(json.dumps(manifest(contents), indent=2) + "\n")
        print(f"wrote {len(contents)} files, {sum(len(d) for d, _ in contents.values())} bytes")
        return

    recorded = json.loads(MANIFEST.read_text())
    contents = {
        entry["file"]: ((HERE / entry["file"]).read_bytes(), entry["sequential"])
        for entry in recorded["files"]
    }
    current = manifest(contents)
    print(
        f"manifest: Pillow {recorded['pillow']}, libjpeg-turbo {recorded['libjpeg_turbo']}; "
        f"here: Pillow {current['pillow']}, libjpeg-turbo {current['libjpeg_turbo']}"
    )
    differences = 0
    for key in ("files", "resizes", "decoded_then_resized"):
        for was, now in zip(recorded[key], current[key], strict=True):
            if was != now:
                differences += 1
                print("differs:", {k: v for k, v in was.items() if k != "sha256"})
    print(f"{differences} differences")
    sys.exit(1 if differences else 0)


if __name__ == "__main__":
    main()
