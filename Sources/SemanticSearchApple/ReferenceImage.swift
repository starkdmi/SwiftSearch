import Accelerate
import CoreGraphics
import Foundation
import ImageIO
import SemanticSearch

/// Images decoded the way a model's reference pipeline reads them.
///
/// transformers' `load_image` opens a file with Pillow, turns it upright with
/// `ImageOps.exif_transpose` and calls `convert("RGB")`. Pillow ignores an
/// embedded colour profile, so the stored values are the pixels; and
/// `convert("RGB")` drops the alpha channel, it does not composite it, so a
/// transparent pixel keeps the colour it was stored with. ImageIO and
/// CoreGraphics do neither by default: drawing colour-matches a Display P3
/// photo to sRGB and premultiplies or flattens alpha, and a decoded `CGImage`
/// is not turned by its orientation at all. Each of those moves every pixel
/// the model sees, so this does what Pillow does instead: upright, opaque
/// pixels whose values are the file's own.
///
/// A sequential JPEG is decoded by ``SequentialJPEG``, whose arithmetic is
/// libjpeg-turbo's, the decoder under Pillow: the values are the reference's,
/// byte for byte. Everything else — PNG, HEIC, TIFF, a progressive JPEG — is
/// decoded by ImageIO, which for a lossless format returns the stored values.
///
/// The image is decoded at full size. ImageIO's thumbnail path would bound the
/// memory, but it resamples, and the reference resizes once, from the full
/// image; a second filter in front of it is a different picture. The copies
/// are what is bounded instead: one of a 48 MP photo is 146 MB, and a copy per
/// step (packing rows, dropping alpha, turning) would hold three at once. Each
/// pixel goes from the decode straight to its upright place in the bytes that
/// are returned, so decoding holds two at most.
///
/// 16-bit images are where this parts from Pillow, on purpose. Pillow opens a
/// 16-bit gray PNG as `I;16`, and `convert("RGB")` clips every value above 255,
/// so the reference sees an almost white picture; of 16-bit colour it keeps
/// the high byte. vImage scales 16 bits to 8 instead: the picture itself for
/// gray, and colour that can be a level off the high byte. Such files do not
/// belong in a parity comparison.
package enum ReferenceImage {

    /// 8-bit RGB pixels, upright, row-major, three bytes a pixel: what
    /// Pillow's `Image.tobytes()` gives for mode `RGB`.
    package struct Pixels: Sendable, Equatable {
        package let width: Int
        package let height: Int
        /// `width * height * 3` bytes.
        package let rgb: Data

        package init(width: Int, height: Int, rgb: Data) {
            precondition(rgb.count == width * height * 3, "three bytes a pixel")
            self.width = width
            self.height = height
            self.rgb = rgb
        }
    }

    /// `payload` decoded, upright, its stored RGB values, alpha dropped.
    package static func pixels(_ payload: ImagePayload) throws -> Pixels {
        let data = try encodedData(payload)
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
            CGImageSourceGetCount(source) > 0
        else { throw undecodable(payload) }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any]
        let orientation = (properties?[kCGImagePropertyOrientation] as? NSNumber)?.intValue ?? 1

        if SequentialJPEG.isJPEG(data), let decoded = SequentialJPEG.decode(data) {
            guard (2...8).contains(orientation) else {
                return Pixels(width: decoded.width, height: decoded.height, rgb: decoded.rgb)
            }
            return decoded.rgb.withUnsafeBytes { stored in
                upright(
                    stored, rowBytes: decoded.width * 3, bytesPerPixel: 3, isGray: false,
                    width: decoded.width, height: decoded.height, orientation: orientation)
            }
        }

        let options = [kCGImageSourceShouldCache: false] as CFDictionary
        guard let image = CGImageSourceCreateImageAtIndex(source, 0, options) else {
            throw undecodable(payload)
        }
        let stored = try storedPixels(image)
        defer { stored.buffer.free() }
        return upright(
            UnsafeRawBufferPointer(
                start: stored.buffer.data,
                count: stored.buffer.rowBytes * Int(stored.buffer.height)),
            rowBytes: stored.buffer.rowBytes, bytesPerPixel: stored.bytesPerPixel,
            isGray: stored.isGray, width: image.width, height: image.height,
            orientation: orientation)
    }

    /// ``pixels(_:)`` as an image: opaque, 8-bit, tagged sRGB, so that drawn
    /// into an sRGB context at its own size it is copied, not converted.
    package static func decode(_ payload: ImagePayload) throws -> CGImage {
        try pixels(payload).cgImage()
    }

    private static func encodedData(_ payload: ImagePayload) throws -> Data {
        switch payload {
        case .fileURL(let url):
            guard FileManager.default.fileExists(atPath: url.path) else {
                throw SemanticSearchError.mediaUnavailable(url: url, itemID: nil)
            }
            // Mapped: the decoders read it once, front to back.
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else {
                throw undecodable(payload)
            }
            return data
        case .encoded(let data, _):
            return data
        }
    }

    private static func undecodable(_ payload: ImagePayload) -> SemanticSearchError {
        switch payload {
        case .fileURL(let url):
            .unsupportedContent(
                itemID: ItemID(url.lastPathComponent), detail: "not a decodable image")
        case .encoded(_, let contentType):
            .unsupportedContent(itemID: "image", detail: "not a decodable \(contentType) image")
        }
    }

    /// The pixels of a decode, upright for EXIF `orientation`, in one pass.
    ///
    /// `stored` holds rows of `rowBytes` bytes, each pixel `bytesPerPixel`
    /// bytes whose first three are RGB, or whose first is gray, for all three
    /// channels. Bytes after those — alpha, padding — are not read.
    private static func upright(
        _ stored: UnsafeRawBufferPointer, rowBytes: Int, bytesPerPixel: Int, isGray: Bool,
        width: Int, height: Int, orientation: Int
    ) -> Pixels {
        let swapsSides = (5...8).contains(orientation)
        let outputWidth = swapsSides ? height : width
        let outputHeight = swapsSides ? width : height
        var rgb = Data(count: width * height * 3)
        rgb.withUnsafeMutableBytes { (output: UnsafeMutableRawBufferPointer) in
            guard let input = stored.bindMemory(to: UInt8.self).baseAddress,
                var written = output.bindMemory(to: UInt8.self).baseAddress
            else { return }
            let (green, blue) = isGray ? (0, 0) : (1, 2)
            for y in 0..<outputHeight {
                // Along an upright row the stored pixels lie on a line: a
                // row, a column, forwards or backwards. One step between
                // neighbours covers the row.
                let start = storedPixel(
                    x: 0, y: y, width: width, height: height, orientation: orientation)
                let next = storedPixel(
                    x: 1, y: y, width: width, height: height, orientation: orientation)
                let step = (next.y - start.y) * rowBytes + (next.x - start.x) * bytesPerPixel
                var pixel = input + start.y * rowBytes + start.x * bytesPerPixel
                // A `while` loop: see `SequentialJPEG` on unoptimised builds.
                var x = 0
                while x < outputWidth {
                    written[0] = pixel[0]
                    written[1] = pixel[green]
                    written[2] = pixel[blue]
                    written += 3
                    pixel += step
                    x &+= 1
                }
            }
        }
        return Pixels(width: outputWidth, height: outputHeight, rgb: rgb)
    }

    /// A decode vImage made: its buffer, the bytes of one pixel, and whether
    /// the first of them is gray, for all three channels.
    private struct StoredPixels {
        var buffer: vImage_Buffer
        var bytesPerPixel: Int
        var isGray: Bool
    }

    /// The values the file stores, as RGBA, gray and alpha, or gray.
    ///
    /// vImage converts the pixel layout and leaves the colour alone when the
    /// destination is in the image's own colour space, which is how a P3 or
    /// Adobe RGB file keeps its numbers. Its destination is RGBA with
    /// non-premultiplied alpha, so a straight-alpha PNG comes through as stored
    /// and the alpha is then ignored, as `convert("RGB")` ignores it. Gray is
    /// read as gray and copied into all three channels, which is Pillow's
    /// `L`→`RGB` for 8-bit gray (16-bit: see above). Anything else (CMYK, Lab,
    /// a profile vImage will not write to) is converted to sRGB: Pillow has no
    /// colour management to compare with there. The caller frees the buffer.
    private static func storedPixels(_ image: CGImage) throws -> StoredPixels {
        if let space = image.colorSpace, space.model == .monochrome {
            // Gray and alpha if vImage writes it, else gray alone (alpha flattened over black).
            let layouts: [(bitsPerPixel: Int, alpha: CGImageAlphaInfo)] = [
                (16, .last), (8, .none),
            ]
            for (bitsPerPixel, alpha) in layouts {
                guard
                    let format = vImage_CGImageFormat(
                        bitsPerComponent: 8, bitsPerPixel: bitsPerPixel, colorSpace: space,
                        bitmapInfo: CGBitmapInfo(rawValue: alpha.rawValue)),
                    let buffer = try? vImage_Buffer(cgImage: image, format: format)
                else { continue }
                return StoredPixels(
                    buffer: buffer, bytesPerPixel: bitsPerPixel / 8, isGray: true)
            }
        }

        var spaces: [CGColorSpace] = []
        if let own = image.colorSpace, own.model == .rgb { spaces.append(own) }
        if let sRGB = CGColorSpace(name: CGColorSpace.sRGB) { spaces.append(sRGB) }
        for space in spaces {
            guard
                let format = vImage_CGImageFormat(
                    bitsPerComponent: 8, bitsPerPixel: 32, colorSpace: space,
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue)),
                let buffer = try? vImage_Buffer(cgImage: image, format: format)
            else { continue }
            return StoredPixels(buffer: buffer, bytesPerPixel: 4, isGray: false)
        }
        throw SemanticSearchError.unsupportedContent(
            itemID: "image", detail: "pixel format vImage cannot read")
    }

    /// The stored pixel shown at `x`, `y` of the upright image, for EXIF
    /// `orientation` as Pillow's `exif_transpose` maps it: 2 mirror, 3 rotate
    /// 180°, 4 flip, 5 transpose, 6 rotate 90° clockwise, 7 transverse, 8
    /// rotate 90° counter-clockwise, anything else as stored. `width` and
    /// `height` are the stored image's. Checked against Pillow's
    /// `Image.transpose` for every value.
    static func storedPixel(x: Int, y: Int, width: Int, height: Int, orientation: Int)
        -> (x: Int, y: Int)
    {
        switch orientation {
        case 2: return (width - 1 - x, y)
        case 3: return (width - 1 - x, height - 1 - y)
        case 4: return (x, height - 1 - y)
        case 5: return (y, x)
        case 6: return (y, height - 1 - x)
        case 7: return (width - 1 - y, height - 1 - x)
        case 8: return (width - 1 - y, x)
        default: return (x, y)
        }
    }
}

extension ReferenceImage.Pixels {

    /// An opaque 8-bit sRGB image over these bytes, not a copy of them.
    package func cgImage() throws -> CGImage {
        guard let space = CGColorSpace(name: CGColorSpace.sRGB),
            let provider = CGDataProvider(data: rgb as CFData),
            let image = CGImage(
                width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 24,
                bytesPerRow: width * 3, space: space,
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false,
                intent: .defaultIntent)
        else {
            throw SemanticSearchError.unsupportedContent(
                itemID: "image", detail: "could not rebuild the decoded image")
        }
        return image
    }
}
