import Foundation

/// A sequential JPEG decoder whose output is libjpeg-turbo's default output,
/// byte for byte.
///
/// A model's reference pipeline reads images with Pillow, and Pillow decodes
/// JPEG through libjpeg-turbo with the library's defaults: the accurate
/// integer IDCT (`JDCT_ISLOW`), "fancy" triangular chroma upsampling and
/// table-driven YCbCr to RGB conversion. ImageIO upsamples chroma another
/// way and rounds differently: on 4:2:0 photographs a third to a half of its
/// values differ from Pillow's, by up to 19 levels of 255, and by 78 where
/// a saturated edge crosses subsampled chroma (macOS 27.2) — before any
/// resize, in every pixel the model is shown. This file follows the integer
/// arithmetic of libjpeg-turbo's `jidctint.c`, `jdsample.c` and `jdcolor.c`
/// instead, so the pixels are the reference's own.
///
/// It covers what cameras and encoders write: 8-bit Huffman-coded sequential
/// JPEG (SOF0 and SOF1) with one or three components and integer sampling
/// ratios, with or without restart markers. Anything else — progressive,
/// arithmetic-coded, lossless, 12-bit, CMYK, a stream that is malformed or
/// cut short anywhere before its last marker, which Pillow refuses to open —
/// returns `nil`, and the caller reads the file with ImageIO.
///
/// So does a damaged scan: one whose data ends before its blocks do, or
/// whose restart markers are out of turn. Pillow opens those. libjpeg pads
/// the data with zeros, leaves the blocks it has nothing for grey, guesses
/// from a restart marker how many intervals were lost, and warns; what
/// Pillow shows is that recovery, which is not reproduced here. The output
/// is the reference's or there is none.
///
/// libjpeg-turbo (https://libjpeg-turbo.org) is based in part on the work of
/// the Independent JPEG Group; the repository's `NOTICE` has both notices.
enum SequentialJPEG {

    /// Pillow's own ceiling, twice `Image.MAX_IMAGE_PIXELS`: past it the
    /// reference refuses the file as a decompression bomb. Frames of more
    /// pixels are left to ImageIO rather than allocated on a header's word.
    static let maximumPixels = 2 * 89_478_485

    /// `data` as interleaved 8-bit RGB, or `nil` if the stream is not one
    /// this decoder covers.
    ///
    /// The pixels are in stored order: EXIF orientation is not applied, as
    /// Pillow's `Image.open` does not apply it. A greyscale image comes back
    /// with its value in all three channels, which is Pillow's
    /// `convert("RGB")` of mode `L`. Touches no shared state.
    static func decode(_ data: Data) -> (width: Int, height: Int, rgb: Data)? {
        data.withUnsafeBytes { raw in
            var decoder = Decoder(bytes: raw.bindMemory(to: UInt8.self))
            return decoder.decode()
        }
    }

    /// Whether `data` starts as a JPEG stream does: SOI and the first byte
    /// of a marker.
    static func isJPEG(_ data: Data) -> Bool {
        data.count > 3 && data.starts(with: [0xFF, 0xD8, 0xFF])
    }
}

// The loops that run once a block, a sample or a pixel are `while` loops
// over pointers. Unoptimised, a `for … in` over a range costs about 100 ns
// an iteration and an array subscript 10; a `while` loop and a pointer cost
// 2 and under 1. Written the first way, a Debug build took half a second a
// megapixel. Optimised, the two forms compile alike.

// MARK: - Tables

/// Lookup tables every decode shares: built once, kept for the life of the
/// process, read-only after that.
private struct Tables: @unchecked Sendable {
    /// Zigzag position to natural (row-major) position. The sixteen trailing
    /// entries absorb a corrupt run length that overshoots the block, as
    /// libjpeg's `jpeg_natural_order` does.
    let naturalOrder: UnsafePointer<Int>
    /// libjpeg's range limit after the IDCT, indexed by the low ten bits of
    /// the descaled result: they are read as a signed offset from mid-grey
    /// and clamped to a sample.
    let sampleLimit: UnsafePointer<UInt8>
    /// A value from -256 to 511 clamped to a sample, for the colour
    /// conversion's sums.
    let colourLimit: UnsafePointer<UInt8>
    /// YCbCr to RGB, as `build_ycc_rgb_table` builds it: 16 fraction bits,
    /// rounded by adding one half before the shift.
    let crToR: UnsafePointer<Int>
    let cbToB: UnsafePointer<Int>
    let crToG: UnsafePointer<Int>
    let cbToG: UnsafePointer<Int>

    static let shared = Tables()

    private init() {
        let order: [Int] = [
            0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
            12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
            58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
            63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
        ]
        let naturalOrder = UnsafeMutablePointer<Int>.allocate(capacity: order.count)
        naturalOrder.initialize(from: order, count: order.count)
        self.naturalOrder = UnsafePointer(naturalOrder)

        let sampleLimit = UnsafeMutablePointer<UInt8>.allocate(capacity: 1024)
        for index in 0..<1024 {
            let offset = index >= 512 ? index - 1024 : index
            sampleLimit[index] = UInt8(min(max(offset + 128, 0), 255))
        }
        self.sampleLimit = UnsafePointer(sampleLimit)

        let colourLimit = UnsafeMutablePointer<UInt8>.allocate(capacity: 768)
        for index in 0..<768 { colourLimit[index] = UInt8(min(max(index - 256, 0), 255)) }
        self.colourLimit = UnsafePointer(colourLimit + 256)

        func fix(_ x: Double) -> Int { Int(x * 65536 + 0.5) }
        let half = 1 << 15
        let conversion = (0..<4).map { _ in UnsafeMutablePointer<Int>.allocate(capacity: 256) }
        for index in 0..<256 {
            let x = index - 128
            conversion[0][index] = (fix(1.40200) * x + half) >> 16
            conversion[1][index] = (fix(1.77200) * x + half) >> 16
            conversion[2][index] = -fix(0.71414) * x
            conversion[3][index] = -fix(0.34414) * x + half
        }
        crToR = UnsafePointer(conversion[0])
        cbToB = UnsafePointer(conversion[1])
        crToG = UnsafePointer(conversion[2])
        cbToG = UnsafePointer(conversion[3])
    }
}

// MARK: - IDCT arithmetic

private let islowConstBits = 13
private let islowPass1Bits = 2

/// The butterfly both passes of `jpeg_idct_islow` share, in its 13-bit
/// constants: eight inputs to eight outputs, both in natural order, before
/// descaling.
@inline(__always)
private func islowButterfly(
    _ x0: Int, _ x1: Int, _ x2: Int, _ x3: Int, _ x4: Int, _ x5: Int, _ x6: Int, _ x7: Int
) -> (Int, Int, Int, Int, Int, Int, Int, Int) {
    // Even part.
    let z1 = (x2 &+ x6) &* 4433  // FIX_0_541196100
    let even2 = z1 &+ x6 &* -15137  // FIX_1_847759065
    let even3 = z1 &+ x2 &* 6270  // FIX_0_765366865
    let even0 = (x0 &+ x4) &<< islowConstBits
    let even1 = (x0 &- x4) &<< islowConstBits
    let tmp10 = even0 &+ even3
    let tmp13 = even0 &- even3
    let tmp11 = even1 &+ even2
    let tmp12 = even1 &- even2

    // Odd part.
    let sum1 = (x7 &+ x1) &* -7373  // FIX_0_899976223
    let sum2 = (x5 &+ x3) &* -20995  // FIX_2_562915447
    let z5 = (x7 &+ x3 &+ x5 &+ x1) &* 9633  // FIX_1_175875602
    let sum3 = (x7 &+ x3) &* -16069 &+ z5  // FIX_1_961570560
    let sum4 = (x5 &+ x1) &* -3196 &+ z5  // FIX_0_390180644
    let tmp0 = x7 &* 2446 &+ sum1 &+ sum3  // FIX_0_298631336
    let tmp1 = x5 &* 16819 &+ sum2 &+ sum4  // FIX_2_053119869
    let tmp2 = x3 &* 25172 &+ sum2 &+ sum3  // FIX_3_072711026
    let tmp3 = x1 &* 12299 &+ sum1 &+ sum4  // FIX_1_501321110

    return (
        tmp10 &+ tmp3, tmp11 &+ tmp2, tmp12 &+ tmp1, tmp13 &+ tmp0,
        tmp13 &- tmp0, tmp12 &- tmp1, tmp11 &- tmp2, tmp10 &- tmp3
    )
}

/// `jpeg_idct_islow`: dequantise, then columns into the workspace with two
/// extra bits of precision, then rows into the plane at `output`, `stride`
/// bytes a row. `block` and `quant` are in natural order.
///
/// Each result is descaled with `DESCALE`, a right shift that rounds half
/// up, and range-limited through `limit`. The workspace is 32 bits wide, as
/// libjpeg's is; sums of valid coefficients fit it many times over, and
/// those of a corrupt stream wrap instead of trapping.
private func inverseDCT(
    _ block: UnsafePointer<Int>, quant: UnsafePointer<Int>,
    workspace: UnsafeMutablePointer<Int32>, limit: UnsafePointer<UInt8>,
    output: UnsafeMutablePointer<UInt8>, stride: Int
) {
    // Columns: descale by CONST_BITS - PASS1_BITS.
    var shift = islowConstBits - islowPass1Bits
    var half = 1 << (shift - 1)
    var column = 0
    while column < 8 {
        let b = block + column
        let q = quant + column
        let w = workspace + column
        let out = islowButterfly(
            b[0] &* q[0], b[8] &* q[8], b[16] &* q[16], b[24] &* q[24],
            b[32] &* q[32], b[40] &* q[40], b[48] &* q[48], b[56] &* q[56])
        w[0] = Int32(truncatingIfNeeded: (out.0 &+ half) &>> shift)
        w[8] = Int32(truncatingIfNeeded: (out.1 &+ half) &>> shift)
        w[16] = Int32(truncatingIfNeeded: (out.2 &+ half) &>> shift)
        w[24] = Int32(truncatingIfNeeded: (out.3 &+ half) &>> shift)
        w[32] = Int32(truncatingIfNeeded: (out.4 &+ half) &>> shift)
        w[40] = Int32(truncatingIfNeeded: (out.5 &+ half) &>> shift)
        w[48] = Int32(truncatingIfNeeded: (out.6 &+ half) &>> shift)
        w[56] = Int32(truncatingIfNeeded: (out.7 &+ half) &>> shift)
        column &+= 1
    }

    // Rows: descale by CONST_BITS + PASS1_BITS + 3.
    shift = islowConstBits + islowPass1Bits + 3
    half = 1 << (shift - 1)
    var row = 0
    while row < 8 {
        let w = workspace + row &* 8
        let out = islowButterfly(
            Int(w[0]), Int(w[1]), Int(w[2]), Int(w[3]),
            Int(w[4]), Int(w[5]), Int(w[6]), Int(w[7]))
        let line = output + row &* stride
        line[0] = limit[((out.0 &+ half) &>> shift) & 1023]
        line[1] = limit[((out.1 &+ half) &>> shift) & 1023]
        line[2] = limit[((out.2 &+ half) &>> shift) & 1023]
        line[3] = limit[((out.3 &+ half) &>> shift) & 1023]
        line[4] = limit[((out.4 &+ half) &>> shift) & 1023]
        line[5] = limit[((out.5 &+ half) &>> shift) & 1023]
        line[6] = limit[((out.6 &+ half) &>> shift) & 1023]
        line[7] = limit[((out.7 &+ half) &>> shift) & 1023]
        row &+= 1
    }
}

// MARK: - Huffman

private final class HuffmanTable {
    static let lookaheadBits = 9

    /// Indexed by the next `lookaheadBits` bits: code length in the high byte
    /// and symbol in the low, or 0 when the code is longer than the lookahead.
    let lookahead: UnsafeMutablePointer<UInt16>
    /// Largest code of each length, or -1 if there is none (index 1...16).
    let maxCode: UnsafeMutablePointer<Int>
    /// Offset from a code of each length to its index in `symbols`.
    let offset: UnsafeMutablePointer<Int>
    let symbols: UnsafeMutablePointer<UInt8>
    let symbolCount: Int

    init?(counts: [Int], symbols: [UInt8]) {
        guard counts.count == 16, symbols.count == counts.reduce(0, +), symbols.count <= 256
        else { return nil }
        // More codes of a length than the prefix leaves room for, or a code
        // of all one bits: not a Huffman table. Checked before anything is
        // written, which would otherwise run off the lookahead.
        var code = 0
        for length in 1...16 {
            let count = counts[length - 1]
            guard code + count <= (1 << length), count == 0 || code + count < (1 << length)
            else { return nil }
            code = (code + count) << 1
        }

        lookahead = .allocate(capacity: 1 << Self.lookaheadBits)
        lookahead.initialize(repeating: 0, count: 1 << Self.lookaheadBits)
        maxCode = .allocate(capacity: 17)
        maxCode.initialize(repeating: -1, count: 17)
        offset = .allocate(capacity: 17)
        offset.initialize(repeating: 0, count: 17)
        self.symbols = .allocate(capacity: 256)
        self.symbols.initialize(repeating: 0, count: 256)
        self.symbols.update(from: symbols, count: symbols.count)
        symbolCount = symbols.count

        code = 0
        var index = 0
        for length in 1...16 {
            let count = counts[length - 1]
            if count > 0 {
                offset[length] = index - code
                for _ in 0..<count {
                    if length <= Self.lookaheadBits {
                        let shift = Self.lookaheadBits - length
                        let first = code << shift
                        let entry = UInt16(length << 8) | UInt16(symbols[index])
                        for fill in 0..<(1 << shift) { lookahead[first + fill] = entry }
                    }
                    code += 1
                    index += 1
                }
                maxCode[length] = code - 1
            }
            code <<= 1
        }
    }

    deinit {
        lookahead.deallocate()
        maxCode.deallocate()
        offset.deallocate()
        symbols.deallocate()
    }
}

// MARK: - Decoder

private struct Component {
    var id: Int
    var h: Int
    var v: Int
    var quantSelector: Int
    /// Dequantisation table in natural order, latched at the first scan that
    /// contains the component. Owned by the decoder.
    var quant: UnsafeMutablePointer<Int>?
    var dcTable = 0
    var acTable = 0
    /// Samples, padded to whole MCUs. Owned by the decoder.
    var plane: UnsafeMutablePointer<UInt8>?
    var stride = 0
    /// `downsampled_width` and `downsampled_height`: the samples that belong
    /// to the image, before MCU padding.
    var width = 0
    var height = 0
}

/// One component of a scan, as its block loop reads it.
private struct ScanMember {
    let dc: HuffmanTable
    let ac: HuffmanTable
    let quant: UnsafePointer<Int>
    let plane: UnsafeMutablePointer<UInt8>
    let stride: Int
    let blocksX: Int
    let blocksY: Int
    var dcPredictor = 0
}

private struct Decoder {
    let bytes: UnsafeBufferPointer<UInt8>
    let tables = Tables.shared
    var position = 0

    var quantTables = [[Int]?](repeating: nil, count: 4)
    var dcTables = [HuffmanTable?](repeating: nil, count: 4)
    var acTables = [HuffmanTable?](repeating: nil, count: 4)
    var components: [Component] = []
    var width = 0
    var height = 0
    var maxH = 1
    var maxV = 1
    var restartInterval = 0
    var sawJFIF = false
    var adobeTransform: Int?

    // Entropy-coded segment reader.
    var bitBuffer: UInt64 = 0
    var bitCount = 0
    /// The segment's data has ended, at a marker or with the stream. The
    /// reader supplies zeros from there on.
    var segmentEnded = false
    /// How many of the buffered bits are those zeros. They sit behind the
    /// segment's own bits, so one has been decoded as data exactly when
    /// fewer bits than this are left (`decodeMCUs`).
    var padding = 0

    init(bytes: UnsafeBufferPointer<UInt8>) {
        self.bytes = bytes
    }

    mutating func decode() -> (width: Int, height: Int, rgb: Data)? {
        defer {
            for component in components {
                component.quant?.deallocate()
                component.plane?.deallocate()
            }
        }
        return decodeStream()
    }

    private mutating func decodeStream() -> (width: Int, height: Int, rgb: Data)? {
        guard bytes.count > 4, bytes[0] == 0xFF, bytes[1] == 0xD8 else { return nil }
        position = 2
        var sawFrame = false
        var sawScan = false

        while true {
            // A stream that ends without EOI is cut short. libjpeg would pad
            // it and warn; Pillow refuses it, so there is nothing to equal.
            guard let marker = nextMarker() else { return nil }
            switch marker {
            case 0xD9:  // EOI
                guard sawScan else { return nil }
                return output()
            case 0xC0, 0xC1:  // baseline, extended sequential Huffman
                guard !sawFrame, readFrame() else { return nil }
                sawFrame = true
            case 0xC2...0xC3, 0xC5...0xC7, 0xC9...0xCB, 0xCD...0xCF:
                return nil  // progressive, lossless, hierarchical, arithmetic
            case 0xC4:
                guard readHuffmanTables() else { return nil }
            case 0xDB:
                guard readQuantTables() else { return nil }
            case 0xDD:
                guard let segment = segment(), segment.count >= 2 else { return nil }
                restartInterval =
                    Int(bytes[segment.lowerBound]) << 8 | Int(bytes[segment.lowerBound + 1])
            case 0xDA:
                guard sawFrame, readScan() else { return nil }
                sawScan = true
            case 0xE0:
                guard let segment = segment() else { return nil }
                if starts(segment, with: [0x4A, 0x46, 0x49, 0x46, 0x00]) { sawJFIF = true }
            case 0xEE:
                guard let segment = segment() else { return nil }
                if segment.count >= 12, starts(segment, with: [0x41, 0x64, 0x6F, 0x62, 0x65]) {
                    adobeTransform = Int(bytes[segment.lowerBound + 11])
                }
            case 0xD0...0xD7, 0x01:
                continue  // stray restart or TEM: no length
            default:
                guard segment() != nil else { return nil }
            }
        }
    }

    // MARK: Markers

    func starts(_ segment: Range<Int>, with prefix: [UInt8]) -> Bool {
        guard segment.count >= prefix.count else { return false }
        for (offset, byte) in prefix.enumerated()
        where bytes[segment.lowerBound + offset] != byte {
            return false
        }
        return true
    }

    /// Skips to the next marker and returns its code. A stuffed zero after
    /// 0xFF is entropy-coded data, not a marker.
    mutating func nextMarker() -> UInt8? {
        while true {
            while position < bytes.count && bytes[position] != 0xFF { position += 1 }
            while position < bytes.count && bytes[position] == 0xFF { position += 1 }
            guard position < bytes.count else { return nil }
            let marker = bytes[position]
            position += 1
            if marker != 0x00 { return marker }
        }
    }

    /// Reads a length-prefixed segment and returns the range of its payload.
    mutating func segment() -> Range<Int>? {
        guard position + 2 <= bytes.count else { return nil }
        let length = Int(bytes[position]) << 8 | Int(bytes[position + 1])
        guard length >= 2, position + length <= bytes.count else { return nil }
        let payload = (position + 2)..<(position + length)
        position += length
        return payload
    }

    mutating func readQuantTables() -> Bool {
        guard let segment = segment() else { return false }
        var at = segment.lowerBound
        while at < segment.upperBound {
            let precision = Int(bytes[at]) >> 4
            let index = Int(bytes[at]) & 15
            at += 1
            let size = precision == 0 ? 64 : 128
            guard precision <= 1, index < 4, at + size <= segment.upperBound else {
                return false
            }
            var table = [Int](repeating: 0, count: 64)
            for k in 0..<64 {
                let value =
                    precision == 0
                    ? Int(bytes[at + k])
                    : Int(bytes[at + 2 * k]) << 8 | Int(bytes[at + 2 * k + 1])
                table[tables.naturalOrder[k]] = value
            }
            quantTables[index] = table
            at += size
        }
        return true
    }

    mutating func readHuffmanTables() -> Bool {
        guard let segment = segment() else { return false }
        var at = segment.lowerBound
        while at < segment.upperBound {
            guard at + 17 <= segment.upperBound else { return false }
            let tableClass = Int(bytes[at]) >> 4
            let index = Int(bytes[at]) & 15
            let counts = (0..<16).map { Int(bytes[at + 1 + $0]) }
            at += 17
            let total = counts.reduce(0, +)
            guard tableClass <= 1, index < 4, at + total <= segment.upperBound else {
                return false
            }
            guard
                let table = HuffmanTable(counts: counts, symbols: Array(bytes[at..<at + total]))
            else { return false }
            if tableClass == 0 { dcTables[index] = table } else { acTables[index] = table }
            at += total
        }
        return true
    }

    mutating func readFrame() -> Bool {
        guard let segment = segment(), segment.count >= 6 else { return false }
        let at = segment.lowerBound
        let precision = Int(bytes[at])
        height = Int(bytes[at + 1]) << 8 | Int(bytes[at + 2])
        width = Int(bytes[at + 3]) << 8 | Int(bytes[at + 4])
        let count = Int(bytes[at + 5])
        // A zero height is resolved by a DNL marker, which is not supported.
        guard precision == 8, width > 0, height > 0, count == 1 || count == 3,
            width * height <= SequentialJPEG.maximumPixels, segment.count >= 6 + 3 * count
        else { return false }

        for c in 0..<count {
            let base = at + 6 + 3 * c
            let h = Int(bytes[base + 1]) >> 4
            let v = Int(bytes[base + 1]) & 15
            guard (1...4).contains(h), (1...4).contains(v),
                !components.contains(where: { $0.id == Int(bytes[base]) })
            else { return false }
            components.append(
                Component(
                    id: Int(bytes[base]), h: h, v: v, quantSelector: Int(bytes[base + 2]) & 3))
        }
        maxH = components.map(\.h).max() ?? 1
        maxV = components.map(\.v).max() ?? 1
        guard components.allSatisfy({ maxH % $0.h == 0 && maxV % $0.v == 0 }) else {
            return false
        }

        let mcusX = (width + 8 * maxH - 1) / (8 * maxH)
        let mcusY = (height + 8 * maxV - 1) / (8 * maxV)
        for c in components.indices {
            let h = components[c].h
            let v = components[c].v
            components[c].width = (width * h + maxH - 1) / maxH
            components[c].height = (height * v + maxV - 1) / maxV
            components[c].stride = mcusX * h * 8
            let count = components[c].stride * mcusY * v * 8
            let plane = UnsafeMutablePointer<UInt8>.allocate(capacity: count)
            plane.initialize(repeating: 0, count: count)
            components[c].plane = plane
        }
        return true
    }

    // MARK: Scans

    mutating func readScan() -> Bool {
        guard let segment = segment(), segment.count >= 1 else { return false }
        let count = Int(bytes[segment.lowerBound])
        guard (1...4).contains(count), segment.count >= 1 + 2 * count + 3 else { return false }
        let interleaved = count > 1

        var indices: [Int] = []
        var members: [ScanMember] = []
        for s in 0..<count {
            let base = segment.lowerBound + 1 + 2 * s
            guard let c = components.firstIndex(where: { $0.id == Int(bytes[base]) }),
                !indices.contains(c)
            else { return false }
            components[c].dcTable = Int(bytes[base + 1]) >> 4
            components[c].acTable = Int(bytes[base + 1]) & 15
            guard components[c].dcTable < 4, components[c].acTable < 4,
                let dc = dcTables[components[c].dcTable],
                let ac = acTables[components[c].acTable], let plane = components[c].plane
            else { return false }
            if components[c].quant == nil {
                guard let table = quantTables[components[c].quantSelector] else { return false }
                let quant = UnsafeMutablePointer<Int>.allocate(capacity: 64)
                quant.initialize(from: table, count: 64)
                components[c].quant = quant
            }
            guard let quant = components[c].quant else { return false }
            indices.append(c)
            members.append(
                ScanMember(
                    dc: dc, ac: ac, quant: UnsafePointer(quant), plane: plane,
                    stride: components[c].stride, blocksX: interleaved ? components[c].h : 1,
                    blocksY: interleaved ? components[c].v : 1))
        }
        let spectral = segment.lowerBound + 1 + 2 * count
        // Sequential scans cover the whole spectrum at full precision.
        guard bytes[spectral] == 0, bytes[spectral + 1] == 63, bytes[spectral + 2] == 0 else {
            return false
        }

        let mcusX: Int
        let mcusY: Int
        if interleaved {
            mcusX = (width + 8 * maxH - 1) / (8 * maxH)
            mcusY = (height + 8 * maxV - 1) / (8 * maxV)
        } else {
            let only = components[indices[0]]
            mcusX = (only.width + 7) / 8
            mcusY = (only.height + 7) / 8
        }

        resetBits()
        return withUnsafeTemporaryAllocation(of: Int.self, capacity: 64) { coefficients in
            withUnsafeTemporaryAllocation(of: Int32.self, capacity: 64) { workspace in
                members.withUnsafeMutableBufferPointer { members in
                    guard let coefficients = coefficients.baseAddress,
                        let workspace = workspace.baseAddress, let first = members.baseAddress
                    else { return false }
                    return decodeMCUs(
                        members: first, memberCount: members.count, mcusX: mcusX, mcusY: mcusY,
                        coefficients: coefficients, workspace: workspace)
                }
            }
        }
    }

    mutating func decodeMCUs(
        members: UnsafeMutablePointer<ScanMember>, memberCount: Int, mcusX: Int, mcusY: Int,
        coefficients: UnsafeMutablePointer<Int>, workspace: UnsafeMutablePointer<Int32>
    ) -> Bool {
        var restartsLeft = restartInterval
        // Restart markers count from RST0 in each scan and start over
        // after RST7.
        var restartMarker: UInt8 = 0xD0
        var mcuY = 0
        while mcuY < mcusY {
            var mcuX = 0
            while mcuX < mcusX {
                if restartInterval > 0 {
                    if restartsLeft == 0 {
                        guard processRestart(expecting: restartMarker) else { return false }
                        restartMarker = restartMarker == 0xD7 ? 0xD0 : restartMarker &+ 1
                        var member = 0
                        while member < memberCount {
                            members[member].dcPredictor = 0
                            member &+= 1
                        }
                        restartsLeft = restartInterval
                    }
                    restartsLeft &-= 1
                }
                var member = 0
                while member < memberCount {
                    let blocksX = members[member].blocksX
                    let blocksY = members[member].blocksY
                    let stride = members[member].stride
                    var by = 0
                    while by < blocksY {
                        var bx = 0
                        while bx < blocksX {
                            // A block that took bits its segment does not
                            // have ends the decode. The zeros the reader
                            // supplies there decode as valid blocks, of a
                            // picture that is nobody's: libjpeg finishes the
                            // MCU on zeros too, but then leaves the rest of
                            // the interval grey, and that is what Pillow
                            // shows. It is also where a stream cut short
                            // stops, rather than at its last row.
                            guard
                                decodeBlock(
                                    dc: members[member].dc, ac: members[member].ac,
                                    predictor: &members[member].dcPredictor,
                                    into: coefficients),
                                bitCount >= padding
                            else { return false }
                            inverseDCT(
                                coefficients, quant: members[member].quant,
                                workspace: workspace,
                                limit: tables.sampleLimit,
                                output: members[member].plane
                                    + (mcuY &* blocksY &+ by) &* 8 &* stride
                                    + (mcuX &* blocksX &+ bx) &* 8,
                                stride: stride)
                            bx &+= 1
                        }
                        by &+= 1
                    }
                    member &+= 1
                }
                mcuX &+= 1
            }
            mcuY &+= 1
        }
        return true
    }

    mutating func resetBits() {
        bitBuffer = 0
        bitCount = 0
        segmentEnded = false
        padding = 0
    }

    /// Discards what is left of the interval and the restart marker after
    /// it, which has to be `marker`. From one out of turn libjpeg guesses
    /// whether intervals were lost or the marker is damaged, and skips ahead
    /// or carries on accordingly; reading it as the one expected decodes
    /// another picture than that.
    mutating func processRestart(expecting marker: UInt8) -> Bool {
        resetBits()
        return nextMarker() == marker
    }

    @inline(__always)
    mutating func fill() {
        while bitCount <= 56 {
            var byte: UInt8 = 0
            if !segmentEnded {
                if position >= bytes.count {
                    segmentEnded = true
                } else {
                    byte = bytes[position]
                    if byte != 0xFF {
                        position += 1
                    } else if position + 1 < bytes.count, bytes[position + 1] == 0x00 {
                        position += 2
                    } else {
                        // A marker, or half of one where the stream was cut,
                        // ends the entropy-coded data. It is left for
                        // `nextMarker` to read.
                        segmentEnded = true
                        byte = 0
                    }
                }
            }
            if segmentEnded { padding &+= 8 }
            bitBuffer |= UInt64(byte) &<< UInt64(56 &- bitCount)
            bitCount &+= 8
        }
    }

    /// The next `n` bits, 1 to 16 of them.
    @inline(__always)
    mutating func bits(_ n: Int) -> Int {
        if bitCount < n { fill() }
        let value = Int(bitBuffer &>> UInt64(64 &- n))
        bitBuffer = bitBuffer &<< UInt64(n)
        bitCount &-= n
        return value
    }

    @inline(__always)
    mutating func symbol(_ table: HuffmanTable) -> Int? {
        if bitCount < 16 { fill() }
        let peek = Int(bitBuffer &>> UInt64(64 - HuffmanTable.lookaheadBits))
        let entry = Int(table.lookahead[peek])
        if entry != 0 {
            let length = entry &>> 8
            bitBuffer = bitBuffer &<< UInt64(length)
            bitCount &-= length
            return entry & 0xFF
        }
        var code = 0
        var length = 1
        while length <= 16 {
            code = (code &<< 1) | Int(bitBuffer &>> 63)
            bitBuffer = bitBuffer &<< 1
            bitCount &-= 1
            if code <= table.maxCode[length] {
                let index = table.offset[length] &+ code
                return index >= 0 && index < table.symbolCount ? Int(table.symbols[index]) : nil
            }
            length &+= 1
        }
        return nil
    }

    /// One block's coefficients in natural order, its DC term the running
    /// `predictor` plus the coded difference.
    mutating func decodeBlock(
        dc: HuffmanTable, ac: HuffmanTable, predictor: inout Int,
        into block: UnsafeMutablePointer<Int>
    ) -> Bool {
        block.update(repeating: 0, count: 64)

        guard let category = symbol(dc), category <= 15 else { return false }
        if category != 0 {
            // `HUFF_EXTEND`: a magnitude category and its bits to a signed value.
            let value = bits(category)
            predictor &+=
                value < (1 &<< (category &- 1)) ? value &- (1 &<< category) &+ 1 : value
        }
        // Sixteen bits, as libjpeg's coefficient is.
        block[0] = Int(Int16(truncatingIfNeeded: predictor))

        let naturalOrder = tables.naturalOrder
        var k = 1
        while k < 64 {
            guard let runSize = symbol(ac) else { return false }
            let run = runSize &>> 4
            let size = runSize & 15
            if size != 0 {
                k &+= run
                let value = bits(size)
                block[naturalOrder[k]] =
                    value < (1 &<< (size &- 1)) ? value &- (1 &<< size) &+ 1 : value
            } else {
                if run != 15 { break }
                k &+= 15
            }
            k &+= 1
        }
        return true
    }

    // MARK: Output

    /// Whether three components hold RGB rather than YCbCr, decided as
    /// libjpeg's `default_decompress_parms` decides it; `nil` for a colour
    /// space this decoder does not convert.
    var componentsAreRGB: Bool? {
        if sawJFIF { return false }
        if let adobeTransform { return adobeTransform == 0 }
        let ids = components.map(\.id)
        if ids == [1, 2, 3] { return false }
        if ids == [0x52, 0x47, 0x42] { return true }  // "RGB"
        if ids == [0x72, 0x67, 0x62] { return nil }  // "rgb": big-gamut RGB
        return false
    }

    /// One component upsampled to full width for output row `y`, as
    /// `jdsample.c` does it with `do_fancy_upsampling` on.
    func upsampleRow(_ component: Component, _ y: Int, into row: UnsafeMutablePointer<UInt8>) {
        guard let plane = component.plane else { return }
        let ratioH = maxH / component.h
        let ratioV = maxV / component.v
        let n = component.width
        let lastRow = component.height - 1

        switch (ratioH, ratioV) {
        case (1, 1):
            row.update(from: plane + y * component.stride, count: n)

        case (2, 1) where n > 2:
            // h2v1_fancy_upsample. The edge columns use their own sample in
            // place of the missing neighbour.
            let input = plane + y * component.stride
            row[0] = input[0]
            row[1] = UInt8((Int(input[0]) &* 3 &+ Int(input[1]) &+ 2) &>> 2)
            var column = 1
            while column < n - 1 {
                let nearer = Int(input[column]) &* 3
                row[2 &* column] = UInt8((nearer &+ Int(input[column &- 1]) &+ 1) &>> 2)
                row[2 &* column &+ 1] = UInt8((nearer &+ Int(input[column &+ 1]) &+ 2) &>> 2)
                column &+= 1
            }
            row[2 * n - 2] = UInt8((Int(input[n - 1]) &* 3 &+ Int(input[n - 2]) &+ 1) &>> 2)
            row[2 * n - 1] = input[n - 1]

        case (1, 2):
            // h1v2_fancy_upsample: three parts of the nearer row to one of
            // the next nearest, which past an edge is the edge row itself.
            let nearest = plane + (y / 2) * component.stride
            let other =
                plane + min(max(y % 2 == 0 ? y / 2 - 1 : y / 2 + 1, 0), lastRow)
                * component.stride
            let bias = y % 2 == 0 ? 1 : 2
            var column = 0
            while column < n {
                row[column] = UInt8(
                    (Int(nearest[column]) &* 3 &+ Int(other[column]) &+ bias) &>> 2)
                column &+= 1
            }

        case (2, 2) where n > 2:
            // h2v2_fancy_upsample. The column sums run along the row, and the
            // edge columns use their own sum in place of the missing
            // neighbour.
            let nearest = plane + (y / 2) * component.stride
            let other =
                plane + min(max(y % 2 == 0 ? y / 2 - 1 : y / 2 + 1, 0), lastRow)
                * component.stride
            var last = Int(nearest[0]) &* 3 &+ Int(other[0])
            var this = last
            var column = 0
            while column < n {
                let next =
                    column &+ 1 < n
                    ? Int(nearest[column &+ 1]) &* 3 &+ Int(other[column &+ 1]) : this
                row[2 &* column] = UInt8((this &* 3 &+ last &+ 8) &>> 4)
                row[2 &* column &+ 1] = UInt8((this &* 3 &+ next &+ 7) &>> 4)
                last = this
                this = next
                column &+= 1
            }

        default:
            // int_upsample, and the h2v1 and h2v2 cases too narrow to
            // interpolate: each sample replicated over its block.
            let input = plane + (y / ratioV) * component.stride
            var column = 0
            while column < n {
                var repeated = 0
                while repeated < ratioH {
                    row[column &* ratioH &+ repeated] = input[column]
                    repeated &+= 1
                }
                column &+= 1
            }
        }
    }

    func output() -> (width: Int, height: Int, rgb: Data)? {
        guard !components.isEmpty, components.allSatisfy({ $0.quant != nil && $0.plane != nil })
        else { return nil }
        let isRGB: Bool
        if components.count == 1 {
            guard components[0].h == maxH, components[0].v == maxV else { return nil }
            isRGB = false
        } else {
            guard components.count == 3, let decided = componentsAreRGB else { return nil }
            isRGB = decided
        }

        let (width, height) = (width, height)
        // Room for the upsampled width, which can exceed the image's by up to
        // one sample per ratio.
        let rowLength = width + 2 * maxH
        let rows = UnsafeMutablePointer<UInt8>.allocate(capacity: 3 * rowLength)
        defer { rows.deallocate() }
        let (c0, c1, c2) = (rows, rows + rowLength, rows + 2 * rowLength)
        let limit = tables.colourLimit
        let (crToR, cbToB, crToG, cbToG) = (
            tables.crToR, tables.cbToB, tables.crToG, tables.cbToG
        )

        var rgb = Data(count: width * height * 3)
        rgb.withUnsafeMutableBytes { (raw: UnsafeMutableRawBufferPointer) in
            guard var out = raw.bindMemory(to: UInt8.self).baseAddress else { return }
            var y = 0
            while y < height {
                var x = 0
                if components.count == 1 {
                    // Gray into all three channels.
                    guard let plane = components[0].plane else { return }
                    let line = plane + y &* components[0].stride
                    while x < width {
                        out[0] = line[x]
                        out[1] = line[x]
                        out[2] = line[x]
                        out += 3
                        x &+= 1
                    }
                } else {
                    upsampleRow(components[0], y, into: c0)
                    upsampleRow(components[1], y, into: c1)
                    upsampleRow(components[2], y, into: c2)
                    if isRGB {
                        while x < width {
                            out[0] = c0[x]
                            out[1] = c1[x]
                            out[2] = c2[x]
                            out += 3
                            x &+= 1
                        }
                    } else {
                        while x < width {
                            let luma = Int(c0[x])
                            let cb = Int(c1[x])
                            let cr = Int(c2[x])
                            out[0] = limit[luma &+ crToR[cr]]
                            out[1] = limit[luma &+ ((cbToG[cb] &+ crToG[cr]) &>> 16)]
                            out[2] = limit[luma &+ cbToB[cb]]
                            out += 3
                            x &+= 1
                        }
                    }
                }
                y &+= 1
            }
        }
        return (width, height, rgb)
    }
}
