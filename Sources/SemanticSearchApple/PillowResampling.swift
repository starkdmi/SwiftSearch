// The resampler in this file is ported from libImaging/Resample.c of Pillow
// 13.0.0 (https://github.com/python-pillow/Pillow) under the MIT-CMU License:
//
//   Copyright © 1997-2011 by Secret Labs AB
//   Copyright © 1995-2011 by Fredrik Lundh and contributors
//   Copyright © 2010 by Jeffrey 'Alex' Clark and contributors
//
// The permission notice is in the repository's NOTICE.

import Foundation

extension ReferenceImage.Pixels {

    /// A filter of Pillow's `Image.resize`.
    package enum Filter: Sendable {
        /// `Image.Resampling.BICUBIC`: the cubic convolution kernel with
        /// a = -0.5, two input pixels either side at scale 1.
        case bicubic
        /// `Image.Resampling.LANCZOS`: the sinc windowed by a sinc three
        /// lobes wide.
        case lanczos

        var support: Double {
            switch self {
            case .bicubic: 2
            case .lanczos: 3
            }
        }

        func weight(_ x: Double) -> Double {
            switch self {
            case .bicubic:
                let a = -0.5
                let x = abs(x)
                if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
                if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
                return 0
            case .lanczos:
                guard x >= -3, x < 3 else { return 0 }
                return Self.sinc(x) * Self.sinc(x / 3)
            }
        }

        private static func sinc(_ x: Double) -> Double {
            if x == 0 { return 1 }
            let x = x * Double.pi
            return sin(x) / x
        }
    }

    /// These pixels at `width` × `height`, as Pillow 13's
    /// `Image.resize((width, height), filter)` resamples an RGB image.
    ///
    /// Every image processor of transformers' Pillow backend ends in that
    /// call, and a model's reference vectors are of its output: an
    /// antialiased filter, widened by the scale when reducing, applied as two
    /// separable passes with 22-bit fixed-point weights, each pass rounded to
    /// 8 bits. Other resamplers come close and are not equal: Core Image's
    /// has its own kernel and works in float, and a float matrix product of
    /// Pillow's own weights rounds once, at the end. This is the same
    /// arithmetic in the same order, so the output is Pillow's byte for byte
    /// — for ``Filter/bicubic`` on any platform, for ``Filter/lanczos``
    /// where `sin` is the reference's own, which on macOS it is.
    ///
    /// The order of the passes is part of the result, because the first is
    /// rounded before the second reads it. Pillow runs the horizontal pass
    /// first, over only the rows the vertical pass will read, unless the
    /// height shrinks by more than twice as many pixels as the width does;
    /// then, from 13.0.0, it runs the vertical pass first. Pillow 12 and
    /// earlier always ran the horizontal one first, so for such a size — a
    /// tall page or screenshot brought to a squarer one — their output is
    /// not this one's: a level apart on a quarter of the values of a
    /// 576×1024 photograph brought to 512×512.
    ///
    /// A size equal to the image's is a copy, as it is in Pillow.
    package func resized(width targetWidth: Int, height targetHeight: Int, filter: Filter)
        -> ReferenceImage.Pixels
    {
        precondition(targetWidth > 0 && targetHeight > 0, "the target size must be positive")
        guard width > 0, height > 0 else {
            return ReferenceImage.Pixels(width: 0, height: 0, rgb: Data())
        }
        let needsHorizontal = targetWidth != width
        let needsVertical = targetHeight != height
        guard needsHorizontal || needsVertical else { return self }

        // Resample.c: "If height is being scaled down more than twice the
        // amount the width is, run the vertical pass first".
        let horizontalFirst =
            !(height - targetHeight > 0 && height - targetHeight > (width - targetWidth) * 2)

        let resized: [UInt8]
        if horizontalFirst {
            var vertical = Coefficients(input: height, output: targetHeight, filter: filter)
            if needsHorizontal {
                // Only the source rows the vertical pass reads.
                let first = vertical.first[0]
                let last = vertical.first[targetHeight - 1] + vertical.count[targetHeight - 1]
                let rows = rgb.withUnsafeBytes { (source: UnsafeRawBufferPointer) in
                    Self.horizontalPass(
                        source.bindMemory(to: UInt8.self), width: width, firstRow: first,
                        rows: last - first,
                        Coefficients(input: width, output: targetWidth, filter: filter))
                }
                guard needsVertical else {
                    return ReferenceImage.Pixels(
                        width: targetWidth, height: targetHeight, rgb: Data(rows))
                }
                for index in vertical.first.indices { vertical.first[index] -= first }
                resized = rows.withUnsafeBufferPointer {
                    Self.verticalPass($0, width: targetWidth, vertical)
                }
            } else {
                resized = rgb.withUnsafeBytes { (source: UnsafeRawBufferPointer) in
                    Self.verticalPass(source.bindMemory(to: UInt8.self), width: width, vertical)
                }
            }
        } else {
            let rows = rgb.withUnsafeBytes { (source: UnsafeRawBufferPointer) in
                Self.verticalPass(
                    source.bindMemory(to: UInt8.self), width: width,
                    Coefficients(input: height, output: targetHeight, filter: filter))
            }
            guard needsHorizontal else {
                return ReferenceImage.Pixels(
                    width: targetWidth, height: targetHeight, rgb: Data(rows))
            }
            resized = rows.withUnsafeBufferPointer {
                Self.horizontalPass(
                    $0, width: width, firstRow: 0, rows: targetHeight,
                    Coefficients(input: width, output: targetWidth, filter: filter))
            }
        }
        return ReferenceImage.Pixels(
            width: targetWidth, height: targetHeight, rgb: Data(resized))
    }

    // MARK: - Coefficients

    /// Pillow's fixed-point precision for 8-bit images (`PRECISION_BITS`):
    /// eight bits for the result and two for sums that overshoot it, since a
    /// filter with negative lobes has weights that sum past one.
    private static let precisionBits: Int32 = 32 - 8 - 2

    /// For each output position along one axis: the first input it reads,
    /// how many, and their fixed-point weights, `taps` to a position.
    struct Coefficients {
        var first: [Int]
        var count: [Int]
        var weights: [Int32]
        let taps: Int

        /// `precompute_coeffs` and `normalize_coeffs_8bpc`, operation for
        /// operation: the weights are rounded to fixed point, so the same
        /// arithmetic in another order can move a pixel.
        init(input: Int, output: Int, filter: Filter) {
            let scale = Double(input) / Double(output)
            let filterScale = max(scale, 1)
            let support = filter.support * filterScale
            let taps = Int(support.rounded(.up)) * 2 + 1
            let inverseFilterScale = 1 / filterScale
            let one = Double(1 << Int(precisionBits))

            self.taps = taps
            first = [Int](repeating: 0, count: output)
            count = [Int](repeating: 0, count: output)
            weights = [Int32](repeating: 0, count: output * taps)
            var values = [Double](repeating: 0, count: taps)
            for position in 0..<output {
                let center = (Double(position) + 0.5) * scale
                // C's `(int)` truncates toward zero, as `Int(_:)` does.
                let lower = max(Int(center - support + 0.5), 0)
                let length = min(Int(center + support + 0.5), input) - lower
                var total = 0.0
                var tap = 0
                while tap < length {
                    let value = filter.weight(
                        (Double(tap + lower) - center + 0.5) * inverseFilterScale)
                    values[tap] = value
                    total += value
                    tap += 1
                }
                tap = 0
                while tap < length {
                    let value = total != 0 ? values[tap] / total : values[tap]
                    weights[position * taps + tap] = Int32(
                        value < 0 ? -0.5 + value * one : 0.5 + value * one)
                    tap += 1
                }
                first[position] = lower
                count[position] = length
            }
        }
    }

    // MARK: - Passes

    // `while` loops over pointers, for the reason `SequentialJPEG` gives:
    // unoptimised, the same loops written with `for … in` took 1.3 s to
    // resize one 1024×576 frame.

    /// `clip8`: the fixed-point sum as a byte.
    @inline(__always)
    private static func clipped(_ sum: Int32) -> UInt8 {
        let value = sum &>> precisionBits
        return value < 0 ? 0 : value > 255 ? 255 : UInt8(truncatingIfNeeded: value)
    }

    /// `ImagingResampleHorizontal_8bpc` over `rows` rows of `width` pixels
    /// starting at `firstRow`: rows of `coefficients.first.count` pixels.
    ///
    /// Sums are 32-bit and wrap, as Pillow's `int` does; with weights that
    /// sum to one they never reach the limit.
    private static func horizontalPass(
        _ input: UnsafeBufferPointer<UInt8>, width: Int, firstRow: Int, rows: Int,
        _ coefficients: Coefficients
    ) -> [UInt8] {
        let outputWidth = coefficients.first.count
        let taps = coefficients.taps
        let half: Int32 = 1 << (precisionBits - 1)
        var output = [UInt8](repeating: 0, count: rows * outputWidth * 3)
        output.withUnsafeMutableBufferPointer { output in
            coefficients.weights.withUnsafeBufferPointer { weights in
                coefficients.first.withUnsafeBufferPointer { first in
                    coefficients.count.withUnsafeBufferPointer { count in
                        guard let source = input.baseAddress, var written = output.baseAddress,
                            let weights = weights.baseAddress, let first = first.baseAddress,
                            let count = count.baseAddress
                        else { return }
                        var row = 0
                        while row < rows {
                            let line = source + (firstRow &+ row) &* width &* 3
                            var position = 0
                            while position < outputWidth {
                                var pixel = line + first[position] &* 3
                                var weight = weights + position &* taps
                                let end = weight + count[position]
                                var red = half
                                var green = half
                                var blue = half
                                while weight < end {
                                    let w = weight.pointee
                                    red &+= Int32(pixel[0]) &* w
                                    green &+= Int32(pixel[1]) &* w
                                    blue &+= Int32(pixel[2]) &* w
                                    pixel += 3
                                    weight += 1
                                }
                                written[0] = clipped(red)
                                written[1] = clipped(green)
                                written[2] = clipped(blue)
                                written += 3
                                position &+= 1
                            }
                            row &+= 1
                        }
                    }
                }
            }
        }
        return output
    }

    /// `ImagingResampleVertical_8bpc` over rows of `width` pixels:
    /// `coefficients.first.count` rows.
    ///
    /// Pillow sums a pixel's taps before it moves to the next pixel; here a
    /// row of sums takes one input row at a time, so memory is read in
    /// order. Integer sums do not depend on the order.
    private static func verticalPass(
        _ input: UnsafeBufferPointer<UInt8>, width: Int, _ coefficients: Coefficients
    ) -> [UInt8] {
        let outputRows = coefficients.first.count
        let taps = coefficients.taps
        let samples = width * 3
        let half: Int32 = 1 << (precisionBits - 1)
        var output = [UInt8](repeating: 0, count: outputRows * samples)
        var sums = [Int32](repeating: 0, count: samples)
        output.withUnsafeMutableBufferPointer { output in
            sums.withUnsafeMutableBufferPointer { sums in
                guard let source = input.baseAddress, let target = output.baseAddress,
                    let sums = sums.baseAddress
                else { return }
                var row = 0
                while row < outputRows {
                    sums.update(repeating: half, count: samples)
                    var tap = 0
                    let count = coefficients.count[row]
                    while tap < count {
                        let weight = coefficients.weights[row * taps + tap]
                        let line = source + (coefficients.first[row] + tap) * samples
                        var sample = 0
                        while sample < samples {
                            sums[sample] &+= Int32(line[sample]) &* weight
                            sample &+= 1
                        }
                        tap += 1
                    }
                    let written = target + row * samples
                    var sample = 0
                    while sample < samples {
                        written[sample] = clipped(sums[sample])
                        sample &+= 1
                    }
                    row += 1
                }
            }
        }
        return output
    }
}
