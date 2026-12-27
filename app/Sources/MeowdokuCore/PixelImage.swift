import Foundation

/// A picture as plain RGBA bytes.
public struct PixelImage: Sendable {
    public let width: Int, height: Int
    public let bytes: [UInt8]

    public init(width: Int, height: Int, bytes: [UInt8]) {
        precondition(bytes.count == width * height * 4)
        (self.width, self.height, self.bytes) = (width, height, bytes)
    }

    @inline(__always) public func color(_ x: Int, _ y: Int) -> Color { color(at: y * width + x) }
    @inline(__always) public func color(at index: Int) -> Color { Color(r: Int(bytes[index * 4]), g: Int(bytes[index * 4 + 1]), b: Int(bytes[index * 4 + 2])) }

    public struct Color: Hashable, Sendable {
        public let r: Int, g: Int, b: Int
        public init(r: Int, g: Int, b: Int) { (self.r, self.g, self.b) = (r, g, b) }
        @inline(__always) func isClose(to other: Color, _ limit: Int) -> Bool { abs(r - other.r) <= limit && abs(g - other.g) <= limit && abs(b - other.b) <= limit }
        var brightest: Int { max(r, g, b) }
        var darkest: Int { min(r, g, b) }

        /// Distance as the eye sees it (CIE Lab), where 2 is barely visible.
        func distance(to other: Color) -> Double {
            let a = lab, b = other.lab
            return ((a.0 - b.0) * (a.0 - b.0) + (a.1 - b.1) * (a.1 - b.1) + (a.2 - b.2) * (a.2 - b.2)).squareRoot()
        }

        var lab: (Double, Double, Double) {
            func linear(_ v: Int) -> Double { let x = Double(v) / 255; return x > 0.04045 ? pow((x + 0.055) / 1.055, 2.4) : x / 12.92 }
            func curve(_ t: Double) -> Double { t > 0.008856 ? cbrt(t) : 7.787 * t + 16.0 / 116 }
            let (R, G, B) = (linear(r), linear(g), linear(b))
            let x = curve((0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.9505), y = curve(0.2126 * R + 0.7152 * G + 0.0722 * B), z = curve((0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.089)
            return (116 * y - 16, 500 * (x - y), 200 * (y - z))
        }
    }

    public struct Box: Sendable {
        public var x: Double, y: Double, width: Double, height: Double
        public init(x: Double, y: Double, width: Double, height: Double) { (self.x, self.y, self.width, self.height) = (x, y, width, height) }
        public var midX: Double { x + width / 2 }
        public var midY: Double { y + height / 2 }
    }

    /// Patches of touching pixels that `belongs` accepts, from row `top` down.
    func patches(from top: Int = 0, where belongs: (Int) -> Bool) -> [(box: Box, area: Int)] {
        var seen = [Bool](repeating: false, count: width * height), stack: [Int] = [], found: [(Box, Int)] = []
        for start in top * width..<width * height where !seen[start] && belongs(start) {
            var (left, right, up, down, area) = (width, 0, height, 0, 0)
            seen[start] = true
            stack.append(start)
            while let i = stack.popLast() {
                let x = i % width, y = i / width
                area += 1
                (left, right, up, down) = (min(left, x), max(right, x), min(up, y), max(down, y))
                if x > 0, !seen[i - 1], belongs(i - 1) { seen[i - 1] = true; stack.append(i - 1) }
                if x < width - 1, !seen[i + 1], belongs(i + 1) { seen[i + 1] = true; stack.append(i + 1) }
                if y > top, !seen[i - width], belongs(i - width) { seen[i - width] = true; stack.append(i - width) }
                if y < height - 1, !seen[i + width], belongs(i + width) { seen[i + width] = true; stack.append(i + width) }
            }
            found.append((Box(x: Double(left), y: Double(up), width: Double(right - left + 1), height: Double(down - up + 1)), area))
        }
        return found
    }
}
