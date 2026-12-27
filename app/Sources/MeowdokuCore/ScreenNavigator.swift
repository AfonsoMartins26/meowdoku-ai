import Foundation

/// A tap the person made on a screen the app did not know, kept to repeat it next time.
public struct TaughtTap: Codable, Sendable {
    public let screen: [UInt8]     // tiny picture of the screen
    public let x: Double, y: Double // position, from 0 to 1

    public init(screen: [UInt8], x: Double, y: Double) { (self.screen, self.x, self.y) = (screen, x, y) }
}

/// Finds the places worth tapping on the screens between levels.
public enum ScreenNavigator {
    /// The orange buttons of the game, and the yellow text at the bottom of its dark screens
    /// ("Tap to continue"). The button network has the last word on each of them.
    public static func candidates(in image: PixelImage) -> [PixelImage.Box] {
        let w = Double(image.width), h = Double(image.height)
        func isOrange(_ i: Int) -> Bool { let c = image.color(at: i); return c.r > 210 && abs(c.g - 150) < 28 && c.b < 100 }
        var found = image.patches(from: image.height / 5, where: isOrange)
            .filter { $0.box.width > 0.2 * w && $0.box.width < 0.8 * w && $0.box.height > 0.035 * h && $0.box.height < 0.14 * h && Double($0.area) > 0.45 * $0.box.width * $0.box.height }.map(\.box)

        // the lowest band of yellow text, from the bottom up
        func isYellow(_ c: PixelImage.Color) -> Bool { c.r > 215 && c.g > 180 && c.b < 185 && c.r - c.b > 60 }
        var (left, right, top, bottom, count, blank) = (image.width, 0, image.height, 0, 0, 0)
        for y in stride(from: Int(0.99 * h), to: Int(0.8 * h), by: -1) {
            if count > 0, blank > 4 { break }
            var here = 0
            for x in Int(0.12 * w)..<Int(0.88 * w) where isYellow(image.color(x, y)) { here += 1; left = min(left, x); right = max(right, x) }
            if here > 0 { count += here; top = y; if bottom == 0 { bottom = y }; blank = 0 } else { blank += 1 }
        }
        let width = Double(right - left), height = Double(bottom - top)
        if count > 60, width > 0.18 * w, height > 0.01 * h, height < 0.05 * h, abs(Double(left + right) / 2 - w / 2) < 0.06 * w {
            let around = stride(from: left, to: right, by: 3).flatMap { x in [image.color(x, max(0, top - 4)), image.color(x, min(image.height - 1, bottom + 4))] }
            if Double(around.filter { $0.brightest < 90 }.count) > 0.8 * Double(around.count) {
                found.append(PixelImage.Box(x: Double(left) - 0.12 * height, y: Double(top) - 0.18 * height, width: width + 0.24 * height, height: 1.36 * height))
            }
        }
        return found
    }

    /// The two top corners, where ads have their way out.
    public static func corners(of image: PixelImage, titleBar: Int = 32) -> [PixelImage.Box] {
        let width = min(150, Double(image.width) * 0.3).rounded(), height = min(90, Double(image.height) * 0.12).rounded()
        return [Double(image.width) - width, 0].map { PixelImage.Box(x: $0, y: Double(titleBar), width: width, height: height) }
    }

    /// Small plain buttons with a word in the top corners, such as the "Close" of some ads.
    public static func smallButtons(in image: PixelImage) -> [PixelImage.Box] {
        corners(of: image).flatMap { corner -> [PixelImage.Box] in
            let left = Int(corner.x), top = Int(corner.y), width = Int(corner.width), height = min(Int(corner.height), image.height - top)
            var seen = [Bool](repeating: false, count: width * height), stack: [Int] = [], found: [PixelImage.Box] = []
            for start in seen.indices where !seen[start] {
                let color = image.color(left + start % width, top + start / width)
                var (x0, x1, y0, y1, area) = (width, 0, height, 0, 0)
                seen[start] = true
                stack.append(start)
                while let i = stack.popLast() {
                    let x = i % width, y = i / width
                    area += 1
                    (x0, x1, y0, y1) = (min(x0, x), max(x1, x), min(y0, y), max(y1, y))
                    for (nx, ny) in [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] where nx >= 0 && ny >= 0 && nx < width && ny < height && !seen[ny * width + nx] {
                        if image.color(left + nx, top + ny).isClose(to: color, 10) { seen[ny * width + nx] = true; stack.append(ny * width + nx) }
                    }
                }
                let w = x1 - x0 + 1, h = y1 - y0 + 1
                guard x0 > 0, y0 > 0, x1 < width - 1, y1 < height - 1, (18...44).contains(h), w * 10 > h * 14, w < 140, area * 2 > w * h else { continue }
                found.append(PixelImage.Box(x: Double(left + x0), y: Double(top + y0), width: Double(w), height: Double(h)))
            }
            return found
        }
    }

    /// A tiny picture of the screen (12 × 18), to recognise it when it comes back.
    public static func thumbnail(of image: PixelImage, titleBar: Int = 34) -> [UInt8] {
        let columns = 12, rows = 18, height = Double(image.height - titleBar)
        return (0..<rows).flatMap { j in
            (0..<columns).flatMap { i -> [UInt8] in
                var (r, g, b, count) = (0, 0, 0, 0)
                for y in stride(from: Int(Double(j) * height / Double(rows)) + titleBar, to: Int(Double(j + 1) * height / Double(rows)) + titleBar, by: 3) {
                    for x in stride(from: i * image.width / columns, to: (i + 1) * image.width / columns, by: 3) { let c = image.color(x, y); r += c.r; g += c.g; b += c.b; count += 1 }
                }
                return [r, g, b].map { UInt8($0 / max(1, count)) }
            }
        }
    }

    /// Average difference between two thumbnails: 0 is identical, and above 10 they are different screens.
    public static func difference(_ a: [UInt8], _ b: [UInt8]) -> Double {
        a.count == b.count && !a.isEmpty ? Double(zip(a, b).reduce(0) { $0 + abs(Int($1.0) - Int($1.1)) }) / Double(a.count) : .infinity
    }

    /// How much there is to see in a thumbnail. Loading screens are almost a single colour.
    static func contrast(_ screen: [UInt8]) -> Double {
        let mean = Double(screen.reduce(0) { $0 + Int($1) }) / Double(max(1, screen.count))
        return screen.reduce(0) { $0 + abs(Double($1) - mean) } / Double(max(1, screen.count))
    }

    /// Is there enough on this screen to know it again? If not, any other dark screen would look like it.
    public static func isMemorable(_ screen: [UInt8]) -> Bool { contrast(screen) > 8 }

    /// Is this the screen of the lesson? The darker and emptier it is, the more alike they have to be.
    public static func isSameScreen(_ lesson: [UInt8], _ now: [UInt8]) -> Bool {
        isMemorable(lesson) && difference(lesson, now) < min(11, 0.35 * contrast(lesson))
    }

    /// The button around a tap: the patch of plain colour the person pressed.
    public static func button(in image: PixelImage, at x: Double, _ y: Double) -> PixelImage.Box? {
        let w = Double(image.width), h = Double(image.height)
        for (dx, dy) in [(0, 0), (0, -0.022), (0, 0.022), (-0.1, 0), (0.1, 0)] {
            let px = min(image.width - 1, max(0, Int(x + dx * w))), py = min(image.height - 1, max(0, Int(y + dy * h))), color = image.color(px, py)
            let hit = image.patches { image.color(at: $0).isClose(to: color, 22) }.first {
                $0.box.width > 0.15 * w && $0.box.width < 0.85 * w && $0.box.height > 0.03 * h && $0.box.height < 0.14 * h && Double($0.area) > 0.45 * $0.box.width * $0.box.height
                    && x >= $0.box.x && x <= $0.box.x + $0.box.width && y >= $0.box.y && y <= $0.box.y + $0.box.height
            }
            if let hit { return hit.box }
        }
        return nil
    }
}
