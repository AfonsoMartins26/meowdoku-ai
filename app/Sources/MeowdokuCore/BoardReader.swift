import Foundation

/// A board as it was seen on the screen.
public struct SeenBoard: Sendable {
    public enum Mark: Sendable { case empty, cat, cross }
    public let board: Board
    public let colors: [PixelImage.Color]   // colour of each region
    public let marks: [Mark]
    let left: Double, top: Double, pitch: Double, cellSide: Double

    /// Centre of a cell, in pixels of the picture.
    public func center(of cell: Int) -> (x: Double, y: Double) { (left + Double(board.column(cell)) * pitch, top + Double(board.row(cell)) * pitch) }
    public var isComplete: Bool { marks.filter { $0 == .cat }.count == board.size }
    public var catCells: [Int] { marks.indices.filter { marks[$0] == .cat } }

    /// What is in this cell in a newer picture? Animations cover the cells around it, so only this one is checked.
    public func mark(in image: PixelImage, at cell: Int) -> Mark {
        let (x, y) = center(of: cell)
        // a dark message passing over the board is not a cat: around a cat the cell keeps its colour
        let color = colors[board.regions[cell]], half = cellSide / 2
        guard !BoardReader.isCovered(in: image, x: x, y: y, half: half, color: color) else { return .empty }
        return BoardReader.mark(in: image, x: x, y: y, side: cellSide)
    }
}

/// Reads a Meowdoku board from the pixels of the game window. Plain code, no network:
/// it finds the grid of coloured squares, whatever its size, and groups them by colour.
public enum BoardReader {
    public enum Failure: Error { case noBoard, unclearColors }

    public static func read(_ image: PixelImage) -> Result<SeenBoard, Failure> {
        guard let grid = findGrid(squares(in: image)) else { return .failure(.noBoard) }
        let n = grid.size
        var colors: [PixelImage.Color] = [], marks: [SeenBoard.Mark] = []
        for cell in 0..<n * n {
            let x = grid.left + Double(cell % n) * grid.pitch, y = grid.top + Double(cell / n) * grid.pitch
            colors.append(edgeColor(of: image, x: x, y: y, half: grid.side / 2))
            marks.append(mark(in: image, x: x, y: y, side: grid.side))
        }
        guard let regions = group(colors, into: n) else { return .failure(.unclearColors) }
        let board = Board(size: n, regions: regions)
        guard (0..<n).allSatisfy({ PuzzleGenerator.isConnected(size: n, regions: regions, region: $0) }) else { return .failure(.unclearColors) }
        return .success(SeenBoard(board: board, colors: (0..<n).map { region in colors[regions.firstIndex(of: region)!] }, marks: marks,
                                  left: grid.left, top: grid.top, pitch: grid.pitch, cellSide: grid.side))
    }

    // MARK: - Finding the grid

    private struct Square { let x: Double, y: Double, side: Double }
    private struct Grid { let size: Int, left: Double, top: Double, pitch: Double, side: Double }

    /// Every square patch of a single colour that could be a cell.
    private static func squares(in image: PixelImage) -> [Square] {
        let width = image.width, height = image.height
        var seen = [Bool](repeating: false, count: width * height), stack: [Int] = [], found: [Square] = []
        for start in 0..<width * height where !seen[start] {
            let first = image.color(at: start)
            var (left, right, up, down, area) = (width, 0, height, 0, 0)
            seen[start] = true
            stack.append(start)
            while let i = stack.popLast() {
                let x = i % width, y = i / width, here = image.color(at: i)
                area += 1
                (left, right, up, down) = (min(left, x), max(right, x), min(up, y), max(down, y))
                func visit(_ j: Int) {
                    if seen[j] { return }
                    let color = image.color(at: j)
                    if color.isClose(to: here, 9), color.isClose(to: first, 26) { seen[j] = true; stack.append(j) }
                }
                if x > 0 { visit(i - 1) }
                if x < width - 1 { visit(i + 1) }
                if y > 0 { visit(i - width) }
                if y < height - 1 { visit(i + width) }
            }
            let w = Double(right - left + 1), h = Double(down - up + 1), side = max(w, h)
            if side < 9 || side > Double(width) * 0.35 || min(w, h) / side < 0.85 || Double(area) < 0.35 * w * h || first.darkest > 225 { continue }
            found.append(Square(x: Double(left + right) / 2, y: Double(up + down) / 2, side: side))
        }
        return found
    }

    /// The biggest set of squares that line up in a regular grid.
    private static func findGrid(_ squares: [Square]) -> Grid? {
        var parent = Array(squares.indices), steps: [(square: Int, distance: Double)] = []
        func root(_ i: Int) -> Int { var i = i; while parent[i] != i { parent[i] = parent[parent[i]]; i = parent[i] }; return i }
        for a in squares.indices {
            for b in squares.indices.dropFirst(a + 1) {
                let side = max(squares[a].side, squares[b].side)
                if min(squares[a].side, squares[b].side) / side < 0.88 { continue }
                let dx = abs(squares[a].x - squares[b].x), dy = abs(squares[a].y - squares[b].y), distance = max(dx, dy)
                if min(dx, dy) > 0.08 * side || distance < 0.98 * side || distance > 1.4 * side { continue }
                parent[root(a)] = root(b)
                steps.append((a, distance))
            }
        }
        guard let members = Dictionary(grouping: squares.indices, by: root).values.max(by: { $0.count < $1.count }), members.count >= 10 else { return nil }
        let inside = Set(members), distances = steps.filter { inside.contains($0.square) }.map(\.distance).sorted()
        let grid = members.map { squares[$0] }, left = grid.map(\.x).min()!, top = grid.map(\.y).min()!
        let spanX = grid.map(\.x).max()! - left, spanY = grid.map(\.y).max()! - top, pitch = distances[distances.count / 2]
        let size = Int((spanX / pitch).rounded()) + 1
        guard size == Int((spanY / pitch).rounded()) + 1, (4...32).contains(size), grid.count * 2 >= size * size else { return nil }
        return Grid(size: size, left: left, top: top, pitch: (spanX + spanY) / 2 / Double(size - 1), side: grid.map(\.side).sorted()[grid.count / 2])
    }

    // MARK: - Looking at one cell

    /// Colour near the edge of the cell, because there may be a cat or a cross in the middle.
    private static func edgeColor(of image: PixelImage, x: Double, y: Double, half: Double) -> PixelImage.Color {
        var bins: [Int: (count: Int, r: Int, g: Int, b: Int)] = [:]
        for py in Int((y - 0.9 * half).rounded(.up))...Int(y + 0.9 * half) {
            for px in Int((x - 0.9 * half).rounded(.up))...Int(x + 0.9 * half) where px >= 0 && py >= 0 && px < image.width && py < image.height {
                let ax = abs(Double(px) - x) / half, ay = abs(Double(py) - y) / half
                if max(ax, ay) < 0.72 || min(ax, ay) > 0.8 { continue }
                let c = image.color(px, py)
                let old = bins[(c.r >> 3) << 10 | (c.g >> 3) << 5 | c.b >> 3] ?? (0, 0, 0, 0)
                bins[(c.r >> 3) << 10 | (c.g >> 3) << 5 | c.b >> 3] = (old.count + 1, old.r + c.r, old.g + c.g, old.b + c.b)
            }
        }
        guard let top = bins.values.max(by: { $0.count < $1.count }) else { return PixelImage.Color(r: 0, g: 0, b: 0) }
        return PixelImage.Color(r: top.r / top.count, g: top.g / top.count, b: top.b / top.count)
    }

    /// Is something dark on top of this cell? A cat leaves its corners free, except for the tip of an ear.
    static func isCovered(in image: PixelImage, x: Double, y: Double, half: Double, color: PixelImage.Color) -> Bool {
        func isDark(_ dx: Double, _ dy: Double, atLeast part: Double) -> Bool {
            var dark = 0, total = 0
            for ax in stride(from: 0.74, through: 0.86, by: 0.03) {
                for ay in stride(from: 0.74, through: 0.86, by: 0.03) {
                    let px = Int((x + half * dx * ax).rounded()), py = Int((y + half * dy * ay).rounded())
                    guard px >= 0, py >= 0, px < image.width, py < image.height else { continue }
                    total += 1
                    if image.color(px, py).brightest * 10 < color.brightest * 7 { dark += 1 }
                }
            }
            return Double(dark) > part * Double(total)
        }
        let ears = [isDark(-1, -1, atLeast: 0.5), isDark(1, -1, atLeast: 0.5)], chin = [isDark(-1, 1, atLeast: 0.2), isDark(1, 1, atLeast: 0.2)]
        return chin.contains(true) || !ears.contains(false) || edgeColor(of: image, x: x, y: y, half: half).brightest * 10 < color.brightest * 7
    }

    /// Cats are mostly black and crosses mostly white.
    static func mark(in image: PixelImage, x: Double, y: Double, side: Double) -> SeenBoard.Mark {
        var dark = 0, light = 0, total = 0
        let reach = side * 0.3
        for py in Int((y - reach).rounded())...Int(y + reach) {
            for px in Int((x - reach).rounded())...Int(x + reach) where px >= 0 && py >= 0 && px < image.width && py < image.height {
                let c = image.color(px, py)
                total += 1
                if c.brightest < 85 { dark += 1 }
                if c.darkest > 225 { light += 1 }
            }
        }
        guard total > 0 else { return .empty }
        return Double(dark) / Double(total) > 0.15 ? .cat : Double(light) / Double(total) > 0.12 ? .cross : .empty
    }

    // MARK: - Colours into regions

    /// Splits the cells into exactly `count` colours, or nil if they are not clearly apart.
    private static func group(_ colors: [PixelImage.Color], into count: Int) -> [Int]? {
        typealias Lab = (Double, Double, Double)
        func distance(_ a: Lab, _ b: Lab) -> Double { ((a.0 - b.0) * (a.0 - b.0) + (a.1 - b.1) * (a.1 - b.1) + (a.2 - b.2) * (a.2 - b.2)).squareRoot() }
        var groups: [(cells: [Int], lab: Lab)] = []
        for (cell, color) in colors.enumerated() {
            let lab = color.lab
            if let same = groups.firstIndex(where: { distance($0.lab, lab) < 1.5 }) { groups[same].cells.append(cell) } else { groups.append(([cell], lab)) }
        }
        var widestMerge = 0.0, gap = Double.infinity
        while groups.count > 1 {
            var best = (a: 0, b: 1, distance: Double.infinity)
            for a in groups.indices { for b in groups.indices.dropFirst(a + 1) { let d = distance(groups[a].lab, groups[b].lab); if d < best.distance { best = (a, b, d) } } }
            if groups.count <= count { gap = best.distance; break }
            widestMerge = max(widestMerge, best.distance)
            let (p, q) = (groups[best.a], groups[best.b]), (u, w) = (Double(p.cells.count), Double(q.cells.count))
            groups[best.a] = (p.cells + q.cells, ((p.lab.0 * u + q.lab.0 * w) / (u + w), (p.lab.1 * u + q.lab.1 * w) / (u + w), (p.lab.2 * u + q.lab.2 * w) / (u + w)))
            groups.remove(at: best.b)
        }
        guard groups.count == count, gap >= widestMerge * 1.2 else { return nil }
        var regions = [Int](repeating: 0, count: colors.count)
        for (region, group) in groups.enumerated() { for cell in group.cells { regions[cell] = region } }
        return regions
    }
}
