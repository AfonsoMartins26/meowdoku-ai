/// A Meowdoku board: `size` × `size` cells, each one belonging to a coloured region.
///
/// The rules: exactly one cat per row, per column and per region, and two cats
/// never touch, not even diagonally.
public struct Board: Codable, Hashable, Sendable {
    public let size: Int
    /// Region (colour) of each cell, row by row.
    public let regions: [Int]

    public init(size: Int, regions: [Int]) {
        precondition(regions.count == size * size)
        self.size = size
        self.regions = regions
    }

    public var cellCount: Int { size * size }
    public func row(_ cell: Int) -> Int { cell / size }
    public func column(_ cell: Int) -> Int { cell % size }

    /// Can these two cells not both hold a cat?
    public func conflict(_ a: Int, _ b: Int) -> Bool {
        let rows = abs(row(a) - row(b)), columns = abs(column(a) - column(b))
        return rows == 0 || columns == 0 || regions[a] == regions[b] || (rows < 2 && columns < 2)
    }

    /// Does this solution (the column of the cat in each row) follow every rule?
    public func isSolved(by columns: [Int]) -> Bool {
        guard columns.count == size, Set(columns).count == size else { return false }
        guard Set(columns.enumerated().map { regions[$0.offset * size + $0.element] }).count == size else { return false }
        return zip(columns, columns.dropFirst()).allSatisfy { abs($0 - $1) > 1 }
    }

    public func neighbours(of cell: Int) -> [Int] {
        let r = row(cell), c = column(cell)
        return (max(0, r - 1)...min(size - 1, r + 1)).flatMap { y in
            (max(0, c - 1)...min(size - 1, c + 1)).map { y * size + $0 }
        }.filter { $0 != cell }
    }
}

/// A board together with its only solution.
public struct Puzzle: Codable, Hashable, Sendable {
    public let board: Board
    /// Column of the cat in each row.
    public let solution: [Int]

    public init(board: Board, solution: [Int]) {
        self.board = board
        self.solution = solution
    }

    public var catCells: [Int] { solution.enumerated().map { $0.offset * board.size + $0.element } }

    /// The same puzzle rotated or mirrored, in one of 8 ways.
    public func transformed(_ way: Int) -> Puzzle {
        let n = board.size
        var regions = [Int](repeating: 0, count: n * n), solution = [Int](repeating: 0, count: n)
        for r in 0..<n {
            for c in 0..<n {
                var (y, x) = (r, c)
                for _ in 0..<(way & 3) { (y, x) = (x, n - 1 - y) }
                if way & 4 != 0 { x = n - 1 - x }
                regions[y * n + x] = board.regions[r * n + c]
                if self.solution[r] == c { solution[y] = x }
            }
        }
        return Puzzle(board: Board(size: n, regions: regions), solution: solution)
    }
}

/// What the player knows about a cell.
public enum CellState: UInt8, Sendable {
    case free = 0
    case cat = 1
    /// A cat was tried here and it was wrong.
    case wrong = 2
}
