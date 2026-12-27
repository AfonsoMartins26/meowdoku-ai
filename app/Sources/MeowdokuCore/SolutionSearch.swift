/// Exact search for solutions of a board.
///
/// It never plays. It is only used to build puzzles that have a single solution and
/// to notice when a board was read wrongly from the screen (it would have several).
public final class SolutionSearch {
    private let size: Int
    // Plain memory that is reused between searches: puzzles need thousands of them.
    private let regions: UnsafeMutablePointer<Int>              // -1 for cells that belong to no region yet
    private let regionColumns: UnsafeMutablePointer<UInt32>     // [region * size + row] -> columns of that region
    private let open: UnsafeMutablePointer<UInt32>              // [depth * size + row] -> columns still possible
    private let columns: UnsafeMutablePointer<Int>
    private let regionDone: UnsafeMutablePointer<Bool>
    private var excluded: [Int]?
    private var stepsLeft = 0
    /// The last search stopped before the end, so its answer means nothing.
    public private(set) var gaveUp = false

    public init(size: Int) {
        precondition(size <= 32)
        self.size = size
        regions = .allocate(capacity: size * size)
        regionColumns = .allocate(capacity: size * size)
        open = .allocate(capacity: size * (size + 1))
        columns = .allocate(capacity: size)
        regionDone = .allocate(capacity: size)
    }

    deinit {
        regions.deallocate(); regionColumns.deallocate(); open.deallocate(); columns.deallocate(); regionDone.deallocate()
    }

    /// Finds a solution, or nil if there is none.
    /// - Parameters:
    ///   - excluding: a solution that does not count.
    ///   - fixedCell: only accept solutions with a cat in this cell.
    ///   - maxSteps: gives up after this many. A few huge boards would take hours.
    public func find(_ cellRegions: [Int], excluding: [Int]? = nil, fixedCell: Int? = nil, maxSteps: Int = 100_000) -> [Int]? {
        excluded = excluding
        (stepsLeft, gaveUp) = (maxSteps, false)
        regionColumns.update(repeating: 0, count: size * size)
        open.update(repeating: 0, count: size)
        columns.update(repeating: -1, count: size)
        regionDone.update(repeating: false, count: size)
        for cell in 0..<size * size {
            regions[cell] = cellRegions[cell]
            if cellRegions[cell] < 0 { continue }
            regionColumns[cellRegions[cell] * size + cell / size] |= 1 << UInt32(cell % size)
            open[cell / size] |= 1 << UInt32(cell % size)
        }
        if let fixedCell {
            let row = fixedCell / size, region = regions[fixedCell]
            for r in 0..<size { regionColumns[region * size + r] = 0 }
            regionColumns[region * size + row] = 1 << UInt32(fixedCell % size)
            open[row] = 1 << UInt32(fixedCell % size)
        }
        return place(depth: 0) ? (0..<size).map { columns[$0] } : nil
    }

    /// Is this the only solution of the board?
    public static func isOnlySolution(_ solution: [Int], of board: Board) -> Bool {
        SolutionSearch(size: board.size).find(board.regions, excluding: solution, maxSteps: 3_000_000) == nil
    }

    private func place(depth: Int) -> Bool {
        if depth == size {
            guard let excluded else { return true }
            return (0..<size).contains { columns[$0] != excluded[$0] }
        }
        if stepsLeft == 0 { gaveUp = true; return false }
        stepsLeft -= 1
        let base = depth * size
        // take the row or the region with the fewest cells left, so dead ends show up early
        var fewest = Int.max, bestRow = -1, bestRegion = -1
        for r in 0..<size where columns[r] < 0 {
            let count = open[base + r].nonzeroBitCount
            if count < fewest { fewest = count; bestRow = r }
        }
        for g in 0..<size where !regionDone[g] && fewest > 1 {
            var count = 0
            for r in 0..<size where columns[r] < 0 { count += (open[base + r] & regionColumns[g * size + r]).nonzeroBitCount }
            if count < fewest { fewest = count; bestRegion = g }
        }
        if fewest == 0 { return false }

        for row in bestRegion < 0 ? bestRow..<bestRow + 1 : 0..<size where columns[row] < 0 {
            var candidates = open[base + row]
            if bestRegion >= 0 { candidates &= regionColumns[bestRegion * size + row] }
            while candidates != 0 {
                let column = candidates.trailingZeroBitCount
                candidates &= candidates - 1
                let region = regions[row * size + column], bit = UInt32(1) << UInt32(column)
                let next = base + size
                for r in 0..<size { open[next + r] = open[base + r] & ~(bit | regionColumns[region * size + r]) }
                let near = bit | (bit << 1) | (bit >> 1)
                if row > 0 { open[next + row - 1] &= ~near }
                if row < size - 1 { open[next + row + 1] &= ~near }
                columns[row] = column
                regionDone[region] = true
                if place(depth: depth + 1) { return true }
                if gaveUp { return false }
                columns[row] = -1
                regionDone[region] = false
            }
        }
        return false
    }
}
