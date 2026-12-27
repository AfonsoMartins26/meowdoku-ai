/// Makes puzzles of any size that have exactly one solution.
public enum PuzzleGenerator {
    public static func make(size: Int, using random: inout SeededRandom) -> Puzzle {
        let search = SolutionSearch(size: size), sides = (0..<size * size).map { Self.sides(of: $0, size: size) }
        while true {
            let solution = randomSolution(size: size, using: &random)
            // small boards mix two styles of region, to give the network more variety
            let careful = size > 10 || random.unit() < 0.3
            var regions = growRegions(size: size, solution: solution, keepUnique: careful, search: search, sides: sides, using: &random)
            for _ in 0..<60 * size {
                guard let other = search.find(regions, excluding: solution) else {
                    if search.gaveUp { break } // too hard to check: start another one
                    // shuffle the region numbers so they do not give away the row of the cat
                    let names = Array(0..<size).shuffled(using: &random)
                    return Puzzle(board: Board(size: size, regions: regions.map { names[$0] }), solution: solution)
                }
                // break the extra solution: hand one of its cells to a neighbouring region
                var swaps: [(cell: Int, region: Int)] = []
                for row in 0..<size where other[row] != solution[row] {
                    let cell = row * size + other[row]
                    guard isConnected(size: size, regions: regions, region: regions[cell], without: cell) else { continue }
                    for next in sides[cell] where regions[next] != regions[cell] { swaps.append((cell, regions[next])) }
                }
                guard let swap = swaps.randomElement(using: &random) else { break }
                regions[swap.cell] = swap.region
            }
        }
    }

    /// One cat per row and column, with cats in neighbouring rows at least two columns apart.
    static func randomSolution(size: Int, using random: inout SeededRandom) -> [Int] {
        var columns: [Int] = []
        func fill(_ random: inout SeededRandom) -> Bool {
            if columns.count == size { return true }
            for column in (0..<size).shuffled(using: &random) where !columns.contains(column) {
                if let last = columns.last, abs(last - column) < 2 { continue }
                columns.append(column)
                if fill(&random) { return true }
                columns.removeLast()
            }
            return false
        }
        _ = fill(&random)
        return columns
    }

    /// Grows one region from each cat, a cell at a time. With `keepUnique`, a cell only
    /// joins a region if that does not create another solution.
    static func growRegions(size: Int, solution: [Int], keepUnique: Bool, search: SolutionSearch, sides: [[Int]], using random: inout SeededRandom) -> [Int] {
        var regions = [Int](repeating: -1, count: size * size), refused = [UInt32](repeating: 0, count: size * size)
        let weights = (0..<size).map { _ in 0.15 + random.unit() }
        for (row, column) in solution.enumerated() { regions[row * size + column] = row }
        var left = size * size - size, careful = keepUnique
        var border: [(cell: Int, region: Int)] = []
        while left > 0 {
            border.removeAll(keepingCapacity: true)
            var total: Float = 0
            for cell in 0..<size * size where regions[cell] < 0 {
                for next in sides[cell] where regions[next] >= 0 && refused[cell] & (1 << UInt32(regions[next])) == 0 {
                    border.append((cell, regions[next]))
                    total += weights[regions[next]]
                }
            }
            if border.isEmpty { // whatever is left goes in at random and gets repaired later
                refused = refused.map { _ in 0 }
                careful = false
                continue
            }
            var pick = random.unit() * total, k = 0
            while k < border.count - 1 { pick -= weights[border[k].region]; if pick <= 0 { break }; k += 1 }
            let (cell, region) = border[k]
            regions[cell] = region
            if careful, search.find(regions, fixedCell: cell, maxSteps: 5000) != nil || search.gaveUp {
                regions[cell] = -1
                refused[cell] |= 1 << UInt32(region)
            } else {
                left -= 1
            }
        }
        return regions
    }

    static func sides(of cell: Int, size: Int) -> [Int] {
        var out: [Int] = []
        if cell >= size { out.append(cell - size) }
        if cell < size * (size - 1) { out.append(cell + size) }
        if cell % size > 0 { out.append(cell - 1) }
        if cell % size < size - 1 { out.append(cell + 1) }
        return out
    }

    /// Is the region still in one piece, optionally after taking one cell away?
    public static func isConnected(size: Int, regions: [Int], region: Int, without removed: Int = -1) -> Bool {
        let cells = regions.indices.filter { regions[$0] == region && $0 != removed }
        guard let first = cells.first else { return false }
        var seen: Set<Int> = [first], stack = [first]
        while let cell = stack.popLast() {
            for next in sides(of: cell, size: size) where next != removed && regions[next] == region && seen.insert(next).inserted { stack.append(next) }
        }
        return seen.count == cells.count
    }
}
