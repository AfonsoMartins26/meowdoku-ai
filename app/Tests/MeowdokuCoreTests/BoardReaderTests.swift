import XCTest
@testable import MeowdokuCore

final class BoardReaderTests: XCTestCase {
    private static let palette: [(Int, Int, Int)] = [
        (228, 73, 134), (75, 209, 200), (248, 128, 159), (175, 109, 67), (255, 160, 236), (255, 198, 67), (193, 193, 229), (144, 193, 232), (185, 238, 154), (163, 134, 226),
        (92, 182, 229), (255, 167, 101), (60, 120, 60), (120, 40, 60), (40, 60, 140), (200, 200, 60), (90, 90, 90), (230, 60, 30), (20, 140, 130), (140, 100, 160),
    ]

    /// Draws a board the way the game does: coloured squares with white gaps, black cats and white crosses.
    private func draw(_ puzzle: Puzzle, cats: Set<Int>, crosses: Set<Int>) -> PixelImage {
        let width = 631, height = 940, n = puzzle.board.size
        var bytes = [UInt8](repeating: 255, count: width * height * 4)
        func fill(_ x: Int, _ y: Int, _ c: (Int, Int, Int)) { let i = (y * width + x) * 4; (bytes[i], bytes[i + 1], bytes[i + 2]) = (UInt8(c.0), UInt8(c.1), UInt8(c.2)) }
        for y in 0..<height { for x in 0..<width { fill(x, y, (246, 242, 236)) } }
        let side = 540.0 / Double(n), left = 45.0, top = 260.0
        for y in 250..<810 { for x in 35..<595 { fill(x, y, (255, 255, 255)) } }
        for cell in 0..<n * n {
            let x0 = left + Double(cell % n) * side, y0 = top + Double(cell / n) * side, inner = side * 0.92
            for y in Int(y0)..<Int(y0 + inner) {
                for x in Int(x0)..<Int(x0 + inner) {
                    let dx = (Double(x) - x0) / inner - 0.5, dy = (Double(y) - y0) / inner - 0.5
                    if cats.contains(cell), dx * dx + dy * dy < 0.12 { fill(x, y, (28, 28, 32)) }
                    else if crosses.contains(cell), max(abs(dx), abs(dy)) < 0.3, abs(abs(dx) - abs(dy)) < 0.09 { fill(x, y, (255, 255, 255)) }
                    else { fill(x, y, Self.palette[puzzle.board.regions[cell]]) }
                }
            }
        }
        return PixelImage(width: width, height: height, bytes: bytes)
    }

    func testReadsBoardsOfManySizes() throws {
        var random = SeededRandom(seed: 4)
        for size in [5, 8, 11, 15, 20] {
            let puzzle: Puzzle
            if size < 16 { puzzle = PuzzleGenerator.make(size: size, using: &random) } else {
                // the reader does not care whether the solution is unique, and these are slow to make
                let solution = PuzzleGenerator.randomSolution(size: size, using: &random)
                let regions = PuzzleGenerator.growRegions(size: size, solution: solution, keepUnique: false, search: SolutionSearch(size: size), sides: (0..<size * size).map { PuzzleGenerator.sides(of: $0, size: size) }, using: &random)
                puzzle = Puzzle(board: Board(size: size, regions: regions), solution: solution)
            }
            let cats = Set(puzzle.catCells.prefix(size / 2)), crosses = Set((0..<size).map { $0 * size + (puzzle.solution[$0] + 2) % size }).subtracting(cats)
            let seen = try BoardReader.read(draw(puzzle, cats: cats, crosses: crosses)).get()
            XCTAssertEqual(seen.board.size, size)
            XCTAssertEqual(Set(seen.catCells), cats)
            // same regions, whatever number each one got
            let pairs = Set(zip(puzzle.board.regions, seen.board.regions).map { [$0, $1] })
            XCTAssertEqual(pairs.count, size, "regions of a \(size)x\(size) board")
        }
    }

    /// The game shows dark messages over the board ("Hard level!"). They once passed for a cat.
    func testADarkMessageIsNotACat() throws {
        var random = SeededRandom(seed: 9)
        let puzzle = PuzzleGenerator.make(size: 8, using: &random), cat = puzzle.catCells[0]
        let empty = draw(puzzle, cats: [], crosses: []), seen = try BoardReader.read(empty).get()
        var covered = empty.bytes
        for y in 300..<700 { for x in 35..<595 { for c in 0..<3 { let i = (y * empty.width + x) * 4 + c; covered[i] = UInt8(Double(covered[i]) * 0.2) } } }
        let message = PixelImage(width: empty.width, height: empty.height, bytes: covered)
        for cell in 0..<64 { XCTAssertNotEqual(seen.mark(in: message, at: cell), .cat, "cell \(cell)") }
        XCTAssertEqual(seen.mark(in: draw(puzzle, cats: [cat], crosses: []), at: cat), .cat)
    }

    /// Some ads have no X, just a small button that says "Close".
    func testFindsSmallButtonsInTheCorners() {
        let width = 631, height = 940
        var bytes = [UInt8](repeating: 230, count: width * height * 4)
        for y in 55..<83 { for x in 16..<86 where !(x > 34 && x < 68 && y > 63 && y < 75 && x % 5 < 2) { for c in 0..<3 { bytes[(y * width + x) * 4 + c] = 252 } } }
        let found = ScreenNavigator.smallButtons(in: PixelImage(width: width, height: height, bytes: bytes))
        XCTAssertEqual(found.count, 1)
        XCTAssertEqual(found.first?.midX ?? 0, 51, accuracy: 1)
        XCTAssertEqual(found.first?.midY ?? 0, 69, accuracy: 1)
    }

    /// A lesson on a black loading screen must not be repeated on every dark ad.
    func testDarkScreensAreNotAllTheSame() {
        func screen(_ light: (Int) -> Int) -> [UInt8] { (0..<12 * 18 * 3).map { UInt8(light($0 / 3)) } }
        let loading = screen { $0 == 100 ? 40 : 0 }, darkAd = screen { (90..<100).contains($0) ? 160 : 3 }, ranking = screen { $0 % 12 < 6 ? 30 : 200 }
        XCTAssertFalse(ScreenNavigator.isSameScreen(loading, darkAd))
        XCTAssertFalse(ScreenNavigator.isSameScreen(loading, loading), "there is nothing on it to remember")
        XCTAssertTrue(ScreenNavigator.isSameScreen(ranking, ranking.map { $0 + 3 }))
        XCTAssertFalse(ScreenNavigator.isSameScreen(ranking, darkAd))
    }

    func testNoBoard() {
        let blank = PixelImage(width: 300, height: 400, bytes: [UInt8](repeating: 200, count: 300 * 400 * 4))
        guard case .failure(.noBoard) = BoardReader.read(blank) else { return XCTFail("saw a board that is not there") }
    }
}
