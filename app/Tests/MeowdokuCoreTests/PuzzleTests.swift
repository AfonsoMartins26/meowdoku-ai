import XCTest
@testable import MeowdokuCore

final class PuzzleTests: XCTestCase {
    /// Counts solutions the slow and obvious way, to check the clever search.
    private func solutions(of board: Board) -> Int {
        var found = 0, columns: [Int] = []
        func place() {
            if columns.count == board.size { found += 1; return }
            for column in 0..<board.size {
                let cell = columns.count * board.size + column
                if columns.enumerated().contains(where: { board.conflict($0.offset * board.size + $0.element, cell) }) { continue }
                columns.append(column); place(); columns.removeLast()
            }
        }
        place()
        return found
    }

    func testEveryPuzzleHasExactlyOneSolution() {
        var random = SeededRandom(seed: 1)
        for size in 5...9 {
            for _ in 0..<20 {
                let puzzle = PuzzleGenerator.make(size: size, using: &random)
                XCTAssertTrue(puzzle.board.isSolved(by: puzzle.solution))
                XCTAssertEqual(solutions(of: puzzle.board), 1)
                for region in 0..<size { XCTAssertTrue(PuzzleGenerator.isConnected(size: size, regions: puzzle.board.regions, region: region)) }
            }
        }
    }

    func testBigBoards() {
        var random = SeededRandom(seed: 2)
        for size in [12, 14, 16] {
            let puzzle = PuzzleGenerator.make(size: size, using: &random)
            XCTAssertTrue(puzzle.board.isSolved(by: puzzle.solution))
            XCTAssertTrue(SolutionSearch.isOnlySolution(puzzle.solution, of: puzzle.board))
        }
    }

    func testTurningAPuzzleKeepsItsSolution() {
        var random = SeededRandom(seed: 3)
        let puzzle = PuzzleGenerator.make(size: 7, using: &random)
        for way in 0..<8 {
            let turned = puzzle.transformed(way)
            XCTAssertTrue(turned.board.isSolved(by: turned.solution))
        }
    }
}
