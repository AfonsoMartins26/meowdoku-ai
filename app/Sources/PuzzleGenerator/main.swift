// Writes puzzles for training and for practice.
//
// Usage: puzzle-generator <size> <count> <seed> <file>
// Each puzzle takes size*size bytes of regions followed by size bytes of solution.
import Foundation
import MeowdokuCore

let arguments = CommandLine.arguments
guard arguments.count == 5, let size = Int(arguments[1]), let count = Int(arguments[2]), let seed = UInt64(arguments[3]) else {
    print("usage: puzzle-generator <size> <count> <seed> <file>")
    exit(1)
}
let start = Date(), workers = max(1, ProcessInfo.processInfo.activeProcessorCount - 2)
var parts = [Data](repeating: Data(), count: workers)
let lock = NSLock()
DispatchQueue.concurrentPerform(iterations: workers) { worker in
    var random = SeededRandom(seed: seed &* 1_000_003 &+ UInt64(worker)), data = Data()
    for _ in 0..<count / workers + (worker < count % workers ? 1 : 0) {
        let puzzle = PuzzleGenerator.make(size: size, using: &random)
        data.append(contentsOf: (puzzle.board.regions + puzzle.solution).map(UInt8.init))
    }
    lock.withLock { parts[worker] = data }
}
try parts.reduce(Data(), +).write(to: URL(fileURLWithPath: arguments[4]))
print("\(size)x\(size): \(count) puzzles in \(String(format: "%.1f", Date().timeIntervalSince(start))) s")
