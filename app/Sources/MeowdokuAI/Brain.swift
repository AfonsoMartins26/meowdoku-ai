import Foundation
import MeowdokuCore

/// Talks to the neural networks, which run in Python (`neural_network/brain.py`).
/// Questions and answers are single lines of JSON.
@MainActor
final class Brain {
    struct Plan { let cells: [Int]; let sure: [Double]; let ideas: Int }
    struct Opinion { let movesOn: Double; let word: String }
    struct WayOut { let x: Double, y: Double, sure: Double, isSkip: Bool, hasLabel: Bool }
    enum News { case studiedLevel(again: Bool), studiedMistake, resting, stopped }

    /// Called whenever something happens while it studies.
    var onNews: (News) -> Void = { _ in }
    private(set) var isRunning = false

    private let process = Process(), input = Pipe(), output = Pipe()
    private var waiting: [Int: CheckedContinuation<[String: Any], Never>] = [:]
    private var nextID = 1
    private var unfinished = Data()

    /// - Parameter memory: folder in which it keeps what it learns.
    init(memory: URL) throws {
        guard let resources = Bundle.main.resourceURL else { throw CocoaError(.fileNoSuchFile) }
        let python = resources.appendingPathComponent("python/bin/python3"), script = resources.appendingPathComponent("neural_network/brain.py")
        guard FileManager.default.isExecutableFile(atPath: python.path), FileManager.default.fileExists(atPath: script.path) else { throw CocoaError(.fileNoSuchFile) }
        process.executableURL = python
        process.arguments = ["-s", "-u", script.path, "--models", resources.appendingPathComponent("models").path,
                             "--tool", resources.appendingPathComponent("puzzle-generator").path, "--memory", memory.path]
        process.environment = ["PATH": "/usr/bin:/bin", "HOME": NSHomeDirectory(), "TMPDIR": NSTemporaryDirectory(), "PYTHONDONTWRITEBYTECODE": "1", "LANG": "en_US.UTF-8"]
        process.standardInput = input
        process.standardOutput = output
        try? FileManager.default.createDirectory(at: memory, withIntermediateDirectories: true)
        let log = memory.appendingPathComponent("brain.log")
        FileManager.default.createFile(atPath: log.path, contents: nil)
        process.standardError = try? FileHandle(forWritingTo: log)
        output.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            Task { @MainActor in self?.received(data) }
        }
        process.terminationHandler = { [weak self] _ in Task { @MainActor in self?.stopped() } }
        try process.run()
        isRunning = true
    }

    func stop() {
        try? input.fileHandleForWriting.close()
        process.terminate()
    }

    // MARK: - Questions

    /// Does it already have weights learned in an earlier session?
    func hasLearned() async -> Bool { await ask(["do": "hello"])["has_learned"] as? Bool ?? false }

    /// How the network would solve this board, or nil if it can't yet.
    func plan(for board: Board, patience: Int = 3) async -> Plan? {
        let answer = await ask(["do": "plan", "size": board.size, "regions": board.regions, "patience": patience])
        guard let plan = answer["plan"] as? [String: Any], let cells = plan["cells"] as? [Int], let sure = plan["sure"] as? [Double], let ideas = plan["ideas"] as? Int, cells.count == board.size, sure.count == cells.count else { return nil }
        return Plan(cells: cells, sure: sure, ideas: ideas)
    }

    /// What the button network thinks of each of these pieces of the screen.
    func opinions(of boxes: [PixelImage.Box], in image: PixelImage) async -> [Opinion] {
        if boxes.isEmpty { return [] }
        let answer = await ask(["do": "look", "buttons": boxes.map { Self.describe($0, in: image) }])
        return (answer["opinions"] as? [[String: Any]] ?? []).map { Opinion(movesOn: $0["moves_on"] as? Double ?? 0, word: $0["word"] as? String ?? "") }
    }

    /// The X or the "skip" symbol of an ad, if there is one in these corners of the screen.
    func wayOut(in corners: [PixelImage.Box], of image: PixelImage) async -> WayOut? {
        let answer = await ask(["do": "find_close", "corners": corners.map { Self.describe($0, in: image) }])
        let found = zip(corners, answer["found"] as? [Any] ?? []).compactMap { corner, found -> WayOut? in
            guard let found = found as? [String: Any], let x = found["x"] as? Double, let y = found["y"] as? Double, let sure = found["sure"] as? Double else { return nil }
            return WayOut(x: corner.x + x, y: corner.y + y, sure: sure, isSkip: found["what"] as? String == "skip", hasLabel: found["labelled"] as? Bool ?? false)
        }
        return found.max { $0.sure < $1.sure }
    }

    // MARK: - Lessons

    /// - Parameter hard: the network did not get this level right at once, so it deserves more time.
    func study(_ puzzle: Puzzle, hard: Bool, again: Bool = false) {
        let cats = Set(puzzle.catCells)
        send(["do": "study", "size": puzzle.board.size, "regions": puzzle.board.regions, "cats": (0..<puzzle.board.cellCount).map { cats.contains($0) ? 1 : 0 }, "hard": hard, "again": again])
    }

    /// The person pressed this button and it moved the game on.
    func learnButton(_ box: PixelImage.Box, in image: PixelImage) { send(["do": "learn_button", "button": Self.describe(box, in: image)]) }

    // MARK: - The conversation

    private static func describe(_ box: PixelImage.Box, in image: PixelImage) -> [String: Any] {
        let left = min(image.width - 1, max(0, Int(box.x.rounded()))), top = min(image.height - 1, max(0, Int(box.y.rounded())))
        let right = max(left + 1, min(image.width, Int((box.x + box.width).rounded()))), bottom = max(top + 1, min(image.height, Int((box.y + box.height).rounded())))
        var rgb = Data(capacity: (right - left) * (bottom - top) * 3)
        for y in top..<bottom { for x in left..<right { let c = image.color(x, y); rgb.append(contentsOf: [UInt8(c.r), UInt8(c.g), UInt8(c.b)]) } }
        return ["width": right - left, "height": bottom - top, "rgb": rgb.base64EncodedString()]
    }

    private func ask(_ question: [String: Any]) async -> [String: Any] {
        guard isRunning else { return [:] }
        let id = nextID
        nextID += 1
        return await withCheckedContinuation { continuation in
            waiting[id] = continuation
            send(question.merging(["id": id]) { $1 })
        }
    }

    private func send(_ message: [String: Any]) {
        guard isRunning, let line = try? JSONSerialization.data(withJSONObject: message) else { return }
        try? input.fileHandleForWriting.write(contentsOf: line + Data([0x0A]))
    }

    private func received(_ data: Data) {
        unfinished += data
        while let end = unfinished.firstIndex(of: 0x0A) {
            let line = unfinished[unfinished.startIndex..<end]
            unfinished = Data(unfinished[unfinished.index(after: end)...])
            guard let message = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else { continue }
            if let id = message["id"] as? Int { waiting.removeValue(forKey: id)?.resume(returning: message); continue }
            switch message["event"] as? String {
            case "studied_level": onNews(.studiedLevel(again: message["again"] as? Bool ?? false))
            case "studied_mistake": onNews(.studiedMistake)
            case "resting": onNews(.resting)
            default: break
            }
        }
    }

    private func stopped() {
        guard isRunning else { return }
        isRunning = false
        output.fileHandleForReading.readabilityHandler = nil
        waiting.values.forEach { $0.resume(returning: [:]) }
        waiting = [:]
        onNews(.stopped)
    }
}
