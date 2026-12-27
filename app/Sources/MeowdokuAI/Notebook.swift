import Foundation
import MeowdokuCore

/// What the AI has lived through, kept in Application Support so it survives closing the app.
/// (The weights it learns are saved in the same folder by the Python side.)
struct Notebook {
    struct Progress: Codable { var levelsSeen = 0, firstTry = 0, levelsStudied = 0, mistakesStudied = 0 }

    static let folder = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Meowdoku AI")

    var progress: Progress { didSet { save(progress, "progress.json") } }
    var levels: [Puzzle] { didSet { save(levels, "levels.json") } }
    var taughtTaps: [TaughtTap] { didSet { save(taughtTaps, "taught_taps.json") } }

    init() {
        try? FileManager.default.createDirectory(at: Self.folder, withIntermediateDirectories: true)
        progress = Self.load("progress.json") ?? Progress()
        levels = Self.load("levels.json") ?? []
        taughtTaps = Self.load("taught_taps.json") ?? []
    }

    private static func load<T: Decodable>(_ name: String) -> T? {
        (try? Data(contentsOf: folder.appendingPathComponent(name))).flatMap { try? JSONDecoder().decode(T.self, from: $0) }
    }

    private func save(_ value: some Encodable, _ name: String) {
        try? JSONEncoder().encode(value).write(to: Self.folder.appendingPathComponent(name), options: .atomic)
    }
}
