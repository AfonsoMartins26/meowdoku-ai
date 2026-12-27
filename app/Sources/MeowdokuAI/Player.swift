import Foundation
import MeowdokuCore
import SwiftUI

/// Plays the real game: looks at the window, asks the network what to do, taps, and checks.
@MainActor
final class Player: ObservableObject {
    /// Things that get in the way for a while. The AI waits and then goes on with the same level.
    private enum Interruption {
        case elsewhere, covered, gone, notAllowed
        var explanation: String {
            switch self {
            case .elsewhere: "You are in another window. Go back to the game and I'll carry on."
            case .covered: "Another window is covering the game. Move it away and I'll carry on."
            case .gone: "I can't see the game window. I'll carry on when it's back."
            case .notAllowed: "The Accessibility permission is missing."
            }
        }
        init(_ problem: GameWindow.TapProblem) {
            switch problem { case .elsewhere: self = .elsewhere; case .covered: self = .covered; case .gone: self = .gone; case .notAllowed: self = .notAllowed }
        }
    }

    // What the panel shows
    @Published private(set) var title = "Waking up the network…"
    @Published private(set) var detail = ""
    @Published private(set) var needsSetup = false
    @Published private(set) var gameIsOpen = false
    @Published private(set) var permissions = Permissions.Status(canSee: false, canTap: false)
    @Published private(set) var board: SeenBoard?
    @Published private(set) var plannedCells: Set<Int> = []
    @Published private(set) var targetCell: Int?
    @Published private(set) var isPlaying = false
    @Published private(set) var isAsked = false
    @Published private(set) var isStudying = false
    @Published private(set) var levelsSolved = 0
    @Published private(set) var notebook = Notebook()
    @Published var isFast = false
    @Published private(set) var playsAlways = false

    // The brain
    private let brain: Brain

    // Where it is in the current level
    private var lastBoard: Board?
    private var finishedBoard: Board?                              // already dealt with: do not start again
    private var currentPlan: (board: Board, plan: Brain.Plan?)?
    private var studiedBoards: Set<Board> = []
    private var unclearSince: Date?, completeSince: Date?
    private var blocked: (board: Board, since: Date)?              // something is on top of the board
    private var interruptedAt: Date?

    // Where it is between levels
    private struct PastTap { let screen: [UInt8], x: Double, y: Double, at: Date }
    private struct Lesson { let tap: TaughtTap, button: PixelImage.Box?, image: PixelImage, at: Date }
    private var lastScreen: [UInt8] = []
    private var lastButtons: [PixelImage.Box] = []
    private var lastWayOut: Brain.WayOut?                          // the X of an ad, seen in the last look
    private var waitingForX: Date?                                 // since when an ad only offers "skip and open the store"
    private var pendingTap: PastTap?
    private var failedTaps: [PastTap] = []
    private var stuck: (since: Date, screen: [UInt8], image: PixelImage)?
    private var lessons: [Lesson] = []
    private var personTaps: [(x: Double, y: Double)] = []

    init() throws {
        brain = try Brain(memory: Notebook.folder)
        brain.onNews = { [weak self] in self?.heard($0) }
    }

    func start() {
        GameWindow.watchPersonTaps { [weak self] x, y in self?.personTaps.append((x, y)) }
        Task {
            // with no weights learned by this network yet, the levels already played are worth studying again
            if await !brain.hasLearned(), !notebook.levels.isEmpty {
                isStudying = true
                for level in notebook.levels.suffix(80) { brain.study(level, hard: false, again: true) }
            }
            while true {
                await lookOnce()
                try? await Task.sleep(for: .milliseconds(500))
            }
        }
    }

    // MARK: - Buttons of the panel

    func playOrStop() {
        if isPlaying || isAsked {
            (isPlaying, isAsked, playsAlways, interruptedAt) = (false, false, false, nil)
        } else {
            (isAsked, finishedBoard) = (true, nil)
        }
    }

    func togglePlaysAlways() {
        playsAlways.toggle()
        if playsAlways { finishedBoard = nil } else { (isAsked, interruptedAt) = (false, nil) }
    }

    // MARK: - One look at the game

    private func lookOnce() async {
        guard brain.isRunning else { return say("The network stopped working", "Reopen the app. The details are in brain.log.") }
        let game = GameWindow.find()
        permissions = Permissions.status
        gameIsOpen = game != nil
        needsSetup = game == nil || !permissions.isComplete
        guard let game, permissions.isComplete else {
            return say(game == nil ? "Open the game" : "Permissions needed", game == nil ? "" : "I keep checking whether I have them.")
        }
        guard let image = await game.capture() else { return say("I can't see the game", "") }
        let reading = await Task.detached { BoardReader.read(image) }.value
        let seen = try? reading.get(), now = Date(), isSteady = seen != nil && seen?.board == lastBoard
        lastBoard = seen?.board

        if case .failure(.unclearColors) = reading { unclearSince = unclearSince ?? now } else { unclearSince = nil }
        completeSince = seen?.isComplete == true ? completeSince ?? now : nil
        if let blocked, now.timeIntervalSince(blocked.since) > 9 || (seen != nil && seen?.board != blocked.board) { self.blocked = nil }

        let wantsToPlay = playsAlways || isAsked
        if wantsToPlay, !GameWindow.personIsHere { return pause(.elsewhere) }
        if wantsToPlay, let interruptedAt, now.timeIntervalSince(interruptedAt) < 1.5 { return }

        if let seen, seen.isComplete, isSteady, !studiedBoards.contains(seen.board) { await learnFromPerson(seen) }

        let nothingToPlay = seen == nil
            ? unclearSince.map { now.timeIntervalSince($0) > 2.5 } ?? true
            : blocked != nil || completeSince.map { now.timeIntervalSince($0) > 4 } ?? false
        if playsAlways, nothingToPlay {
            if seen == nil { board = nil }
            return await moveOn(image)
        }
        guard let seen else {
            board = nil
            return say("Waiting for a level", unclearSince == nil ? "Open a level in Meowdoku." : "I see a board, but I can't read it yet.")
        }
        if !seen.isComplete { lessonsWorked() }
        if seen.board == finishedBoard, !isAsked { return } // leave the last message on screen
        show(seen)
        if seen.isComplete { return say("This level is already solved", "") }
        if isSteady, wantsToPlay {
            (isAsked, isPlaying) = (false, true)
            await play(seen)
            isPlaying = false
        } else if !wantsToPlay {
            say("I see a \(seen.board.size)×\(seen.board.size) board", "Press Play and I'll place the cats.")
        }
    }

    // MARK: - Playing a level

    private func play(_ start: SeenBoard) async {
        let level = start.board, size = level.size
        if currentPlan?.board != level { // after a pause it carries on with the same plan
            say("Thinking…", "")
            currentPlan = (level, await brain.plan(for: level))
        }
        func giveUp(_ title: String, _ detail: String, keepGoing: Bool = false) {
            finishedBoard = level
            if !keepGoing { playsAlways = false }
            say(title, detail)
        }
        guard let plan = currentPlan?.plan else { return giveUp("I can't solve this one yet", "Solve it yourself: I'll watch and learn.", keepGoing: true) }
        let solution = plan.cells.sorted().map(level.column)
        guard level.isSolved(by: solution), await Task.detached(operation: { SolutionSearch.isOnlySolution(solution, of: level) }).value else { return giveUp("I didn't read this board well", "I'd rather not waste lives guessing.") }
        let cells = plan.cells
        guard Set(start.catCells).isSubset(of: cells) else { return giveUp("The cats on screen don't match my solution", "I won't risk playing like this.") }

        var placed = Set(start.catCells), checks = 0
        while placed.count < size {
            for (cell, sure) in zip(plan.cells, plan.sure) where !placed.contains(cell) {
                var worked = false
                for _ in 0..<3 where !worked {
                    guard isPlaying else { return say("Stopped", "Press Play to carry on.") }
                    show(start, placed: placed, planned: cells, target: cell)
                    let point = start.center(of: cell)
                    if let problem = await GameWindow.tap(x: point.x, y: point.y, times: 2) {
                        isAsked = true
                        return pause(Interruption(problem))
                    }
                    interruptedAt = nil
                    say("Cat in row \(level.row(cell) + 1), column \(level.column(cell) + 1)", "The network is \(String(format: "%.1f", floor(sure * 1000) / 10))% sure")
                    worked = await catAppeared(at: cell, in: start)
                    if worked { break }
                    // only tap again if the same board is still there, with nothing on top
                    guard let image = await GameWindow.find()?.capture(), let now = try? BoardReader.read(image).get(), now.board == level else {
                        worked = placed.count == size - 1 // that was the last cat and the board is gone: solved
                        break
                    }
                    worked = now.marks[cell] == .cat
                }
                guard worked else { // something must be covering the board
                    guard playsAlways else { return giveUp("The game didn't take the cat", "Is there an ad or a message on top?") }
                    blocked = (level, Date())
                    return say("Something is covering the board", "Looking for a way out.")
                }
                placed.insert(cell)
                show(start, placed: placed, planned: cells)
                try? await Task.sleep(for: .milliseconds(isFast ? 60 : 350))
            }
            placed.subtract(await missingCats(of: cells, in: start))
            checks += 1
            if placed.count < size, checks == 3 { return giveUp("The game didn't take every cat", "Is there an ad or a message on top?") }
        }
        levelsSolved += 1
        finishedBoard = level
        say("Level solved!", playsAlways ? "On to the next one." : "")
        study(Puzzle(board: level, solution: solution), ideas: plan.ideas)
    }

    private func catAppeared(at cell: Int, in board: SeenBoard) async -> Bool {
        for attempt in 0..<9 {
            try? await Task.sleep(for: .milliseconds(attempt > 0 ? 250 : isFast ? 150 : 350))
            if let image = await GameWindow.find()?.capture(), board.mark(in: image, at: cell) == .cat { return true }
        }
        return false
    }

    /// The game has the last word: which cats of the solution are still not on the screen?
    private func missingCats(of cells: [Int], in level: SeenBoard) async -> [Int] {
        var missing: [Int] = [], sameFor = 0, goneFor = 0
        for _ in 0..<20 {
            let image = await GameWindow.find()?.capture()
            let reading = await Task.detached { image.map(BoardReader.read) }.value
            if case .success(let now)? = reading, now.board == level.board {
                let still = cells.filter { now.marks[$0] != .cat }
                if still.isEmpty { return [] }
                (sameFor, goneFor) = (still == missing ? sameFor + 1 : 0, 0)
                missing = still
                if sameFor == 3 { return missing }  // not just an animation in front of a cat
            } else {
                (sameFor, goneFor) = (0, goneFor + 1)
                if goneFor == 8 { return [] }       // the board is gone, so the level is over
            }
            try? await Task.sleep(for: .milliseconds(250))
        }
        return missing
    }

    // MARK: - Learning

    private func study(_ puzzle: Puzzle, ideas: Int) {
        studiedBoards.insert(puzzle.board)
        notebook.progress.levelsSeen += 1
        if ideas == 1 { notebook.progress.firstTry += 1 }
        notebook.levels = (notebook.levels + [puzzle]).suffix(500)
        isStudying = true
        brain.study(puzzle, hard: ideas > 1)
    }

    /// A level the person solved by hand teaches as much as one it solved itself.
    private func learnFromPerson(_ seen: SeenBoard) async {
        studiedBoards.insert(seen.board)
        let solution = seen.catCells.sorted().map(seen.board.column)
        guard seen.board.isSolved(by: solution) else { return }
        study(Puzzle(board: seen.board, solution: solution), ideas: await brain.plan(for: seen.board, patience: 0)?.ideas ?? 99)
    }

    private func heard(_ news: Brain.News) {
        switch news {
        case .studiedLevel(let again): if !again { notebook.progress.levelsStudied += 1 }
        case .studiedMistake: notebook.progress.mistakesStudied += 1
        case .resting, .stopped: isStudying = false
        }
    }

    func stop() { brain.stop() }

    // MARK: - Between levels

    /// Finds the way to the next level through gifts, prizes and rankings.
    private func moveOn(_ image: PixelImage) async {
        let screen = ScreenNavigator.thumbnail(of: image), now = Date(), width = Double(image.width), height = Double(image.height)
        let isSteady = ScreenNavigator.difference(screen, lastScreen) < 3
        lastScreen = screen

        // the person tapped while the AI was stuck: keep the lesson until it is clear that it worked
        for tap in personTaps {
            guard let stuck, now.timeIntervalSince(stuck.since) > 1.5 else { continue }
            let button = ScreenNavigator.button(in: stuck.image, at: tap.x, tap.y)
            lessons.append(Lesson(tap: TaughtTap(screen: stuck.screen, x: tap.x / width, y: tap.y / height), button: button, image: stuck.image, at: now))
        }
        personTaps = []

        if let tap = pendingTap {
            if ScreenNavigator.difference(screen, tap.screen) >= 6 { pendingTap = nil } else if now.timeIntervalSince(tap.at) > 3.5 { failedTaps.append(tap); pendingTap = nil }
        }
        if pendingTap == nil, stuck == nil { say("Between levels", "Looking for the way to the next one.") }
        guard pendingTap == nil else { return }

        func failedBefore(_ x: Double, _ y: Double, inLast seconds: Double = 60) -> Bool {
            failedTaps.contains { now.timeIntervalSince($0.at) < seconds && hypot($0.x - x, $0.y - y) < 0.05 && ScreenNavigator.difference($0.screen, screen) < 8 }
        }
        var choice: (x: Double, y: Double, reason: String)?, best = 0.9
        // confetti never stops falling, so it is enough that the button itself stays still
        let small = ScreenNavigator.smallButtons(in: image), all = small + ScreenNavigator.candidates(in: image)
        let boxes = all.filter { box in lastButtons.contains { abs($0.midX - box.midX) < 4 && abs($0.midY - box.midY) < 4 && abs($0.width - box.width) < 6 } }
        lastButtons = all
        for (box, opinion) in zip(boxes, await brain.opinions(of: boxes, in: image)) {
            let x = box.midX / width, y = box.midY / height
            let isSmall = small.contains { $0.midX == box.midX && $0.midY == box.midY }
            if isSmall { // the corner of an ad: only a word that closes it will do
                if opinion.movesOn > best, ["Close", "Fechar", "Skip", "Saltar"].contains(opinion.word), !failedBefore(x, y, inLast: 8) {
                    (best, choice) = (opinion.movesOn, (x, y, "Closing an ad: it says “\(opinion.word)”."))
                }
            } else if opinion.movesOn > best, !failedBefore(x, y) {
                best = opinion.movesOn
                choice = (x, y, opinion.word == "level" ? "That's the button of the next level." : "I recognised “\(opinion.word)”.")
            }
        }
        // an ad: wait for its X, and tap it once it has been seen twice in the same place
        let seenBefore = lastWayOut
        lastWayOut = choice == nil ? await brain.wayOut(in: ScreenNavigator.corners(of: image), of: image) : nil
        if let way = lastWayOut, let before = seenBefore, hypot(way.x - before.x, way.y - before.y) < 5, !failedBefore(way.x / width, way.y / height, inLast: 8) {
            // a skip symbol with text beside it often opens a store too, so it is better to wait for the X
            if way.isSkip, way.hasLabel, now.timeIntervalSince(waitingForX ?? now) < 60 {
                waitingForX = waitingForX ?? now
                return say("It's an ad", "Waiting for its X to appear.")
            }
            choice = (way.x / width, way.y / height, way.isSkip ? "Skipping an ad." : "Closing an ad.")
        }
        if choice == nil, lastWayOut == nil, isSteady {
            let known = notebook.taughtTaps.filter { !failedBefore($0.x, $0.y) && ScreenNavigator.isSameScreen($0.screen, screen) }.min { ScreenNavigator.difference($0.screen, screen) < ScreenNavigator.difference($1.screen, screen) }
            if let known { choice = (known.x, known.y, "I remember: you taught me this one.") }
        }
        if let choice {
            say("Moving on", choice.reason)
            if let problem = await GameWindow.tap(x: choice.x * width, y: choice.y * height, times: 1) { return pause(Interruption(problem)) }
            pendingTap = PastTap(screen: screen, x: choice.x, y: choice.y, at: Date())
            (stuck, lastScreen, lastButtons, lastWayOut, waitingForX) = (nil, [], [], nil, nil)
            return
        }
        if stuck == nil || ScreenNavigator.difference(stuck!.screen, screen) >= 8 { stuck = (now, screen, image) }
        if now.timeIntervalSince(stuck!.since) > 8 { say("I don't know this screen", "I'm looking for a way out. If you tap where it's needed, I'll learn it.") }
    }

    /// It reached a level, so what the person taught it on the way was right.
    private func lessonsWorked() {
        let good = lessons.filter { Date().timeIntervalSince($0.at) < 45 }
        (stuck, lastScreen, lastWayOut, waitingForX, pendingTap, lessons, personTaps) = (nil, [], nil, nil, nil, [], [])
        guard !good.isEmpty else { return }
        for lesson in good where ScreenNavigator.isMemorable(lesson.tap.screen) {
            notebook.taughtTaps.removeAll { ScreenNavigator.difference($0.screen, lesson.tap.screen) <= 6 && hypot($0.x - lesson.tap.x, $0.y - lesson.tap.y) <= 0.05 }
            notebook.taughtTaps = (notebook.taughtTaps + [lesson.tap]).suffix(100)
            if let button = lesson.button { brain.learnButton(button, in: lesson.image) }
        }
    }

    // MARK: - Talking to the panel

    private func say(_ title: String, _ detail: String) {
        if self.title != title { self.title = title }
        if self.detail != detail { self.detail = detail }
    }

    private func pause(_ reason: Interruption) {
        interruptedAt = Date()
        say("Paused", reason.explanation)
    }

    private var shownCats: Set<Int> = []
    var cats: Set<Int> { shownCats }

    private func show(_ seen: SeenBoard, placed: Set<Int>? = nil, planned: [Int] = [], target: Int? = nil) {
        (shownCats, plannedCells, targetCell, board) = (placed ?? Set(seen.catCells), Set(planned), target, seen)
    }
}
