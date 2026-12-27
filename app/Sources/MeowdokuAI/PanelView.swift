import MeowdokuCore
import SwiftUI

/// The panel beside the game: what the AI sees, what it is doing and what it has learned.
struct PanelView: View {
    @ObservedObject var player: Player
    @Environment(\.colorScheme) private var scheme

    private var theme: Theme { Theme(isDark: scheme == .dark) }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                Text(player.title).font(.system(size: 20, weight: .bold, design: .rounded))
                Text(player.detail).font(.system(size: 14, design: .rounded)).foregroundStyle(theme.quiet)
            }
            .frame(maxWidth: .infinity, minHeight: 64, alignment: .topLeading)

            if player.needsSetup {
                SetupSteps(player: player, theme: theme)
            } else {
                Card(theme: theme) {
                    if let board = player.board {
                        BoardView(seen: board, cats: player.cats, planned: player.plannedCells, target: player.targetCell)
                    } else {
                        VStack(spacing: 10) {
                            CatFace().frame(width: 96, height: 96)
                            Text("Open a level in the game and it shows up here.").multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true).foregroundStyle(theme.quiet)
                        }
                        .padding(24).frame(maxWidth: .infinity, maxHeight: .infinity).aspectRatio(1, contentMode: .fit)
                        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(theme.quiet, style: StrokeStyle(lineWidth: 3, dash: [9, 7])))
                    }
                }
                .layoutPriority(1)
                Button(player.isPlaying || player.isAsked ? "Stop" : "Play this level", action: player.playOrStop)
                    .buttonStyle(PanelButton(theme: theme, look: .main))
                    .disabled(player.board == nil && !player.isAsked)
                HStack(spacing: 10) {
                    Button("Keep playing", action: player.togglePlaysAlways).buttonStyle(PanelButton(theme: theme, look: player.playsAlways ? .on : .off))
                    Button("Fast") { player.isFast.toggle() }.buttonStyle(PanelButton(theme: theme, look: player.isFast ? .on : .off))
                }
            }
            Spacer(minLength: 0)
            Card(theme: theme) { Learned(notebook: player.notebook, theme: theme) }
            HStack {
                Text(player.levelsSolved == 1 ? "1 level solved" : "\(player.levelsSolved) levels solved")
                Spacer()
                if player.isStudying { Text("Studying…") }
            }
            .font(.system(size: 14, weight: .semibold, design: .rounded))
        }
        .padding(18)
        .font(.system(size: 14, design: .rounded))
        .foregroundStyle(theme.ink)
        .background(theme.background)
    }
}

// MARK: - Pieces

struct Theme {
    let isDark: Bool
    static let line = Color(red: 0.17, green: 0.11, blue: 0.24)
    var background: Color { isDark ? Color(red: 0.26, green: 0.19, blue: 0.42) : Color(red: 1, green: 0.81, blue: 0.25) }
    var ink: Color { isDark ? Color(red: 0.96, green: 0.94, blue: 0.99) : Self.line }
    var quiet: Color { isDark ? Color(red: 0.77, green: 0.71, blue: 0.84) : Color(red: 0.36, green: 0.29, blue: 0.43) }
    var card: Color { isDark ? Color(red: 0.16, green: 0.11, blue: 0.22) : .white }
    var border: Color { isDark ? Color(red: 0.07, green: 0.04, blue: 0.11) : Self.line }
    var main: Color { isDark ? Color(red: 0.97, green: 0.56, blue: 0.7) : Self.line }
    var onMain: Color { isDark ? Color(red: 0.11, green: 0.08, blue: 0.16) : .white }
}

private struct Card<Content: View>: View {
    let theme: Theme
    @ViewBuilder let content: Content

    var body: some View {
        content.padding(12).frame(maxWidth: .infinity)
            .background(theme.card, in: RoundedRectangle(cornerRadius: 20))
            .overlay(RoundedRectangle(cornerRadius: 20).strokeBorder(theme.border, lineWidth: 3))
            .background(RoundedRectangle(cornerRadius: 20).fill(theme.border).offset(y: 6))
    }
}

private struct PanelButton: ButtonStyle {
    enum Look { case main, on, off }
    let theme: Theme
    let look: Look
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 16, weight: .bold, design: .rounded))
            .frame(maxWidth: .infinity, minHeight: 46)
            .foregroundStyle(look == .main ? theme.onMain : look == .on ? theme.background : theme.ink)
            .background(look == .main ? theme.main : look == .on ? theme.ink : .clear, in: RoundedRectangle(cornerRadius: 13))
            .overlay(RoundedRectangle(cornerRadius: 13).strokeBorder(look == .main ? theme.main : theme.ink, lineWidth: 2))
            .contentShape(Rectangle())
            .opacity(isEnabled ? configuration.isPressed ? 0.75 : 1 : 0.45)
    }
}

private struct SetupSteps: View {
    @ObservedObject var player: Player
    let theme: Theme

    var body: some View {
        Card(theme: theme) {
            VStack(alignment: .leading, spacing: 14) {
                step(1, "Open Meowdoku", done: player.gameIsOpen, GameWindow.isInstalled ? "" : "Install it from the App Store first.", "Open") { GameWindow.openGame() }
                step(2, "Let the AI see the game", done: player.permissions.canSee, "Press Allow and turn on Meowdoku AI in the Screen Recording list.", "Allow") { Task { await Permissions.askToSee() } }
                step(3, "Let the AI tap on the game", done: player.permissions.canTap, "Press Allow and turn on Meowdoku AI in the Accessibility list.", "Allow") { Task { await Permissions.askToTap() } }
                Text("I notice by myself when everything is ready. If it was already on, that was for an older version: press Allow to renew it.").fixedSize(horizontal: false, vertical: true).foregroundStyle(theme.quiet)
                Button("Reopen the app") { Permissions.reopenApp() }.buttonStyle(PanelButton(theme: theme, look: .off))
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func step(_ number: Int, _ name: String, done: Bool, _ help: String, _ action: String, perform: @escaping () -> Void) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: done ? "checkmark.circle.fill" : "\(number).circle").font(.system(size: 22))
            VStack(alignment: .leading, spacing: 6) {
                Text(name).fontWeight(.bold)
                if !done {
                    if !help.isEmpty { Text(help).fixedSize(horizontal: false, vertical: true).foregroundStyle(theme.quiet) }
                    Button(action, action: perform).buttonStyle(PanelButton(theme: theme, look: .main)).frame(width: 120)
                }
            }
        }
        .opacity(done ? 0.6 : 1)
    }
}

private struct Learned: View {
    let notebook: Notebook
    let theme: Theme

    var body: some View {
        let progress = notebook.progress
        Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 10) {
            GridRow { item("\(progress.levelsStudied)", "levels studied"); item(progress.levelsSeen > 0 ? "\(progress.firstTry * 100 / progress.levelsSeen)%" : "–", "right first time") }
            GridRow { item("\(progress.mistakesStudied)", "mistakes studied"); item("\(notebook.taughtTaps.count)", "screens you taught it") }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func item(_ number: String, _ name: String) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Text(number).font(.system(size: 26, weight: .bold, design: .rounded)).monospacedDigit()
            Text(name).font(.system(size: 13, weight: .semibold, design: .rounded)).foregroundStyle(theme.quiet)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// The board as the AI sees it. Faded cats are the ones it still has to place.
struct BoardView: View {
    let seen: SeenBoard
    let cats: Set<Int>
    let planned: Set<Int>
    let target: Int?

    var body: some View {
        Canvas { context, area in
            let n = seen.board.size, side = area.width / CGFloat(n), regions = seen.board.regions
            func square(_ cell: Int) -> CGRect { CGRect(x: CGFloat(cell % n) * side, y: CGFloat(cell / n) * side, width: side, height: side) }
            for cell in 0..<n * n {
                let c = seen.colors[regions[cell]]
                context.fill(Path(square(cell).insetBy(dx: -0.3, dy: -0.3)), with: .color(Color(red: Double(c.r) / 255, green: Double(c.g) / 255, blue: Double(c.b) / 255)))
            }
            for cell in 0..<n * n {
                let s = square(cell)
                func border(_ other: Int, _ a: CGPoint, _ b: CGPoint) {
                    let same = regions[cell] == regions[other]
                    context.stroke(Path { $0.move(to: a); $0.addLine(to: b) }, with: .color(Theme.line.opacity(same ? 0.22 : 1)), style: StrokeStyle(lineWidth: same ? 1 : n > 14 ? 2 : 3, lineCap: .round))
                }
                if cell % n > 0 { border(cell - 1, CGPoint(x: s.minX, y: s.minY), CGPoint(x: s.minX, y: s.maxY)) }
                if cell >= n { border(cell - n, CGPoint(x: s.minX, y: s.minY), CGPoint(x: s.maxX, y: s.minY)) }
            }
            for cell in cats.union(planned) where cell < n * n {
                var layer = context
                layer.opacity = cats.contains(cell) ? 1 : 0.4
                CatFace.draw(in: &layer, square(cell).insetBy(dx: side * 0.08, dy: side * 0.08))
            }
            if let target, target < n * n { context.stroke(Path(roundedRect: square(target).insetBy(dx: side * 0.07, dy: side * 0.07), cornerRadius: side * 0.24), with: .color(Theme.line), lineWidth: 3) }
        }
        .aspectRatio(1, contentMode: .fit)
        .clipShape(RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).strokeBorder(Theme.line, lineWidth: 3))
        .accessibilityLabel("\(seen.board.size) by \(seen.board.size) board with \(cats.count) cats placed")
    }
}

struct CatFace: View {
    var body: some View { Canvas { context, size in CatFace.draw(in: &context, CGRect(origin: .zero, size: size)) } }

    /// Draws the cat in a square, from a 64 × 64 design.
    static func draw(in context: inout GraphicsContext, _ rect: CGRect) {
        let k = rect.width / 64
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: rect.minX + x * k, y: rect.minY + y * k) }
        func lines(_ color: Color, _ width: CGFloat, _ pairs: [(CGPoint, CGPoint)]) {
            context.stroke(Path { path in for (a, b) in pairs { path.move(to: a); path.addLine(to: b) } }, with: .color(color), style: StrokeStyle(lineWidth: width * k, lineCap: .round))
        }
        func triangle(_ color: Color, _ a: CGPoint, _ b: CGPoint, _ c: CGPoint) { context.fill(Path { $0.move(to: a); $0.addLine(to: b); $0.addLine(to: c); $0.closeSubpath() }, with: .color(color)) }
        func oval(_ color: Color, _ x: CGFloat, _ y: CGFloat, _ rx: CGFloat, _ ry: CGFloat) { context.fill(Path(ellipseIn: CGRect(x: rect.minX + (x - rx) * k, y: rect.minY + (y - ry) * k, width: 2 * rx * k, height: 2 * ry * k)), with: .color(color)) }

        let head = Path { path in
            path.move(to: p(9, 13)); path.addQuadCurve(to: p(15, 10), control: p(9, 7)); path.addLine(to: p(25, 17))
            path.addQuadCurve(to: p(39, 17), control: p(32, 15)); path.addLine(to: p(49, 10)); path.addQuadCurve(to: p(55, 13), control: p(55, 7))
            path.addLine(to: p(55, 36)); path.addQuadCurve(to: p(32, 56), control: p(55, 56)); path.addQuadCurve(to: p(9, 36), control: p(9, 56)); path.closeSubpath()
        }
        context.fill(head, with: .color(.white))
        context.stroke(head, with: .color(Theme.line), style: StrokeStyle(lineWidth: 3.5 * k, lineJoin: .round))
        let pink = Color(red: 1, green: 0.62, blue: 0.71), orange = Color(red: 1, green: 0.62, blue: 0.24)
        triangle(pink, p(14, 16), p(14, 25), p(21, 20))
        triangle(pink, p(50, 16), p(50, 25), p(43, 20))
        lines(orange, 3.5, [(p(27, 18), p(27, 24)), (p(32, 17), p(32, 25)), (p(37, 18), p(37, 24))])
        for x in [22.0, 42.0] as [CGFloat] { oval(Theme.line, x, 35, 4, 5); oval(.white, x + 1.5, 33, 1.5, 1.5) }
        triangle(Color(red: 0.9, green: 0.22, blue: 0.43), p(29.5, 41), p(34.5, 41), p(32, 44.5))
        let mouth = Path { path in
            path.move(to: p(32, 44)); path.addQuadCurve(to: p(26, 48), control: p(31, 49))
            path.move(to: p(32, 44)); path.addQuadCurve(to: p(38, 48), control: p(33, 49))
        }
        context.stroke(mouth, with: .color(Theme.line), style: StrokeStyle(lineWidth: 2.2 * k, lineCap: .round))
        lines(Theme.line, 2.2, [(p(5, 38), p(14, 39)), (p(5, 45), p(14, 43)), (p(59, 38), p(50, 39)), (p(59, 45), p(50, 43))])
    }
}
