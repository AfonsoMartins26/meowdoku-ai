import AppKit
import SwiftUI

/// Opens the panel and keeps it docked beside the game window.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private static let panelWidth: CGFloat = 380
    private var window: NSWindow!
    private var player: Player!
    private var lastFrame = CGRect.zero

    func applicationDidFinishLaunching(_ notification: Notification) {
        do {
            player = try Player()
        } catch {
            let alert = NSAlert()
            alert.messageText = "The neural networks could not start"
            alert.informativeText = "Build the app again with app/build.sh."
            alert.runModal()
            return NSApp.terminate(nil)
        }
        window = NSWindow(contentRect: NSRect(x: 200, y: 200, width: Self.panelWidth, height: 700), styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "Meowdoku AI"
        let panel = NSHostingView(rootView: PanelView(player: player))
        panel.sizingOptions = [] // the game decides the height, not the content
        window.contentView = panel
        window.contentMinSize = NSSize(width: 340, height: 600)
        window.level = .floating
        window.collectionBehavior = [.moveToActiveSpace, .fullScreenAuxiliary] // follows the person between desktops
        window.isReleasedWhenClosed = false
        window.center()
        window.makeKeyAndOrderFront(nil)
        GameWindow.openGame()
        player.start()
        Timer.scheduledTimer(withTimeInterval: 0.3, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.dock() } }
    }

    func applicationWillTerminate(_ notification: Notification) { player?.stop() }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    /// Puts the panel on whichever side of the game has room for it.
    private func dock() {
        guard let game = GameWindow.find()?.frame, game != lastFrame, let main = NSScreen.screens.first else { return }
        lastFrame = game
        let top = main.frame.height - game.minY, middle = NSPoint(x: game.midX, y: main.frame.height - game.midY)
        let visible = (NSScreen.screens.first { $0.frame.contains(middle) } ?? main).visibleFrame
        var x = game.maxX + 8
        if x + Self.panelWidth > visible.maxX { x = game.minX - Self.panelWidth - 8 }
        if x < visible.minX { x = visible.maxX - Self.panelWidth }
        window.setFrame(NSRect(x: x, y: top - game.height, width: Self.panelWidth, height: game.height), display: true)
    }
}
