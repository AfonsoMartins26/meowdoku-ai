import AppKit
import MeowdokuCore
import ScreenCaptureKit

/// The window of the real game: finding it, taking pictures of it and tapping on it.
@MainActor
struct GameWindow {
    static let gameID = "com.oakever.meowdoku"

    enum TapProblem { case notAllowed, elsewhere, gone, covered }

    let id: CGWindowID
    let process: pid_t
    let frame: CGRect   // origin at the top left of the main screen

    // MARK: Finding it

    static var isInstalled: Bool { NSWorkspace.shared.urlForApplication(withBundleIdentifier: gameID) != nil }

    static func openGame() {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: gameID) else { return }
        NSWorkspace.shared.openApplication(at: url, configuration: .init())
    }

    static func find() -> GameWindow? {
        guard let process = NSRunningApplication.runningApplications(withBundleIdentifier: gameID).first?.processIdentifier else { return nil }
        return onScreen().filter { $0.process == process && $0.frame.height > 300 }.max { $0.frame.width * $0.frame.height < $1.frame.width * $1.frame.height }
    }

    /// Is the person in the game or in this app? If not, the AI does not steal the screen from them.
    static var personIsHere: Bool {
        let front = NSWorkspace.shared.frontmostApplication
        return front?.bundleIdentifier == gameID || front?.processIdentifier == getpid()
    }

    /// Normal windows on screen, from front to back. With `floating`, also the ones that macOS
    /// keeps above them, such as its own messages.
    private static func onScreen(floating: Bool = false) -> [GameWindow] {
        let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
        return list.compactMap { info in
            guard let id = info[kCGWindowNumber as String] as? CGWindowID, let process = info[kCGWindowOwnerPID as String] as? pid_t,
                  let bounds = info[kCGWindowBounds as String] as? NSDictionary, let frame = CGRect(dictionaryRepresentation: bounds),
                  floating || process == getpid() || info[kCGWindowLayer as String] as? Int == 0 else { return nil }
            return GameWindow(id: id, process: process, frame: frame)
        }
    }

    /// Is the game the first thing at this point? A tap must never land on anything else.
    private func isOnTop(at point: CGPoint) -> Bool {
        Self.onScreen(floating: true).first { window in
            // some apps keep an invisible window over the whole screen, and those let taps through
            let fillsScreen = NSScreen.screens.contains { window.frame.width >= $0.frame.width && window.frame.height >= $0.frame.height }
            return window.frame.contains(point) && (window.id == id || !fillsScreen)
        }?.id == id
    }

    // MARK: Seeing it

    /// A picture of the game window, with one pixel per point.
    func capture() async -> PixelImage? {
        guard let window = try? await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true).windows.first(where: { $0.windowID == id }) else { return nil }
        let width = Int(frame.width), height = Int(frame.height), settings = SCStreamConfiguration(), sRGB = CGColorSpace(name: CGColorSpace.sRGB)!
        settings.width = width
        settings.height = height
        settings.showsCursor = false
        settings.ignoreShadowsSingleWindow = true
        settings.colorSpaceName = CGColorSpace.sRGB
        guard let picture = try? await SCScreenshotManager.captureImage(contentFilter: SCContentFilter(desktopIndependentWindow: window), configuration: settings) else { return nil }
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        CGContext(data: &bytes, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: sRGB, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?
            .draw(picture, in: CGRect(x: 0, y: 0, width: width, height: height))
        return PixelImage(width: width, height: height, bytes: bytes)
    }

    // MARK: Tapping on it

    /// True while the app itself is tapping, to tell its taps from the person's.
    private(set) static var isTapping = false

    /// Taps a point of the window with the mouse, and leaves the mouse where the person had it.
    /// Returns what stopped it, if anything.
    static func tap(x: Double, y: Double, times: Int) async -> TapProblem? {
        guard AXIsProcessTrusted() else { return .notAllowed }
        guard personIsHere else { return .elsewhere }
        guard let game = find(), x > 0, y > 0, x < game.frame.width, y < game.frame.height else { return .gone }
        if NSWorkspace.shared.frontmostApplication?.processIdentifier != game.process {
            AXUIElementSetAttributeValue(AXUIElementCreateApplication(game.process), kAXFrontmostAttribute as CFString, kCFBooleanTrue)
            try? await Task.sleep(for: .milliseconds(350))
        }
        let point = CGPoint(x: game.frame.minX + x, y: game.frame.minY + y)
        guard game.isOnTop(at: point) else { return .covered }

        let mouse = CGEvent(source: nil)?.location
        isTapping = true
        defer { isTapping = false }
        let events = [(0, CGEventType.mouseMoved)] + (1...max(1, times)).flatMap { [($0, .leftMouseDown), ($0, .leftMouseUp)] }
        for (click, type) in events {
            let event = CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: point, mouseButton: .left)
            event?.setIntegerValueField(.mouseEventClickState, value: Int64(click))
            event?.post(tap: .cghidEventTap)
            try? await Task.sleep(for: .milliseconds(55))
        }
        if let mouse {
            CGWarpMouseCursorPosition(mouse)
            CGAssociateMouseAndMouseCursorPosition(1)
        }
        return nil
    }

    /// Calls `handler` with every tap the person makes on the game, so the AI can learn from them.
    static func watchPersonTaps(_ handler: @escaping @MainActor (Double, Double) -> Void) {
        NSEvent.addGlobalMonitorForEvents(matching: .leftMouseDown) { _ in
            MainActor.assumeIsolated {
                guard !isTapping, let game = find(), let point = CGEvent(source: nil)?.location, game.isOnTop(at: point) else { return }
                handler(point.x - game.frame.minX, point.y - game.frame.minY)
            }
        }
    }
}
