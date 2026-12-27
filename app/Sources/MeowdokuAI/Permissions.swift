import AppKit

/// The two permissions the app needs: seeing the game and tapping on it.
///
/// macOS ties each permission to the exact version of an app. After an update the old one still
/// shows as on in System Settings but no longer counts, so asking again first forgets the old one.
@MainActor
enum Permissions {
    nonisolated static let checkArgument = "--check-permissions"

    struct Status: Equatable { var canSee: Bool, canTap: Bool; var isComplete: Bool { canSee && canTap } }

    private static var fresh = Status(canSee: false, canTap: false)
    private static var isChecking = false

    static var status: Status {
        let mine = Status(canSee: CGPreflightScreenCaptureAccess(), canTap: AXIsProcessTrusted())
        if !mine.isComplete { askFreshCopy(mine) }
        return Status(canSee: mine.canSee || fresh.canSee, canTap: mine.canTap || fresh.canTap)
    }

    static func askToSee() async {
        await run("/usr/bin/tccutil", ["reset", "ScreenCapture", bundleID])
        CGRequestScreenCaptureAccess()
        openSettings("Privacy_ScreenCapture")
    }

    static func askToTap() async {
        await run("/usr/bin/tccutil", ["reset", "Accessibility", bundleID])
        _ = AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary)
    }

    static func reopenApp() {
        let shell = Process()
        shell.executableURL = URL(fileURLWithPath: "/bin/sh")
        // wait until this copy is really gone, or "open" would only bring it to the front
        shell.arguments = ["-c", "while /bin/kill -0 $1 2>/dev/null; do sleep 0.1; done; /usr/bin/open \"$0\"", Bundle.main.bundlePath, String(getpid())]
        try? shell.run()
        NSApp.terminate(nil)
    }

    nonisolated static func printAndExit() -> Never {
        print(CGPreflightScreenCaptureAccess() ? 1 : 0, AXIsProcessTrusted() ? 1 : 0)
        exit(0)
    }

    /// An app that is already open can keep getting an old answer, so a fresh copy asks instead.
    /// If everything is allowed and this copy does not know yet, it reopens itself.
    private static func askFreshCopy(_ mine: Status) {
        guard !isChecking, let path = Bundle.main.executablePath else { return }
        isChecking = true
        Task {
            let answer = await run(path, [checkArgument]).split(whereSeparator: \.isWhitespace)
            if answer.count == 2 { fresh = Status(canSee: answer[0] == "1", canTap: answer[1] == "1") }
            let last = UserDefaults.standard.double(forKey: "reopened"), now = Date().timeIntervalSince1970
            if fresh.isComplete, now - last > 20 { // never in a loop
                UserDefaults.standard.set(now, forKey: "reopened")
                reopenApp()
            }
            try? await Task.sleep(for: .seconds(1.5))
            isChecking = false
        }
    }

    private static var bundleID: String { Bundle.main.bundleIdentifier ?? "" }

    private static func openSettings(_ pane: String) { NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?\(pane)")!) }

    @discardableResult
    private static func run(_ program: String, _ arguments: [String]) async -> String {
        await withCheckedContinuation { done in
            let process = Process(), output = Pipe()
            process.executableURL = URL(fileURLWithPath: program)
            process.arguments = arguments
            process.standardOutput = output
            process.standardError = FileHandle.nullDevice
            process.terminationHandler = { _ in done.resume(returning: String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)) }
            do { try process.run() } catch {
                process.terminationHandler = nil
                done.resume(returning: "")
            }
        }
    }
}
