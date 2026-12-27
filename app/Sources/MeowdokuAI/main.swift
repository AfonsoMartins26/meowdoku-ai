import AppKit

// A quick copy of the app that only asks macOS what is allowed right now (see Permissions).
if CommandLine.arguments.contains(Permissions.checkArgument) { Permissions.printAndExit() }

let application = NSApplication.shared
let delegate = MainActor.assumeIsolated { AppDelegate() }
application.delegate = delegate
application.setActivationPolicy(.regular)

let menu = NSMenu(), item = NSMenuItem(), submenu = NSMenu()
submenu.addItem(withTitle: "Quit Meowdoku AI", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
item.submenu = submenu
menu.addItem(item)
application.mainMenu = menu
application.run()
