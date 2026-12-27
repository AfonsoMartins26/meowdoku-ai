// swift-tools-version:5.9
import PackageDescription

// The app only sees and taps. Everything it thinks happens in the Python networks (../neural_network).
let package = Package(
    name: "MeowdokuAI",
    platforms: [.macOS(.v14)],
    targets: [
        // The game itself and the code that reads the screen. No UI.
        .target(name: "MeowdokuCore"),
        // The Mac app that plays the real game.
        .executableTarget(name: "MeowdokuAI", dependencies: ["MeowdokuCore"]),
        // Command line tool that writes puzzles, for training and for practice.
        .executableTarget(name: "puzzle-generator", dependencies: ["MeowdokuCore"], path: "Sources/PuzzleGenerator"),
        .testTarget(name: "MeowdokuCoreTests", dependencies: ["MeowdokuCore"]),
    ]
)
