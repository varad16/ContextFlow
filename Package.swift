// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "ContextFlow",
    platforms: [.iOS(.v17), .macOS(.v14)],
    products: [
        .library(name: "ContextFlow", targets: ["ContextFlow"]),
    ],
    targets: [
        .target(
            name: "ContextFlow",
            dependencies: [],
            path: "Sources/ContextFlow"
        ),
        .testTarget(
            name: "ContextFlowTests",
            dependencies: ["ContextFlow"],
            path: "Tests/ContextFlowTests"
        ),
    ]
)
