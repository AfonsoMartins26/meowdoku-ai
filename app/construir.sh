#!/bin/zsh
# Constrói "Meowdoku IA.app" na pasta do projeto. Uso: app/construir.sh
set -e
cd "$(dirname "$0")/.."
A="Meowdoku IA.app/Contents"; T=$(mktemp -d)
rm -rf "Meowdoku IA.app"; mkdir -p "$A/MacOS" "$A/Resources/web" "$T/icone.iconset"
cat > "$T/icone.swift" <<'S'
import Cocoa
let img = NSImage(contentsOfFile: CommandLine.arguments[1])!
for (n, s) in [("16x16", 16), ("16x16@2x", 32), ("32x32", 32), ("32x32@2x", 64), ("128x128", 128), ("128x128@2x", 256), ("256x256", 256), ("256x256@2x", 512), ("512x512", 512), ("512x512@2x", 1024)] {
    let r = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: s, pixelsHigh: s, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: r)
    img.draw(in: NSRect(x: 0, y: 0, width: s, height: s))
    try! r.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(CommandLine.arguments[2])/icon_\(n).png"))
}
S
swiftc -O -swift-version 5 app/main.swift -o "$A/MacOS/MeowdokuIA" &
swift "$T/icone.swift" app/icone.svg "$T/icone.iconset" && iconutil -c icns "$T/icone.iconset" -o "$A/Resources/icone.icns"
wait %1
cp app/Info.plist "$A/"
cp app/{painel.html,aprender.js,navegar.js,versao.txt} pagina/{jogo,rede,ler,cerebro,botoes}.js "$A/Resources/web/"
codesign --force --sign - "Meowdoku IA.app"
echo "pronto: Meowdoku IA.app"
