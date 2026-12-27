// Meowdoku IA: um painel ao lado do jogo. O Swift só vê a janela do jogo e
// clica nela; ler o tabuleiro e jogar é feito pela rede, em painel.html.
import Cocoa
import ScreenCaptureKit
import WebKit

let JOGO = "com.oakever.meowdoku"
let LARGURA: CGFloat = 380
/// O que a IA aprende fica aqui, para não se perder quando a app fecha.
let PASTA = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Meowdoku IA")

func ficheiro(_ nome: Any?) -> URL? {
    guard let n = nome as? String, ["cerebro", "niveis", "botoes", "ensinados", "conta"].contains(n) else { return nil }
    try? FileManager.default.createDirectory(at: PASTA, withIntermediateDirectories: true)
    return PASTA.appendingPathComponent(n + ".txt")
}

// Uma cópia rápida da app só para perguntar ao macOS o que está permitido agora:
// a que já está aberta pode receber uma resposta antiga até reabrir.
if CommandLine.arguments.contains("--verificar") {
    print(CGPreflightScreenCaptureAccess() ? 1 : 0, AXIsProcessTrusted() ? 1 : 0)
    exit(0)
}

struct Janela { let id: CGWindowID; let pid: pid_t; let r: CGRect }  // r com origem no canto superior esquerdo

/// Janelas normais no ecrã, da frente para trás.
func janelas() -> [Janela] {
    let info = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
    return info.compactMap { w in
        guard let id = w[kCGWindowNumber as String] as? CGWindowID, let pid = w[kCGWindowOwnerPID as String] as? pid_t,
              let b = w[kCGWindowBounds as String] as? NSDictionary, let r = CGRect(dictionaryRepresentation: b),
              pid == getpid() || (w[kCGWindowLayer as String] as? Int) == 0 else { return nil }
        return Janela(id: id, pid: pid, r: r)
    }
}

func jogoAberto() -> NSRunningApplication? { NSRunningApplication.runningApplications(withBundleIdentifier: JOGO).first }

func janelaDoJogo() -> Janela? {
    guard let pid = jogoAberto()?.processIdentifier else { return nil }
    return janelas().filter { $0.pid == pid && $0.r.height > 300 }.max { $0.r.width * $0.r.height < $1.r.width * $1.r.height }
}

final class App: NSObject, NSApplicationDelegate, WKScriptMessageHandlerWithReply {
    var painel: NSWindow!
    var web: WKWebView!
    var ultima = CGRect.zero
    var alvo: SCWindow?
    var aVerificar = false
    var fresco = (ecra: false, controlo: false)   // última resposta da cópia rápida
    var aClicar = false            // o clique é da IA, não da pessoa
    var toques: [[Double]] = []    // onde a pessoa carregou no jogo, para a IA aprender com ela

    func applicationDidFinishLaunching(_ n: Notification) {
        let cfg = WKWebViewConfiguration()
        cfg.userContentController.addScriptMessageHandler(self, contentWorld: .page, name: "mac")
        web = WKWebView(frame: .zero, configuration: cfg)
        painel = NSWindow(contentRect: NSRect(x: 200, y: 200, width: LARGURA, height: 700), styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        painel.title = "Meowdoku IA"
        painel.contentView = web
        painel.level = .floating
        painel.contentMinSize = NSSize(width: 340, height: 520)
        painel.isReleasedWhenClosed = false
        painel.center()
        // a lógica vive fora da app assinada: melhorá-la não obriga a dar permissões outra vez
        // (se a app instalada for mais recente do que a lógica de fora, usa a da app)
        let fora = PASTA.appendingPathComponent("web"), dentro = Bundle.main.resourceURL!.appendingPathComponent("web")
        let versao = { (u: URL) in Int((try? String(contentsOf: u.appendingPathComponent("versao.txt"), encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "") ?? 0 }
        let pasta = versao(fora) > versao(dentro) ? fora : dentro
        web.loadFileURL(pasta.appendingPathComponent("painel.html"), allowingReadAccessTo: pasta)
        painel.makeKeyAndOrderFront(nil)
        abrirJogo()
        NSEvent.addGlobalMonitorForEvents(matching: .leftMouseDown) { [weak self] _ in
            guard let self, !self.aClicar, let j = janelaDoJogo(), let p = CGEvent(source: nil)?.location, j.r.contains(p), janelas().first(where: { $0.r.contains(p) })?.id == j.id else { return }
            self.toques.append([p.x - j.r.minX, p.y - j.r.minY])
        }
        Timer.scheduledTimer(withTimeInterval: 0.3, repeats: true) { [weak self] _ in self?.encostar() }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ a: NSApplication) -> Bool { true }

    /// Mantém o painel colado ao jogo, do lado que tiver espaço.
    func encostar() {
        guard let j = janelaDoJogo(), j.r != ultima, let ecra = NSScreen.screens.first else { return }
        ultima = j.r
        let topo = ecra.frame.height - j.r.minY
        let visivel = (NSScreen.screens.first { $0.frame.contains(NSPoint(x: j.r.midX, y: ecra.frame.height - j.r.midY)) } ?? ecra).visibleFrame
        var x = j.r.maxX + 8
        if x + LARGURA > visivel.maxX { x = j.r.minX - LARGURA - 8 }
        if x < visivel.minX { x = visivel.maxX - LARGURA }
        painel.setFrame(NSRect(x: x, y: topo - j.r.height, width: LARGURA, height: j.r.height), display: true)
    }

    func abrirJogo() {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: JOGO) else { return }
        NSWorkspace.shared.openApplication(at: url, configuration: .init())
    }

    // MARK: pedidos do painel

    func userContentController(_ c: WKUserContentController, didReceive m: WKScriptMessage, replyHandler: @escaping (Any?, String?) -> Void) {
        let q = m.body as? [String: Any] ?? [:]
        Task { @MainActor in
            switch q["acao"] as? String {
            case "estado":
                let ecra = CGPreflightScreenCaptureAccess(), controlo = AXIsProcessTrusted()
                if !ecra || !controlo { verificar(ecra, controlo) }
                replyHandler(["instalado": NSWorkspace.shared.urlForApplication(withBundleIdentifier: JOGO) != nil, "jogo": janelaDoJogo() != nil,
                              "ecra": ecra || fresco.ecra, "controlo": controlo || fresco.controlo, "livre": livre()], nil)
            case "abrir": abrirJogo(); replyHandler(true, nil)
            case "pedirEcra":
                await esquecer("ScreenCapture")
                CGRequestScreenCaptureAccess(); definicoes("Privacy_ScreenCapture")
                replyHandler(true, nil)
            case "pedirControlo":
                await esquecer("Accessibility")
                AXIsProcessTrustedWithOptions([kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary)
                replyHandler(true, nil)
            case "reiniciar": reiniciar(); replyHandler(true, nil)
            case "capturar":
                do { replyHandler(try await capturar(), nil) } catch { alvo = nil; replyHandler(["erro": error.localizedDescription], nil) }
            case "ler": replyHandler(ficheiro(q["nome"]).flatMap { try? String(contentsOf: $0, encoding: .utf8) } ?? "", nil)
            case "guardar":
                let ok = ficheiro(q["nome"]).map { (try? (q["texto"] as? String ?? "").write(to: $0, atomically: true, encoding: .utf8)) != nil } ?? false
                replyHandler(ok, nil)
            case "toques": let l = toques; toques = []; replyHandler(l, nil)
            case "clicar":
                let e = await clicar(q["x"] as? Double ?? 0, q["y"] as? Double ?? 0, q["vezes"] as? Int ?? 1)
                replyHandler(["erro": e ?? ""], nil)
            default: replyHandler(nil, "pedido desconhecido")
            }
        }
    }

    /// Apaga a autorização antiga desta app (e só desta). O macOS prende cada autorização à
    /// versão exata da app: a de uma versão anterior aparece ligada nas Definições mas não vale.
    func esquecer(_ servico: String) async {
        _ = await correr("/usr/bin/tccutil", ["reset", servico, Bundle.main.bundleIdentifier ?? "local.meowdoku-ia"])
    }

    func correr(_ programa: String, _ argumentos: [String]) async -> String {
        await withCheckedContinuation { c in
            let p = Process(), saida = Pipe()
            p.executableURL = URL(fileURLWithPath: programa); p.arguments = argumentos
            p.standardOutput = saida; p.standardError = FileHandle.nullDevice
            p.terminationHandler = { _ in c.resume(returning: String(decoding: saida.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)) }
            do { try p.run() } catch { p.terminationHandler = nil; c.resume(returning: "") }
        }
    }

    /// Pergunta com uma cópia fresca. Se as permissões já estão dadas e esta ainda não o sabe, reabre-se sozinha.
    func verificar(_ ecra: Bool, _ controlo: Bool) {
        guard !aVerificar, let eu = Bundle.main.executablePath else { return }
        aVerificar = true
        Task { @MainActor in
            let r = await correr(eu, ["--verificar"]).split(whereSeparator: { " \n".contains($0) })
            if r.count == 2 { fresco = (r[0] == "1", r[1] == "1") }
            if fresco.ecra, fresco.controlo, !(ecra && controlo), Date().timeIntervalSince1970 - UserDefaults.standard.double(forKey: "reabriu") > 20 {
                UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: "reabriu") // nunca em ciclo
                reiniciar()
            }
            try? await Task.sleep(for: .seconds(1.5))
            aVerificar = false
        }
    }

    func definicoes(_ s: String) { NSWorkspace.shared.open(URL(string: "x-apple.systempreferences:com.apple.preference.security?\(s)")!) }

    func reiniciar() {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/sh")
        // espera que esta feche mesmo; se não, o "open" só a traria para a frente
        p.arguments = ["-c", "while /bin/kill -0 $1 2>/dev/null; do sleep 0.1; done; /usr/bin/open \"$0\"", Bundle.main.bundlePath, String(getpid())]
        try? p.run()
        NSApp.terminate(nil)
    }

    func fotografar(escala: CGFloat) async throws -> CGImage? {
        guard let j = janelaDoJogo() else { return nil }
        if alvo?.windowID != j.id || alvo?.frame != j.r {
            alvo = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true).windows.first { $0.windowID == j.id }
        }
        guard let alvo else { return nil }
        let cfg = SCStreamConfiguration()
        cfg.width = Int(j.r.width * escala); cfg.height = Int(j.r.height * escala); cfg.showsCursor = false; cfg.ignoreShadowsSingleWindow = true; cfg.colorSpaceName = CGColorSpace.sRGB
        return try await SCScreenshotManager.captureImage(contentFilter: SCContentFilter(desktopIndependentWindow: alvo), configuration: cfg)
    }

    /// Imagem da janela do jogo, um píxel por ponto, em RGBA.
    func capturar() async throws -> [String: Any] {
        guard let img = try await fotografar(escala: 1) else { return ["erro": "jogo"] }
        let w = img.width, h = img.height
        var px = Data(count: w * h * 4)
        px.withUnsafeMutableBytes { b in
            CGContext(data: b.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)?.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        return ["w": w, "h": h, "px": px.base64EncodedString()]
    }

    /// A pessoa está no jogo ou neste painel? Se estiver noutra app, a IA não lhe rouba o ecrã.
    func livre() -> Bool {
        let f = NSWorkspace.shared.frontmostApplication
        return f?.bundleIdentifier == JOGO || f?.processIdentifier == getpid()
    }

    /// Clica num ponto da janela do jogo com o rato, e devolve-o a onde a pessoa o tinha.
    /// (Cliques enviados só para o processo do jogo não resultam: ele ignora-os.)
    func clicar(_ x: Double, _ y: Double, _ vezes: Int) async -> String? {
        guard AXIsProcessTrusted() else { return "controlo" }
        guard livre() else { return "fora" }
        guard let j = janelaDoJogo(), x > 0, y > 0, x < j.r.width, y < j.r.height else { return "jogo" }
        if NSWorkspace.shared.frontmostApplication?.processIdentifier != j.pid {
            AXUIElementSetAttributeValue(AXUIElementCreateApplication(j.pid), kAXFrontmostAttribute as CFString, kCFBooleanTrue)
            try? await Task.sleep(for: .milliseconds(350))
        }
        let p = CGPoint(x: j.r.minX + x, y: j.r.minY + y)
        guard janelas().first(where: { $0.r.contains(p) })?.id == j.id else { return "tapado" }
        let antes = CGEvent(source: nil)?.location
        aClicar = true
        defer { aClicar = false }
        for (k, t) in [(0, CGEventType.mouseMoved)] + (1...max(1, vezes)).flatMap({ [($0, .leftMouseDown), ($0, .leftMouseUp)] }) {
            guard let e = CGEvent(mouseEventSource: nil, mouseType: t, mouseCursorPosition: p, mouseButton: .left) else { return "clique" }
            e.setIntegerValueField(.mouseEventClickState, value: Int64(k))
            e.post(tap: .cghidEventTap)
            try? await Task.sleep(for: .milliseconds(55))
        }
        if let antes { CGWarpMouseCursorPosition(antes); CGAssociateMouseAndMouseCursorPosition(1) }
        return nil
    }
}

let app = NSApplication.shared
let delegado = App()
app.delegate = delegado
app.setActivationPolicy(.regular)
let menu = NSMenu(), item = NSMenuItem(), sub = NSMenu()
sub.addItem(withTitle: "Sair do Meowdoku IA", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
item.submenu = sub; menu.addItem(item); app.mainMenu = menu
app.run()
