"""Desenha os gráficos do README a partir dos resultados e dos pesos verdadeiros.

Uso: .venv/bin/python docs/graficos.py
"""
import json, math, sys
import numpy as np
import mlx.core as mx
sys.path.insert(0, "src")
from treinar import Rede, ler

T = {
    "claro": dict(ink="#2b1b3d", suave="#6a5b7b", linha="#e6dfec", fundo="#ffffff", caixa="#f7f3fa", rosa="#d92b63", azul="#2a6fdb", cinza="#b9aec5", vista="#ffc21f", rampa=["#5b97ee", "#2a6fdb", "#12356f"]),
    "escuro": dict(ink="#f0e9f7", suave="#b3a6c3", linha="#2d2838", fundo="#0d1117", caixa="#171923", rosa="#f0588a", azul="#4a8ff0", cinza="#5f566d", vista="#e0a91b", rampa=["#3d74cf", "#74a9f7", "#cfe1ff"]),
}
CORES = ["#ff9eb5", "#8fd3ff", "#ffd166", "#a5e3a0", "#c9a7ff", "#ffb26b", "#7fe0d0", "#e9e2d3"]
TINTA = "#2b1b3d"
FONTE = "font-family='ui-rounded, SF Pro Rounded, Nunito, Segoe UI, Helvetica, Arial, sans-serif'"
GATO = ("<path d='M9 13q0-6 6-3l10 7q7-2 14 0l10-7q6-3 6 3v23q0 20-23 20T9 36z' fill='#fff' stroke='#2b1b3d' stroke-width='3.5' stroke-linejoin='round'/><path d='M14 16v9l7-5zM50 16v9l-7-5z' fill='#ff9eb5'/>"
        "<path d='M27 18v6M32 17v8M37 18v6' stroke='#ff9d3c' stroke-width='3.5' stroke-linecap='round'/><ellipse cx='22' cy='35' rx='4' ry='5' fill='#2b1b3d'/><ellipse cx='42' cy='35' rx='4' ry='5' fill='#2b1b3d'/>"
        "<path d='M29.5 41h5L32 44z' fill='#e5386d'/><path d='M32 44q-1 5-6 4M32 44q1 5 6 4M5 38l9 1M5 45l9-2M59 38l-9 1M59 45l-9-2' fill='none' stroke='#2b1b3d' stroke-width='2.2' stroke-linecap='round'/>")


def svg(nome, w, h, corpo, titulo):
    for tema, c in T.items():
        open(f"docs/{nome}-{tema}.svg", "w").write(f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' role='img' {FONTE}><title>{titulo}</title>{corpo(c)}</svg>\n")


def txt(x, y, s, c, t=15, a="start", p=400):
    return f"<text x='{x:.1f}' y='{y:.1f}' font-size='{t}' fill='{c}' text-anchor='{a}' font-weight='{p}'>{s}</text>"


def tabuleiro(x, y, L, n, reg, gatos=(), prob=None, alvo=None):
    P = L / n; o = f"<g transform='translate({x} {y})'><clipPath id='c{x}{y}'><rect width='{L}' height='{L}' rx='10'/></clipPath><g clip-path='url(#c{x}{y})'>"
    for i in range(n * n):
        o += f"<rect x='{i % n * P:.2f}' y='{i // n * P:.2f}' width='{P + .4:.2f}' height='{P + .4:.2f}' fill='{CORES[reg[i]]}'/>"
    for i in range(n * n):
        a, b = i % n * P, i // n * P
        for viz, (x1, y1, x2, y2) in ((i + 1 if i % n < n - 1 else -1, (a + P, b, a + P, b + P)), (i + n if i // n < n - 1 else -1, (a, b + P, a + P, b + P))):
            if viz >= 0: o += f"<path d='M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}' stroke='{TINTA}' stroke-width='{2.6 if reg[viz] != reg[i] else .8}' stroke-opacity='{1 if reg[viz] != reg[i] else .25}' stroke-linecap='round'/>"
        if i in gatos: o += f"<g transform='translate({a + P * .08:.1f} {b + P * .08:.1f}) scale({P * .84 / 64:.3f})'>{GATO}</g>"
        elif prob is not None and prob[i] > .004: o += f"<circle cx='{a + P / 2:.1f}' cy='{b + P / 2:.1f}' r='{math.sqrt(prob[i]) * P * .33:.1f}' fill='{TINTA}' fill-opacity='.62'/>"
        if i == alvo: o += f"<rect x='{a + P * .08:.1f}' y='{b + P * .08:.1f}' width='{P * .84:.1f}' height='{P * .84:.1f}' rx='{P * .2:.1f}' fill='none' stroke='{TINTA}' stroke-width='3'/>"
    return o + f"</g><rect width='{L}' height='{L}' rx='10' fill='none' stroke='{TINTA}' stroke-width='3'/></g>"


def probs(ficheiro, reg, estado, n):
    r = Rede(); r.load_weights(ficheiro)
    return np.array(mx.sigmoid(r(mx.array(reg[None]), mx.array(estado[None]), n)))[0], r


# ------------------------------------------------ 1. o desenho da rede
regs, gatos = ler("dados/teste_5.bin", 5)
k = next(i for i in range(300) if sorted(np.bincount(regs[i], minlength=5))[0] >= 2 and sorted(np.bincount(regs[i], minlength=5))[-1] <= 9)
reg5, sol5 = regs[k], np.where(gatos[k])[0]; est = np.zeros(25, np.uint8); est[sol5[0]] = 1
p5, rede = probs("modelos/novo/final.safetensors", reg5, est, 5)
W1, W2, W3, W4 = np.array(rede.entrada.weight), np.array(rede.blocos[0].a.weight), np.array(rede.blocos[0].b.weight), np.array(rede.saida.weight)


def desenho(c):
    o = ""
    Y = lambda n, i, topo=92, alt=236: topo + alt * (i + .5) / n
    def coluna(x, n, cor, r=9):
        return "".join(f"<circle cx='{x}' cy='{Y(n, i):.1f}' r='{r}' fill='{cor[i] if isinstance(cor, list) else cor}' stroke='{c['fundo']}' stroke-width='2'/>" for i in range(n))
    def fios(x1, n1, x2, n2, w):   # as linhas são pesos verdadeiros da rede
        m = np.abs(w).max(); return "".join(f"<path d='M{x1} {Y(n1, i):.1f}L{x2} {Y(n2, j):.1f}' stroke='{c['azul'] if w[j, i] > 0 else c['rosa']}' stroke-width='{.4 + 2.4 * abs(w[j, i]) / m:.2f}' stroke-opacity='{.18 + .6 * abs(w[j, i]) / m:.2f}'/>" for i in range(n1) for j in range(n2))
    o += txt(110, 46, "O tabuleiro", c["ink"], 19, "middle", 700) + tabuleiro(10, 110, 200, 5, reg5, {int(sol5[0])})
    o += txt(110, 340, "livre, gato ou falhada", c["suave"], 14, "middle") + txt(110, 359, "+ linha, coluna e cor", c["suave"], 14, "middle")
    # moldura dos 6 blocos
    for d in (16, 8, 0): o += f"<rect x='{362 + d}' y='{70 - d * .8}' width='350' height='278' rx='18' fill='{c['caixa']}' stroke='{c['cinza']}' stroke-width='1.5'/>"
    o += txt(545, 34, "6 blocos iguais, uns a seguir aos outros", c["ink"], 19, "middle", 700)
    q = lambda M, a, b: M[np.linspace(0, M.shape[0] - 1, a).astype(int)][:, np.linspace(0, M.shape[1] - 1, b).astype(int)]
    o += f"<path d='M214 210H252' stroke='{c['cinza']}' stroke-width='3' marker-end='none'/><path d='M250 203l10 7-10 7z' fill='{c['cinza']}'/>"
    o += fios(290, 7, 410, 6, q(W1, 6, 7)) + fios(410, 6, 540, 8, q(W2, 8, 6)) + fios(540, 8, 665, 8, q(W3, 8, 8)) + fios(665, 8, 775, 1, q(W4, 1, 8))
    o += coluna(290, 7, c["cinza"]) + coluna(410, 6, c["ink"], 11) + coluna(540, 8, c["azul"]) + coluna(665, 8, c["azul"]) + coluna(775, 1, c["rosa"], 14)
    for x, a, b in ((290, "23 números", "por casa"), (410, "6 vistas", "de 64"), (540, "64", "neurónios"), (665, "64", "neurónios"), (775, "1 nota", "por casa")):
        o += txt(x, 372, a, c["ink"], 15, "middle", 700) + txt(x, 391, b, c["suave"], 14, "middle")
    o += f"<path d='M792 210H812' stroke='{c['cinza']}' stroke-width='3'/><path d='M810 203l10 7-10 7z' fill='{c['cinza']}'/>"
    o += txt(930, 46, "Onde acha que há gatos", c["ink"], 19, "middle", 700) + tabuleiro(830, 110, 200, 5, reg5, {int(sol5[0])}, p5, int(np.argmax(np.where(est, 0, p5))))
    o += txt(930, 340, "ponto maior = mais certeza", c["suave"], 14, "middle")
    o += f"<rect x='300' y='417' width='26' height='4' rx='2' fill='{c['azul']}'/>" + txt(334, 424, "peso positivo (a favor)", c["suave"], 14) + f"<rect x='510' y='417' width='26' height='4' rx='2' fill='{c['rosa']}'/>" + txt(544, 424, "peso negativo (contra)", c["suave"], 14) + txt(716, 424, "grossura = força do peso", c["suave"], 14)
    # as seis vistas
    o += f"<path d='M20 450H1020' stroke='{c['linha']}'/>" + txt(520, 486, "As 6 vistas: em cada bloco, cada casa junta o que se passa…", c["ink"], 19, "middle", 700)
    eu = 12; R, C = eu // 5, eu % 5
    vistas = [("nela própria", lambda r, k: (r, k) == (R, C)), ("na linha", lambda r, k: r == R), ("na coluna", lambda r, k: k == C), ("na sua cor", lambda r, k: reg5[r * 5 + k] == reg5[eu]), ("nas vizinhas", lambda r, k: abs(r - R) <= 1 and abs(k - C) <= 1), ("no tabuleiro todo", lambda r, k: True)]
    for v, (nome, f) in enumerate(vistas):
        x0 = 45 + v * 166; L = 22
        for i in range(25):
            r, k_ = divmod(i, 5); liga = f(r, k_)
            o += f"<rect x='{x0 + k_ * L + 1}' y='{510 + r * L + 1}' width='{L - 2}' height='{L - 2}' rx='4' fill='{c['vista'] if liga else c['linha']}'/>"
        o += f"<rect x='{x0 + C * L + 1}' y='{510 + R * L + 1}' width='{L - 2}' height='{L - 2}' rx='4' fill='{c['ink']}'/>" + txt(x0 + 55, 642, nome, c["ink"], 15, "middle")
    return o


svg("rede", 1040, 660, desenho, "Desenho da rede neuronal: o tabuleiro entra, passa por 6 blocos de neurónios e sai uma nota por casa")

# ------------------------------------------------ 2. primeiro as regras, depois o raciocínio
hist = json.load(open("modelos/novo/historico.json"))


def curvas(c):
    o = ""; X0, X1 = math.log10(1000), math.log10(1_000_448)
    for px, chave, tit, sub, topo in ((0, "ilegais", "Primeiro aprende as regras…", "Jogadas que quebram uma regra à vista", .4), (520, "vitorias", "…e só depois a raciocinar", "Puzzles ganhos (menos de 3 erros)", 1)):
        a, b, y0, y1 = px + 52, px + 500, 104, 330
        x = lambda g: a + (math.log10(max(g, 1000)) - X0) / (X1 - X0) * (b - a); y = lambda v: y1 - v / topo * (y1 - y0)
        o += txt(px + 8, 28, tit, c["ink"], 20, p=700) + txt(px + 8, 52, sub, c["suave"], 15)
        for q in range(5): v = topo * q / 4; o += f"<path d='M{a} {y(v):.1f}H{b}' stroke='{c['linha']}'/>" + txt(a - 8, y(v) + 5, f"{v * 100:.0f}%", c["suave"], 13, "end")
        for g, s in ((1000, "1000"), (10000, "10 mil"), (100000, "100 mil"), (1000000, "1 milhão")): o += txt(x(g), 352, s, c["suave"], 13, "start" if g == 1000 else "end" if g == 1000000 else "middle")
        o += f"<path d='M{x(5120):.1f} {y0 - 8}V{y1}' stroke='{c['suave']}' stroke-width='1.5' stroke-dasharray='6 4'/>" + txt(x(5120) + (6 if px == 0 else -6), y0 - 12, "5 mil jogos", c["suave"], 13, "start" if px == 0 else "end")
        for cor, n in zip(c["rampa"], ("5", "8", "10")):
            pts = [(x(h["jogos"]), y(h["res"][n][chave])) for h in hist if h["jogos"] >= 1000]
            o += f"<polyline fill='none' stroke='{cor}' stroke-width='2.5' stroke-linejoin='round' stroke-linecap='round' points='{' '.join(f'{p:.1f},{q:.1f}' for p, q in pts)}'/>"
    for i, (cor, n) in enumerate(zip(c["rampa"], ("5×5", "8×8", "10×10"))): o += f"<rect x='{390 + i * 90}' y='384' width='22' height='5' rx='2.5' fill='{cor}'/>" + txt(419 + i * 90, 392, n, c["ink"], 15)
    return o + txt(520, 420, "jogos treinados (cada passo para a direita é 10 vezes mais)", c["suave"], 13, "middle")


svg("aprender", 1040, 432, curvas, "Aos 5 mil jogos a rede já quase não quebra regras, mas só começa a ganhar tabuleiros grandes depois")

# ------------------------------------------------ 3. o mesmo puzzle visto em três alturas
regs, gatos = ler("dados/teste_8.bin", 8)
FOTOS = [("foto_0", "Sem treino", "Não faz ideia"), ("foto_6000", "6 mil jogos", "Conhece as regras, hesita"), ("final", "1 milhão de jogos", "Sabe onde estão os 8 gatos")]


def escolhe():
    for i in range(200):   # um puzzle com regiões variadas em que a rede treinada tem muita certeza
        t = np.bincount(regs[i], minlength=8)
        if t.max() <= 17 and t.min() >= 2:
            p = probs("modelos/novo/final.safetensors", regs[i], np.zeros(64, np.uint8), 8)[0]
            if p[gatos[i] == 1].mean() > .9: return i


i8 = escolhe(); e8 = np.zeros(64, np.uint8); P8 = [probs(f"modelos/novo/{f}.safetensors", regs[i8], e8, 8)[0] for f, _, _ in FOTOS]


def olhos(c):
    return "".join(txt(20 + k * 345 + 155, 28, t, c["ink"], 20, "middle", 700) + tabuleiro(20 + k * 345, 46, 310, 8, regs[i8], prob=P8[k]) + txt(20 + k * 345 + 155, 384, s, c["suave"], 16, "middle") for k, (_, t, s) in enumerate(FOTOS))


svg("olhar", 1040, 400, olhos, "O mesmo puzzle visto pela rede sem treino, com 6 mil jogos e com 1 milhão de jogos")

# ------------------------------------------------ 4. aprender com os erros
R = json.load(open("docs/resultados.json"))["estudar_erros"]


def barras(c):
    o = txt(8, 28, "Aprende mais com os próprios erros", c["ink"], 20, p=700) + txt(8, 52, f"Puzzles difíceis que nunca viu e que passou a resolver à primeira, em {R['total']}", c["suave"], 15)
    for i, (n, k) in enumerate((("Antes de estudar", "antes"), ("Depois de 14 puzzles normais", "14 puzzles normais"), ("Depois de 14 erros seus", "14 erros seus"))):
        y = 78 + i * 44; w = R[k] / 60 * 640
        o += txt(262, y + 17, n, c["ink"], 16, "end") + f"<path d='M276 {y}h{max(w - 4, 1):.1f}q4 0 4 4v16q0 4-4 4h-{max(w - 4, 1):.1f}z' fill='{c['rosa'] if i == 2 else c['cinza']}'/>" + txt(276 + w + 12, y + 18, str(R[k]), c["ink"], 18, p=700)
    return o + f"<path d='M276 70V204' stroke='{c['suave']}'/>"


svg("erros", 1040, 220, barras, "Depois de estudar 14 erros seus a rede resolve 58 de 113 puzzles difíceis, contra 31 com puzzles normais e 2 antes")
print("puzzle 5x5", k, "puzzle 8x8", i8, [np.round(p[gatos[i8] == 1].mean(), 3) for p in P8])
