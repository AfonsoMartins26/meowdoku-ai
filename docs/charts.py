"""Draws the pictures of the README from the real results and the real weights.

    python docs/charts.py
"""
import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, "neural_network")
from game import read_puzzles, symmetries
from network import CAT, load

THEMES = {
    "light": dict(ink="#2b1b3d", quiet="#6a5b7b", line="#e6dfec", back="#ffffff", box="#f7f3fa", pink="#d92b63", blue="#2a6fdb", grey="#b9aec5", view="#ffc21f", ramp=["#5b97ee", "#2a6fdb", "#12356f"]),
    "dark": dict(ink="#f0e9f7", quiet="#b3a6c3", line="#2d2838", back="#0d1117", box="#171923", pink="#f0588a", blue="#4a8ff0", grey="#5f566d", view="#e0a91b", ramp=["#3d74cf", "#74a9f7", "#cfe1ff"]),
}
REGIONS = ["#ff9eb5", "#8fd3ff", "#ffd166", "#a5e3a0", "#c9a7ff", "#ffb26b", "#7fe0d0", "#e9e2d3"]
LINE = "#2b1b3d"
FONT = "font-family='ui-rounded, SF Pro Rounded, Nunito, Segoe UI, Helvetica, Arial, sans-serif'"
CAT_FACE = (
    "<path d='M9 13q0-6 6-3l10 7q7-2 14 0l10-7q6-3 6 3v23q0 20-23 20T9 36z' fill='#fff' stroke='#2b1b3d' stroke-width='3.5' stroke-linejoin='round'/><path d='M14 16v9l7-5zM50 16v9l-7-5z' fill='#ff9eb5'/>"
    "<path d='M27 18v6M32 17v8M37 18v6' stroke='#ff9d3c' stroke-width='3.5' stroke-linecap='round'/><ellipse cx='22' cy='35' rx='4' ry='5' fill='#2b1b3d'/><ellipse cx='42' cy='35' rx='4' ry='5' fill='#2b1b3d'/>"
    "<path d='M29.5 41h5L32 44z' fill='#e5386d'/><path d='M32 44q-1 5-6 4M32 44q1 5 6 4M5 38l9 1M5 45l9-2M59 38l-9 1M59 45l-9-2' fill='none' stroke='#2b1b3d' stroke-width='2.2' stroke-linecap='round'/>"
)


def write(name, width, height, draw, title):
    for theme, c in THEMES.items():
        Path(f"docs/{name}-{theme}.svg").write_text(f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' width='{width}' height='{height}' role='img' {FONT}><title>{title}</title>{draw(c)}</svg>\n")


def text(x, y, words, color, size=15, anchor="start", weight=400):
    return f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{color}' text-anchor='{anchor}' font-weight='{weight}'>{words}</text>"


def board(x, y, side, size, regions, cats=(), chances=None, best=None):
    p, out = side / size, f"<g transform='translate({x} {y})'><clipPath id='b{x}-{y}'><rect width='{side}' height='{side}' rx='10'/></clipPath><g clip-path='url(#b{x}-{y})'>"
    for i in range(size * size):
        out += f"<rect x='{i % size * p:.2f}' y='{i // size * p:.2f}' width='{p + .4:.2f}' height='{p + .4:.2f}' fill='{REGIONS[regions[i]]}'/>"
    for i in range(size * size):
        a, b = i % size * p, i // size * p
        for other, (x1, y1, x2, y2) in ((i + 1 if i % size < size - 1 else -1, (a + p, b, a + p, b + p)), (i + size if i // size < size - 1 else -1, (a, b + p, a + p, b + p))):
            if other >= 0:
                edge = regions[other] != regions[i]
                out += f"<path d='M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}' stroke='{LINE}' stroke-width='{2.6 if edge else .8}' stroke-opacity='{1 if edge else .25}' stroke-linecap='round'/>"
        if i in cats:
            out += f"<g transform='translate({a + p * .08:.1f} {b + p * .08:.1f}) scale({p * .84 / 64:.3f})'>{CAT_FACE}</g>"
        elif chances is not None and chances[i] > .004:
            out += f"<circle cx='{a + p / 2:.1f}' cy='{b + p / 2:.1f}' r='{math.sqrt(chances[i]) * p * .33:.1f}' fill='{LINE}' fill-opacity='.62'/>"
        if i == best:
            out += f"<rect x='{a + p * .08:.1f}' y='{b + p * .08:.1f}' width='{p * .84:.1f}' height='{p * .84:.1f}' rx='{p * .2:.1f}' fill='none' stroke='{LINE}' stroke-width='3'/>"
    return out + f"</g><rect width='{side}' height='{side}' rx='10' fill='none' stroke='{LINE}' stroke-width='3'/></g>"


def chances(network, regions, state, size):
    return np.array(mx.sigmoid(network(mx.array(regions[None]), mx.array(state[None]), size)))[0]


trained, games = load("models/board_network.safetensors")
history = json.loads(Path("models/training_history.json").read_text())
sizes = json.loads(Path("docs/results.json").read_text())

# ------------------------------------------------ the network
regions, cats = read_puzzles("data/test_5.bin", 5)
pick = next(i for i in range(len(regions)) if np.bincount(regions[i], minlength=5).min() >= 2 and np.bincount(regions[i], minlength=5).max() <= 9 and regions[i][12] == regions[i][7] and regions[i][12] in (regions[i][11], regions[i][13]))
example, solution = regions[pick], np.where(cats[pick])[0]
state = np.zeros(25, np.uint8)
state[solution[0]] = CAT
answer = chances(trained, example, state, 5)
embed, mix, revise, readout = (np.array(w) for w in (trained.embed.weight, trained.blocks[0].mix.weight, trained.blocks[0].revise.weight, trained.readout.weight))


def network_drawing(c):
    height = lambda n, i: 92 + 236 * (i + .5) / n
    sample = lambda w, a, b: w[np.linspace(0, w.shape[0] - 1, a).astype(int)][:, np.linspace(0, w.shape[1] - 1, b).astype(int)]

    def neurons(x, n, color, r=9):
        return "".join(f"<circle cx='{x}' cy='{height(n, i):.1f}' r='{r}' fill='{color}' stroke='{c['back']}' stroke-width='2'/>" for i in range(n))

    def wires(x1, n1, x2, n2, w):  # every line is a real weight of the trained network
        w = sample(w, n2, n1)
        top = np.abs(w).max()
        return "".join(f"<path d='M{x1} {height(n1, i):.1f}L{x2} {height(n2, j):.1f}' stroke='{c['blue'] if w[j, i] > 0 else c['pink']}' stroke-width='{.4 + 2.4 * abs(w[j, i]) / top:.2f}' stroke-opacity='{.18 + .6 * abs(w[j, i]) / top:.2f}'/>" for i in range(n1) for j in range(n2))

    out = text(110, 46, "The board", c["ink"], 19, "middle", 700) + board(10, 110, 200, 5, example, {int(solution[0])}) + text(110, 340, "of any size", c["quiet"], 14, "middle")
    for d in (16, 8, 0):
        out += f"<rect x='{362 + d}' y='{70 - d * .8}' width='350' height='278' rx='18' fill='{c['box']}' stroke='{c['grey']}' stroke-width='1.5'/>"
    out += text(545, 34, f"{len(trained.blocks)} identical blocks, one after another", c["ink"], 19, "middle", 700)
    out += f"<path d='M214 210H252' stroke='{c['grey']}' stroke-width='3'/><path d='M250 203l10 7-10 7z' fill='{c['grey']}'/>"
    out += wires(290, 3, 410, 8, embed) + wires(410, 8, 540, 8, mix) + wires(540, 8, 665, 8, revise) + wires(665, 8, 775, 1, readout)
    out += neurons(290, 3, c["grey"], 11) + neurons(410, 8, c["ink"], 10) + neurons(540, 8, c["blue"]) + neurons(665, 8, c["blue"]) + neurons(775, 1, c["pink"], 14)
    hidden = embed.shape[0]
    for x, a, b in ((290, "3 numbers", "free, cat, wrong"), (410, "8 views", f"of {hidden}"), (540, str(hidden), "neurons"), (665, str(hidden), "neurons"), (775, "1 score", "per cell")):
        out += text(x, 372, a, c["ink"], 15, "middle", 700) + text(x, 391, b, c["quiet"], 14, "middle")
    out += f"<path d='M792 210H812' stroke='{c['grey']}' stroke-width='3'/><path d='M810 203l10 7-10 7z' fill='{c['grey']}'/>"
    out += text(930, 46, "Where it thinks cats are", c["ink"], 19, "middle", 700) + board(830, 110, 200, 5, example, {int(solution[0])}, answer, int(np.argmax(np.where(state, 0, answer)))) + text(930, 340, "bigger dot = more certain", c["quiet"], 14, "middle")
    out += f"<rect x='262' y='417' width='26' height='4' rx='2' fill='{c['blue']}'/>" + text(296, 424, "positive weight (in favour)", c["quiet"], 14) + f"<rect x='492' y='417' width='26' height='4' rx='2' fill='{c['pink']}'/>" + text(526, 424, "negative weight (against)", c["quiet"], 14) + text(716, 424, "thickness = strength", c["quiet"], 14)

    out += f"<path d='M20 450H1020' stroke='{c['line']}'/>" + text(520, 486, "The 8 views: in every block, each cell gathers what is going on in…", c["ink"], 19, "middle", 700)
    me = 12
    R, C = divmod(me, 5)
    same = lambda r, k: example[r * 5 + k] == example[me]
    views = [("itself", lambda r, k: (r, k) == (R, C)), ("its row", lambda r, k: r == R), ("its column", lambda r, k: k == C), ("its colour", same), ("its neighbours", lambda r, k: abs(r - R) <= 1 and abs(k - C) <= 1),
             ("the board", lambda r, k: True), ("colour + row", lambda r, k: r == R and same(r, k)), ("colour + column", lambda r, k: k == C and same(r, k))]
    for v, (name, inside) in enumerate(views):
        x0, s = 20 + v * 128, 20
        for i in range(25):
            r, k = divmod(i, 5)
            out += f"<rect x='{x0 + k * s + 1}' y='{510 + r * s + 1}' width='{s - 2}' height='{s - 2}' rx='4' fill='{c['ink'] if i == me else c['view'] if inside(r, k) else c['line']}'/>"
        out += text(x0 + 50, 634, name, c["ink"], 15, "middle")
    return out


write("network", 1040, 660, network_drawing, "The neural network: the board goes in, passes through identical blocks of neurons, and every cell gets a score")


# ------------------------------------------------ first the rules, then the reasoning
def learning_curves(c):
    out, last = "", history[-1]["games"]
    low, high = 3, math.log10(last)
    for left, key, title, subtitle, top in ((0, "illegal", "First it learns the rules…", "Tries that break a rule already visible", .4), (520, "won", "…and only then to reason", "Puzzles won (fewer than 3 mistakes)", 1)):
        a, b, y0, y1 = left + 52, left + 500, 104, 330
        x = lambda g: a + (math.log10(max(g, 1000)) - low) / (high - low) * (b - a)
        y = lambda v: y1 - min(v, top) / top * (y1 - y0)
        out += text(left + 8, 28, title, c["ink"], 20, weight=700) + text(left + 8, 52, subtitle, c["quiet"], 15)
        for q in range(5):
            out += f"<path d='M{a} {y(top * q / 4):.1f}H{b}' stroke='{c['line']}'/>" + text(a - 8, y(top * q / 4) + 5, f"{top * q / 4 * 100:.0f}%", c["quiet"], 13, "end")
        for g, name in ((1000, "1,000"), (10000, "10,000"), (100000, "100,000"), (1000000, "1 million")):
            if g <= last * 1.01:
                out += text(x(g), 352, name, c["quiet"], 13, "start" if g == 1000 else "end" if g > last * .7 else "middle")
        for color, size in zip(c["ramp"], ("5", "10", "14")):
            points = [(x(h["games"]), y(h["results"][size][key])) for h in history if h["games"] >= 1000]
            out += f"<polyline fill='none' stroke='{color}' stroke-width='2.5' stroke-linejoin='round' stroke-linecap='round' points='{' '.join(f'{p:.1f},{q:.1f}' for p, q in points)}'/>"
    for i, (color, name) in enumerate(zip(c["ramp"], ("5×5", "10×10", "14×14"))):
        out += f"<rect x='{385 + i * 95}' y='384' width='22' height='5' rx='2.5' fill='{color}'/>" + text(414 + i * 95, 392, name, c["ink"], 15)
    return out + text(520, 420, "games played while training (each step to the right is 10 times more)", c["quiet"], 13, "middle")


write("learning", 1040, 432, learning_curves, "The network stops breaking the rules long before it starts winning big boards")

# ------------------------------------------------ the same puzzle at three moments
def remember_moments(run):
    """Writes down what the network thought of one puzzle at three moments of a training run."""
    regions, cats = read_puzzles("data/test_8.bin", 8)
    empty = np.zeros(64, np.uint8)
    counts = [np.bincount(r, minlength=8) for r in regions[:200]]
    pick = next(i for i, n in enumerate(counts) if n.max() <= 17 and n.min() >= 2 and chances(trained, regions[i], empty, 8)[cats[i] == 1].mean() > .9)
    moments = []
    for file, caption in ((run / "snapshot_0.safetensors", "No idea"), (run / "snapshot_1500.safetensors", "Bets on the small colours"), (Path("models/board_network.safetensors"), "Knows where the 8 cats are")):
        network, played = load(file)
        title = "Before training" if played == 0 else f"{played:,} games" if played < 1e6 else f"{played / 1e6:.0f} million games"
        moments.append(dict(title=title, caption=caption, chances=[round(float(x), 4) for x in chances(network, regions[pick], empty, 8)]))
    Path("docs/moments.json").write_text(json.dumps(dict(regions=regions[pick].tolist(), cats=np.where(cats[pick])[0].tolist(), moments=moments)))


if (Path("runs/latest") / "snapshot_1500.safetensors").exists():
    remember_moments(Path("runs/latest"))
MOMENTS = json.loads(Path("docs/moments.json").read_text())


def seeing(c):
    return "".join(text(175 + k * 345, 28, m["title"], c["ink"], 20, "middle", 700) + board(20 + k * 345, 46, 310, 8, MOMENTS["regions"], chances=m["chances"]) + text(175 + k * 345, 384, m["caption"], c["quiet"], 16, "middle") for k, m in enumerate(MOMENTS["moments"]))


write("seeing", 1040, 400, seeing, "The same puzzle seen by the network before training, after a few games and at the end")


# ------------------------------------------------ any size
def any_size(c):
    rows, left, width = sizes["sizes"], 52, 960
    step, y0, y1 = width / len(rows), 96, 300
    out = text(8, 28, "It plays sizes it has never seen", c["ink"], 20, weight=700) + text(8, 52, "Puzzles solved without a single mistake", c["quiet"], 15)
    for q in range(5):
        y = y1 - (y1 - y0) * q / 4
        out += f"<path d='M{left} {y:.1f}H{left + width}' stroke='{c['line']}'/>" + text(left - 8, y + 5, f"{q * 25}%", c["quiet"], 13, "end")
    for i, row in enumerate(rows):
        x, h, w = left + step * (i + .5) - 12, (y1 - y0) * row["perfect"], 24
        color = c["blue"] if row["trained"] else c["pink"]
        out += f"<path d='M{x:.1f} {y1}v-{max(h - 4, 0):.1f}q0-4 4-4h{w - 8}q4 0 4 4v{max(h - 4, 0):.1f}z' fill='{color}'/>" + text(x + w / 2, y1 - h - 8, f"{row['perfect'] * 100:.0f}%", c["ink"], 14, "middle", 700) + text(x + w / 2, y1 + 22, f"{row['size']}×{row['size']}", c["ink"], 14, "middle")
    out += f"<rect x='330' y='346' width='14' height='14' rx='4' fill='{c['blue']}'/>" + text(352, 358, "sizes it trained on", c["ink"], 15) + f"<rect x='520' y='346' width='14' height='14' rx='4' fill='{c['pink']}'/>" + text(542, 358, "sizes it had never seen", c["ink"], 15)
    return out


write("sizes", 1040, 372, any_size, "Puzzles solved without mistakes by board size, including sizes the network never trained on")


# ------------------------------------------------ learning from its own mistakes
def mistakes(c):
    m = sizes["mistakes"]
    bars = [("Before studying", m["before"]), (f"After {m['studied']} ordinary puzzles", m["ordinary"]), (f"After {m['studied']} of its own mistakes", m["mistakes"])]
    out = text(8, 28, "It learns more from its own mistakes", c["ink"], 20, weight=700) + text(8, 52, f"Hard puzzles it had never seen and now solves at the first try, out of {m['total']}", c["quiet"], 15)
    for i, (name, value) in enumerate(bars):
        y, w = 78 + i * 44, value / max(v for _, v in bars) * 640
        out += text(282, y + 17, name, c["ink"], 16, "end") + f"<path d='M296 {y}h{max(w - 4, 1):.1f}q4 0 4 4v16q0 4-4 4h-{max(w - 4, 1):.1f}z' fill='{c['pink'] if i == 2 else c['grey']}'/>" + text(296 + w + 12, y + 18, str(value), c["ink"], 18, weight=700)
    return out + f"<path d='M296 70V204' stroke='{c['quiet']}'/>"


write("mistakes", 1040, 220, mistakes, "After studying its own mistakes the network solves more hard puzzles than after studying ordinary ones")


# ------------------------------------------------ how it studies a level
def studying(c):
    wide, high, gap, down = 320, 268, 40, 48
    spots = [(0, 0), (1, 0), (2, 0), (2, 1), (1, 1), (0, 1)]  # clockwise, because it goes round and round
    at = [(2 + a * (wide + gap), 2 + b * (high + down)) for a, b in spots]
    titles = ["A level it has just solved", "Seen from every side", "Mixed with practice", "A student learns from it", "Then comes an exam", "It looks for its mistakes"]
    captions = [("It knows where every cat goes,", "so it can check its own ideas."), ("Turned, mirrored and half solved:", "one level becomes many lessons."), ("If it only studied the last level,", "it would forget all the others."),
                ("The network that plays follows slowly,", "so one odd level cannot upset it."), ("It has to do about as well as", "the network it started from."), ("The ones it gets wrong", "are the next ones to study.")]
    out = ""
    for k, ((x, y), title, lines) in enumerate(zip(at, titles, captions)):
        out += f"<rect x='{x}' y='{y}' width='{wide}' height='{high}' rx='18' fill='{c['box']}' stroke='{c['line']}' stroke-width='1.5'/><circle cx='{x + 30}' cy='{y + 31}' r='14' fill='{c['ink']}'/>"
        out += text(x + 30, y + 36.5, str(k + 1), c["back"], 16, "middle", 700) + text(x + 54, y + 37, title, c["ink"], 18, weight=700)
        out += "".join(text(x + wide / 2, y + high - 38 + 20 * i, line, c["quiet"], 15, "middle") for i, line in enumerate(lines))

    def arrow(x, y, turn):
        return f"<g transform='translate({x} {y}) rotate({turn})'><path d='M-13 0H5' stroke='{c['grey']}' stroke-width='3.5' stroke-linecap='round'/><path d='M3-8l12 8-12 8z' fill='{c['grey']}'/></g>"

    middle = high / 2 + 2
    out += arrow(2 + wide + gap / 2, middle, 0) + arrow(2 + 2 * wide + 1.5 * gap, middle, 0) + arrow(at[3][0] + wide / 2, high + 2 + down / 2, 90)
    out += arrow(2 + 2 * wide + 1.5 * gap, middle + high + down, 180) + arrow(2 + wide + gap / 2, middle + high + down, 180) + arrow(at[5][0] + wide / 2, high + 2 + down / 2, -90)
    out += text(at[5][0] + wide / 2 + 22, high + 2 + down / 2 + 5, "again, for 20 seconds", c["quiet"], 14)

    # 1: the level   2: the same one from its 8 sides, at different moments
    x, y = at[0]
    out += board(x + 95, y + 64, 130, 5, example, set(solution.tolist()))
    x, y = at[1]
    shown = np.random.default_rng(3)
    for k, way in enumerate(symmetries(5)):
        seen, where = example[way], np.where(cats[pick][way])[0]
        some = set(shown.permutation(where)[:shown.integers(0, 5)].tolist())
        out += f"<g transform='translate({x + 26 + k % 4 * 70} {y + 64 + k // 4 * 70}) scale(.5)'>" + board(k * 1000, 0, 118, 5, seen, some).replace(f"translate({k * 1000} 0)", "translate(0 0)") + "</g>"

    # 3: how much each kind of puzzle counts
    x, y = at[2]
    parts = [(c["pink"], 3, "15%", "this level"), (c["blue"], 3, "15%", "levels from before"), (c["grey"], 14, "70%", "brand-new puzzles")]
    colors = [color for color, count, _, _ in parts for _ in range(count)]
    out += "".join(f"<rect x='{x + 31 + k % 10 * 26}' y='{y + 62 + k // 10 * 26}' width='22' height='22' rx='6' fill='{color}'/>" for k, color in enumerate(colors))
    for k, (color, _, share, name) in enumerate(parts):
        out += f"<rect x='{x + 62}' y='{y + 128 + k * 25}' width='14' height='14' rx='4' fill='{color}'/>" + text(x + 124, y + 140 + k * 25, share, c["ink"], 16, "end", 700) + text(x + 134, y + 140 + k * 25, name, c["ink"], 15)

    # 4: the student and the network that plays
    x, y = at[3]

    def little_network(x, y, color):
        layers = [(x + 34 * a, [y + 26 * (i - (n - 1) / 2) for i in range(n)]) for a, n in enumerate((3, 4, 1))]
        wires = "".join(f"<path d='M{x1} {y1:.1f}L{x2} {y2:.1f}' stroke='{color}' stroke-opacity='.4' stroke-width='1.6'/>" for (x1, a), (x2, b) in zip(layers, layers[1:]) for y1 in a for y2 in b)
        return wires + "".join(f"<circle cx='{x1}' cy='{y1:.1f}' r='7' fill='{color}'/>" for x1, a in layers for y1 in a)

    out += little_network(x + 44, y + 103, c["pink"]) + little_network(x + 200, y + 103, c["blue"]) + arrow(x + 156, y + 103, 0) + text(x + 157, y + 89, "1%", c["ink"], 16, "middle", 700)
    out += text(x + 78, y + 172, "the student", c["ink"], 15, "middle", 700) + text(x + 78, y + 190, "learns fast", c["quiet"], 14, "middle") + text(x + 234, y + 172, "the one that plays", c["ink"], 15, "middle", 700) + text(x + 234, y + 190, "1% closer each step", c["quiet"], 14, "middle")

    # 5: the exam
    x, y = at[4]
    out += text(x + 78, y + 127, "450", c["ink"], 38, "middle", 700) + text(x + 78, y + 149, "puzzles, always", c["quiet"], 14, "middle") + text(x + 78, y + 167, "the same ones", c["quiet"], 14, "middle")
    for level, color, mark, title, what in ((92, c["blue"], "M-6 0l4 5 8-10", "Pass", "the new weights stay"), (160, c["pink"], "M-5-5l10 10M5-5l-10 10", "Fail", "they are thrown away")):
        out += f"<path d='M{x + 134} {y + 126}C{x + 150} {y + 126} {x + 144} {y + level} {x + 160} {y + level}' fill='none' stroke='{c['grey']}' stroke-width='2.5'/><circle cx='{x + 174}' cy='{y + level}' r='13' fill='{color}'/>"
        out += f"<path transform='translate({x + 174} {y + level})' d='{mark}' fill='none' stroke='#fff' stroke-width='3' stroke-linecap='round' stroke-linejoin='round'/>" + text(x + 195, y + level - 1, title, c["ink"], 16, weight=700) + text(x + 195, y + level + 17, what.split(" ", 2)[0] + " " + what.split(" ", 2)[1], c["quiet"], 14) + text(x + 195, y + level + 34, what.split(" ", 2)[2], c["quiet"], 14)

    # 6: a batch of new puzzles, with as many mistakes as it usually makes
    x, y = at[5]
    right = np.mean([row["perfect"] for row in sizes["sizes"] if 10 <= row["size"] <= 14])
    wrong = set(np.random.default_rng(8).permutation(96)[:round(96 * (1 - right))].tolist())
    out += "".join(f"<rect x='{x + 33 + k % 16 * 16}' y='{y + 62 + k // 16 * 16}' width='13' height='13' rx='4' fill='{c['pink'] if k in wrong else c['grey']}'/>" for k in range(96))
    out += text(x + wide / 2, y + 184, f"96 new puzzles, about {len(wrong)} mistakes", c["ink"], 15, "middle", 700)
    return out


write("studying", 1044, 588, studying, "How it studies a level: it looks at it from every side, mixes it with practice, a copy learns from it, an exam decides whether the new weights stay, and then it looks for its own mistakes and starts again")


# ------------------------------------------------ how the pieces fit together
def weights_in(file):
    return sum(w.size for name, w in mx.load(f"models/{file}.safetensors").items() if not name.startswith("exam"))


def pieces(c):
    def card(x, y, w, h, fill=None):
        return f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='18' fill='{fill or c['box']}' stroke='{c['line']}' stroke-width='1.5'/>"

    def arrow(x1, y1, x2, y2, words, above=True):
        turn = math.degrees(math.atan2(y2 - y1, x2 - x1))
        head = f"<path transform='translate({x2} {y2}) rotate({turn})' d='M-10-8L4 0-10 8z' fill='{c['grey']}'/>"
        return f"<path d='M{x1} {y1}L{x2 - 8 * math.cos(math.radians(turn)):.1f} {y2}' stroke='{c['grey']}' stroke-width='3.5' stroke-linecap='round'/>" + head + text((x1 + x2) / 2, y1 + (-13 if above else 25), words, c["ink"], 15, "middle", 700)

    # the game
    out = card(2, 2, 250, 372) + text(127, 40, "Meowdoku", c["ink"], 20, "middle", 700) + text(127, 62, "the real game", c["quiet"], 15, "middle")
    out += board(42, 92, 170, 5, example, {int(k) for k in solution[:3]}) + "".join(f"<circle cx='{82 + 30 * k}' cy='300' r='11' fill='{c['line']}'/>" for k in range(4)) + text(127, 346, "an ordinary Mac window", c["quiet"], 14, "middle")
    # the app
    out += card(382, 2, 250, 372) + text(507, 40, "The Mac app", c["ink"], 20, "middle", 700) + text(507, 62, "Swift", c["quiet"], 15, "middle")
    out += f"<path d='M437 140q70-56 140 0q-70 56-140 0z' fill='{c['back']}' stroke='{c['ink']}' stroke-width='4' stroke-linejoin='round'/><circle cx='507' cy='140' r='20' fill='{c['blue']}'/><circle cx='507' cy='140' r='8' fill='{c['back']}'/>" + text(507, 198, "Eyes: finds the board", c["ink"], 15, "middle", 700)
    out += f"<path transform='translate(485 224) scale(1.9)' d='M9 14V4a3 3 0 0 1 6 0v8l7 2q3 1 2.500 4l-1.500 7q-.6 3-4 3h-6q-2.500 0-4-2l-6-8q-1.500-2 .5-3.500t4 .5z' fill='{c['back']}' stroke='{c['ink']}' stroke-width='2.1' stroke-linejoin='round'/>" + text(507, 308, "Hands: taps the cells", c["ink"], 15, "middle", 700)
    out += text(507, 346, "checks each answer before tapping", c["quiet"], 14, "middle")
    # the brain
    out += card(762, 2, 276, 372) + text(900, 40, "The brain", c["ink"], 20, "middle", 700) + text(900, 62, "Python, three networks", c["quiet"], 15, "middle")
    for k, (file, name, asks, color) in enumerate((("board_network", "Board network", "Where are the cats?", c["pink"]), ("button_network", "Button network", "Which button goes on?", c["blue"]), ("close_network", "Close network", "Where is the X of this ad?", c["view"]))):
        y = 84 + k * 82
        out += f"<rect x='780' y='{y}' width='240' height='72' rx='12' fill='{c['back']}' stroke='{c['line']}' stroke-width='1.5'/><rect x='780' y='{y + 14}' width='5' height='44' rx='2.5' fill='{color}'/>"
        out += text(798, y + 25, name, c["ink"], 16, weight=700) + text(798, y + 44, asks, c["quiet"], 14) + text(798, y + 62, f"{weights_in(file):,} weights", c["quiet"], 13)
    out += text(900, 354, "studies every level it plays", c["ink"], 15, "middle", 700)

    return out + arrow(262, 150, 372, 150, "picture") + arrow(372, 250, 262, 250, "taps", False) + arrow(642, 150, 752, 150, "question") + arrow(752, 250, 642, 250, "answer", False)


write("pieces", 1040, 376, pieces, "The app takes pictures of the game and asks the three networks, in Python, what to do. Then it taps")


# ------------------------------------------------ what the other two networks look at
def other_networks(c):
    def verdict(x, y, kind):
        color, mark = {"tap": (c["blue"], "M-5 0l3.500 4.500 7-9"), "wait": (c["view"], "M0-5v5l4 2.500"), "no": (c["grey"], "M-4.500-4.500l9 9M4.500-4.500l-9 9")}[kind]
        return f"<circle cx='{x}' cy='{y}' r='11' fill='{color}'/><path transform='translate({x} {y})' d='{mark}' fill='none' stroke='#fff' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round'/>"

    out = ""
    for x, title, subtitle in ((2, "Network 2: buttons", "Does pressing it move the game on?"), (532, "Network 3: ads", "Is there a way out in the top corners?")):
        out += f"<rect x='{x}' y='2' width='506' height='330' rx='18' fill='{c['box']}' stroke='{c['line']}' stroke-width='1.5'/>" + text(x + 24, 40, title, c["ink"], 20, weight=700) + text(x + 24, 64, subtitle, c["quiet"], 15)

    for k, (label, kind) in enumerate((("Continue", "tap"), ("Watch ad", "no"), ("Level 12", "tap"), ("Buy", "no"), ("Collect", "tap"), ("Install", "no"))):
        x, y = 26 + k % 2 * 236, 92 + k // 2 * 62
        out += f"<rect x='{x}' y='{y}' width='170' height='46' rx='23' fill='#ee9a35'/>" + text(x + 85, y + 30, label, "#ffffff", 19, "middle", 700) + verdict(x + 194, y + 23, kind)

    # the window that goes over the corner of an ad
    out += "<clipPath id='ad'><rect x='556' y='88' width='222' height='178' rx='12'/></clipPath><g clip-path='url(#ad)'><rect x='556' y='88' width='222' height='178' fill='#5b4bb5'/><circle cx='600' cy='250' r='92' fill='#8f6fe0'/><circle cx='742' cy='226' r='60' fill='#3c2f86'/><rect x='556' y='232' width='222' height='34' fill='#2f2468'/></g>"
    for k in range(4):
        out += f"<rect x='{584 + k * 33}' y='{128 - 5 * k}' width='38' height='38' rx='5' fill='none' stroke='#ffffff' stroke-width='2' stroke-dasharray='5 5' stroke-opacity='{.25 + .15 * k:.2f}'/>"
    out += f"<circle cx='746' cy='120' r='16' fill='#15102e'/><path d='M740 114l12 12M752 114l-12 12' stroke='#fff' stroke-width='3' stroke-linecap='round'/><rect x='724' y='98' width='44' height='44' rx='6' fill='none' stroke='{c['view']}' stroke-width='4'/>"

    def symbol(x, y, inside, width=34):
        return f"<rect x='{x}' y='{y - 17}' width='{width}' height='34' rx='17' fill='#241c33' stroke='{c['line']}' stroke-width='1.5'/><g transform='translate({x + 17} {y})' fill='#fff' stroke='#fff' stroke-width='2.6' stroke-linecap='round' stroke-linejoin='round'>{inside}</g>"

    skip = "<path d='M-6-6v12l8-6z' stroke-width='1.5'/><path d='M6-6v12' fill='none'/>"
    out += symbol(806, 112, "<path d='M-5.500-5.500l11 11M5.500-5.500l-11 11' fill='none'/>") + symbol(846, 112, skip)
    out += f"<rect x='886' y='95' width='60' height='34' rx='17' fill='#ffffff' stroke='{c['grey']}' stroke-width='1.5'/>" + text(916, 117, "Close", "#2b1b3d", 14, "middle") + verdict(964, 112, "tap") + text(981, 117, "taps it", c["ink"], 14, weight=700)
    out += symbol(806, 172, skip, 116) + text(836, 177, "Open store", "#ffffff", 14, weight=700) + verdict(942, 172, "wait") + text(960, 169, "waits for", c["ink"], 14, weight=700) + text(960, 186, "the X", c["ink"], 14, weight=700)
    out += symbol(806, 232, "<path d='M-8-2.500h3l5-4.500v14l-5-4.500h-3z' stroke-width='1.2'/><path d='M4-2.500l5 5M9-2.500l-5 5' fill='none' stroke-width='1.8'/>") + symbol(848, 232, "<path d='M-7 0h14M2-5l5 5-5 5' fill='none'/>") + symbol(890, 232, "") + text(907, 237, "5 s", "#ffffff", 13, "middle", 700) + verdict(946, 232, "no") + text(963, 237, "leaves it", c["ink"], 14, weight=700)
    out += text(255, 304, "It learned from 192,000 buttons drawn by a program", c["quiet"], 15, "middle") + text(785, 304, "It learned from 160,000 symbols drawn by a program, never from ads", c["quiet"], 15, "middle")
    return out


write("others", 1040, 334, other_networks, "The second network tells the buttons that move the game on from the others, and the third finds the X of an ad and leaves everything else alone")
