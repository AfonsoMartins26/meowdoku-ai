"""The third neural network: it finds the way out of an ad.

Ads all look different, but they are closed the same way: with a small X, or a "skip" symbol, in one
of the top corners. This network looks through a little window at every spot of those corners and
says what is there. It is a small convolutional network trained from scratch on symbols that this
program draws itself, together with the ones it must not touch: sound, arrows, countdowns, text...

    python neural_network/close_network.py        # writes models/close_network.safetensors
"""
import json
import math
import random
import time
from multiprocessing import Pool

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

SIDE = 24                      # the network sees squares of SIDE x SIDE pixels, in grey
WINDOWS = (20, 25, 32, 42)     # size of the window on the screen, in pixels
CLASSES = ["close", "skip", "arrow", "sound", "symbol", "text", "nothing"]
GOOD = 2                       # the first two are the way out
SURE = 0.9                     # how certain it has to be, in several windows around the same spot


# ------------------------------------------------------------------ drawing
# (Pillow is only needed for training, so the app can live without it)
def random_color():
    return tuple(random.randint(0, 255) for _ in range(3))


def background(w, h):
    """Something that could be a piece of an ad: colours, shapes, light and shadow."""
    from PIL import Image, ImageDraw, ImageFilter
    a, b, angle = np.array(random_color()), np.array(random_color()), random.uniform(0, 2 * math.pi)
    if random.random() < 0.35:
        b = a
    y, x = np.mgrid[0:h, 0:w] / max(w, h)
    slope = np.clip(0.5 + (x - 0.5) * math.cos(angle) + (y - 0.5) * math.sin(angle), 0, 1)[..., None]
    image = Image.fromarray((a * slope + b * (1 - slope)).astype(np.uint8))
    pen = ImageDraw.Draw(image)
    for _ in range(random.choice([0, 0, 1, 2, 4, 9])):
        cx, cy, rx, ry = random.uniform(0, w), random.uniform(0, h), random.uniform(2, w / 2), random.uniform(2, h / 2)
        shape = random.random()
        if shape < 0.4:
            pen.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=random_color())
        elif shape < 0.7:
            pen.rectangle((cx - rx, cy - ry, cx + rx, cy + ry), fill=random_color())
        else:
            pen.line((cx - rx, cy - ry, cx + rx, cy + random.choice([-1, 1]) * ry), fill=random_color(), width=random.randint(1, max(2, h // 8)))
    if random.random() < 0.5:
        image = image.filter(ImageFilter.GaussianBlur(random.uniform(0.5, 6)))
    if random.random() < 0.3:
        noise = np.random.normal(0, random.uniform(2, 22), (h, w, 1))
        image = Image.fromarray(np.clip(np.asarray(image) + noise, 0, 255).astype(np.uint8))
    return image


def symbol(pen, kind, x, y, r, ink):
    """Draws one symbol of radius r. Returns its class."""
    thick = max(1, round(r * random.uniform(0.18, 0.42)))

    def line(*points, width=thick):
        points = [(x + r * a, y + r * b) for a, b in points]
        pen.line(points, fill=ink, width=width, joint="curve")
        if rounded:
            for a, b in points:
                pen.ellipse((a - width / 2, b - width / 2, a + width / 2, b + width / 2), fill=ink)

    def triangle(left, right, half=0.8):
        pen.polygon([(x + r * left, y - r * half), (x + r * left, y + r * half), (x + r * right, y)], fill=ink)

    rounded = random.random() < 0.6
    if kind == "close":
        line((-0.8, -0.8), (0.8, 0.8))
        line((-0.8, 0.8), (0.8, -0.8))
        return "close"
    if kind == "skip":
        style = random.random()
        if style < 0.6:
            triangle(-0.75, 0.55, random.uniform(0.7, 0.95))
            pen.rectangle((x + r * 0.5, y - r * 0.8, x + r * 0.5 + max(1, thick * 0.8), y + r * 0.8), fill=ink)
        else:
            triangle(-0.95, 0.0)
            triangle(0.0, 0.95)
            if style > 0.8:
                pen.rectangle((x + r * 0.9, y - r * 0.8, x + r * 0.9 + max(1, thick * 0.6), y + r * 0.8), fill=ink)
        return "skip"
    if kind == "arrow":
        turn = random.choice([lambda a, b: (a, b), lambda a, b: (-a, b), lambda a, b: (b, a), lambda a, b: (b, -a)])
        head = random.uniform(0.45, 0.8)
        line(turn(0.8 - head, -head), turn(0.8, 0), turn(0.8 - head, head))
        if random.random() < 0.65:
            line(turn(-0.85, 0), turn(0.8, 0))
        return "arrow"
    if kind == "sound":
        pen.polygon([(x + r * a, y + r * b) for a, b in ((-0.9, -0.3), (-0.5, -0.3), (0, -0.8), (0, 0.8), (-0.5, 0.3), (-0.9, 0.3))], fill=ink)
        thin = max(1, thick // 2)
        if random.random() < 0.6:  # muted: a tiny x that is not a way out
            line((0.35, -0.3), (0.9, 0.3), width=thin)
            line((0.35, 0.3), (0.9, -0.3), width=thin)
        else:
            for size in (0.4, 0.8):
                pen.arc((x - r * size, y - r * size, x + r * size, y + r * size), -45, 45, fill=ink, width=thin)
        if random.random() < 0.15:
            line((-0.9, -0.9), (0.9, 0.9), width=thin)
        return "sound"
    # everything else that lives in the corner of an ad or of the game
    which = random.choice(["play", "pause", "plus", "minus", "info", "gear", "menu", "dots", "check", "ring", "square", "heart", "slash", "star"])
    if which == "play":
        triangle(-0.6, 0.8)
    elif which == "pause":
        for a in (-0.45, 0.45):
            line((a, -0.7), (a, 0.7))
    elif which == "plus":
        line((-0.8, 0), (0.8, 0))
        line((0, -0.8), (0, 0.8))
    elif which == "minus":
        line((-0.8, 0), (0.8, 0))
    elif which == "info":
        line((0, -0.1), (0, 0.8))
        pen.ellipse((x - thick / 2, y - r * 0.8, x + thick / 2, y - r * 0.8 + thick), fill=ink)
    elif which == "gear":
        for k in range(8):
            a = k * math.pi / 4
            line((0.5 * math.cos(a), 0.5 * math.sin(a)), (0.95 * math.cos(a), 0.95 * math.sin(a)))
        pen.ellipse((x - r * 0.65, y - r * 0.65, x + r * 0.65, y + r * 0.65), outline=ink, width=thick)
    elif which == "menu":
        for b in (-0.6, 0, 0.6):
            line((-0.8, b), (0.8, b), width=max(1, thick // 2))
    elif which == "dots":
        for a in (-0.7, 0, 0.7):
            pen.ellipse((x + r * a - thick / 2, y - thick / 2, x + r * a + thick / 2, y + thick / 2), fill=ink)
    elif which == "check":
        line((-0.8, 0.1), (-0.2, 0.7), (0.8, -0.6))
    elif which == "ring":
        pen.arc((x - r, y - r, x + r, y + r), random.randint(0, 360), random.randint(0, 720), fill=ink, width=thick)
    elif which == "square":
        pen.rectangle((x - r * 0.7, y - r * 0.7, x + r * 0.7, y + r * 0.7), outline=ink, width=thick)
    elif which == "heart":
        pen.ellipse((x - r * 0.9, y - r * 0.8, x, y + r * 0.1), fill=ink)
        pen.ellipse((x, y - r * 0.8, x + r * 0.9, y + r * 0.1), fill=ink)
        pen.polygon([(x - r * 0.85, y - r * 0.1), (x + r * 0.85, y - r * 0.1), (x, y + r * 0.9)], fill=ink)
    elif which == "slash":
        line((-0.8, 0.8), (0.8, -0.8)) if random.random() < 0.5 else line((-0.8, -0.8), (0.8, 0.8))
    else:
        pen.polygon([(x + r * (1 if k % 2 == 0 else 0.45) * math.sin(k * math.pi / 5), y - r * (1 if k % 2 == 0 else 0.45) * math.cos(k * math.pi / 5)) for k in range(10)], fill=ink)
    return "symbol"


def words():
    from button_network import random_words
    r = random.random()
    if r < 0.3:
        return str(random.randint(0, 60)) + random.choice(["", "", "s", " s"])
    if r < 0.6:
        return random.choice(["Ad", "Anúncio", "Open Website", "Abrir site", "Extra", "MAX", "Xbox", "TAXI", "Express", "Next", "X-Ray", "Box", "LUX", "Relax", "K", "Y", "Exclusivo", "FLEX", "XXL", "Install", "4,8", "i", "?"])
    return random_words()


def put_button(image, kind, x, y, r):
    """Puts a symbol at (x, y), usually on a round plate like the ones ads use. Returns its class."""
    from PIL import Image, ImageDraw
    plate, plate_r = random.random(), r * random.uniform(1.45, 2.6)
    if plate < 0.7:  # a see-through circle
        shade, strength = random.choice([0, 0, 0, 20, 60, 128, 200, 240, 255, 255]), random.randint(90, 255)
        mask = Image.new("L", image.size, 0)
        ImageDraw.Draw(mask).ellipse((x - plate_r, y - plate_r, x + plate_r, y + plate_r), fill=strength)
        image.paste((shade,) * 3 if random.random() < 0.9 else random_color(), (0, 0), mask)
    under = np.asarray(image.crop((int(max(0, x - r)), int(max(0, y - r)), int(x + r) + 1, int(y + r) + 1))).mean()
    ink = (random.randint(215, 255),) * 3 if under < 128 else (random.randint(0, 70),) * 3
    if random.random() < 0.06:
        ink = random_color()
        if abs(sum(ink) / 3 - under) < 80:
            ink = (255,) * 3 if under < 128 else (0,) * 3
    pen = ImageDraw.Draw(image)
    if 0.7 < plate < 0.8:
        pen.ellipse((x - plate_r, y - plate_r, x + plate_r, y + plate_r), outline=ink, width=max(1, round(r * 0.15)))
    elif plate > 0.88:  # the time left, as a ring
        pen.arc((x - plate_r, y - plate_r, x + plate_r, y + plate_r), -90, random.randint(-60, 270), fill=ink, width=max(1, round(r * 0.2)))
    if kind == "text":
        from button_network import FONTS, font
        pen.text((x, y), words(), font=font(random.randrange(len(FONTS)), max(8, round(r * random.uniform(1.3, 2.4)))), fill=ink, anchor=random.choice(["mm", "mm", "lm", "rm"]))
        return "text"
    return symbol(pen, kind, x, y, r, ink)


ZOOM = 4  # everything is drawn bigger and then shrunk, like on a real screen


def example():
    """One window with its class."""
    side, r = SIDE * ZOOM, random.random()
    image = background(side, side)
    kind = "close" if r < 0.24 else "skip" if r < 0.42 else random.choice(["arrow", "sound", "sound", "symbol", "symbol", "symbol", "text", "text"]) if r < 0.82 else "nothing"
    size = side * random.uniform(0.15, 0.34)
    if kind in ("close", "skip"):
        near = side * 0.09
        label = put_button(image, kind, side / 2 + random.uniform(-near, near), side / 2 + random.uniform(-near, near), size)
    elif kind != "nothing":
        far = side * 0.3
        label = put_button(image, kind, side / 2 + random.uniform(-far, far), side / 2 + random.uniform(-far, far), size)
    else:
        label = "nothing"
        if random.random() < 0.5:  # a way out, but not here: the window has to be well centred
            angle, away = random.uniform(0, 2 * math.pi), side * random.uniform(0.32, 0.6)
            put_button(image, random.choice(["close", "skip"]), side / 2 + away * math.cos(angle), side / 2 + away * math.sin(angle), size)
    small = np.asarray(image.resize((SIDE, SIDE), 4), np.float32)  # 4 = average of the pixels
    return even(grey(small)[None])[0], CLASSES.index(label)


def scene(way_out):
    """A whole corner of the screen, with at most one way out. Returns it and where that is."""
    w, h = 150 * 2, 90 * 2
    image, place = background(w, h), None
    for _ in range(random.choice([0, 0, 1, 1, 2])):
        put_button(image, random.choice(["arrow", "sound", "symbol", "text", "text"]), random.uniform(20, w * 0.6), random.uniform(16, h - 16), random.uniform(8, 20))
    if way_out:
        x, y = random.uniform(w * 0.72, w - 34), random.uniform(34, h * 0.6)
        put_button(image, random.choice(["close", "close", "skip"]), x, y, random.uniform(8, 17))
        place = (x / 2, y / 2)
    return np.asarray(image.resize((w // 2, h // 2), 4), np.float32), place


def examples(job):
    count, seed = job
    random.seed(seed)
    np.random.seed(seed)
    drawn = [example() for _ in range(count)]
    return np.stack([x for x, _ in drawn]), np.array([y for _, y in drawn], np.int32)


def scenes(job):
    count, seed, way_out = job
    random.seed(seed)
    np.random.seed(seed)
    return [scene(way_out) for _ in range(count)]


# ------------------------------------------------------------------ looking
def grey(pixels):
    return pixels @ np.array([0.299, 0.587, 0.114], np.float32)


def even(windows):
    """Even contrast, so that it does not matter how bright the ad is."""
    mean, spread = windows.mean((1, 2), keepdims=True), windows.std((1, 2), keepdims=True)
    return ((windows - mean) / (spread + 6)).astype(np.float32)


def resize(image, scale):
    """Smooth resize of a grey picture, with plain numpy."""
    h, w = image.shape
    if scale < 1:  # average first, so that thin lines do not get lost
        total = np.pad(image, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        rows, columns = np.arange(int(h * scale) + 1) / scale, np.arange(int(w * scale) + 1) / scale

        def at(r, c):
            r0, c0 = np.minimum(r.astype(int), h), np.minimum(c.astype(int), w)
            r1, c1, fr, fc = np.minimum(r0 + 1, h), np.minimum(c0 + 1, w), (r - r0)[:, None], (c - c0)[None]
            return (total[r0][:, c0] * (1 - fr) + total[r1][:, c0] * fr) * (1 - fc) + (total[r0][:, c1] * (1 - fr) + total[r1][:, c1] * fr) * fc

        grid = at(rows, columns)
        return ((grid[1:, 1:] - grid[:-1, 1:] - grid[1:, :-1] + grid[:-1, :-1]) * scale * scale).astype(np.float32)
    rows, columns = (np.arange(int(h * scale)) + 0.5) / scale - 0.5, (np.arange(int(w * scale)) + 0.5) / scale - 0.5
    r0, c0 = np.clip(np.floor(rows).astype(int), 0, h - 2), np.clip(np.floor(columns).astype(int), 0, w - 2)
    fr, fc = np.clip(rows - r0, 0, 1)[:, None], np.clip(columns - c0, 0, 1)[None]
    top = image[r0][:, c0] * (1 - fc) + image[r0][:, c0 + 1] * fc
    bottom = image[r0 + 1][:, c0] * (1 - fc) + image[r0 + 1][:, c0 + 1] * fc
    return (top * (1 - fr) + bottom * fr).astype(np.float32)


def windows_of(pixels, step=2):
    """Every little window of a picture, and the centre of each one: x, y and size on the screen."""
    image, found, places = grey(pixels), [], []
    for window in WINDOWS:
        scale = SIDE / window
        small = resize(image, scale)
        if min(small.shape) < SIDE:
            continue
        view = np.lib.stride_tricks.sliding_window_view(small, (SIDE, SIDE))[::step, ::step]
        rows, columns = np.mgrid[0:view.shape[0], 0:view.shape[1]] * step + SIDE / 2
        found.append(view.reshape(-1, SIDE, SIDE))
        places.append(np.stack([columns.ravel() / scale, rows.ravel() / scale, np.full(rows.size, window)], 1))
    return even(np.concatenate(found)), np.concatenate(places)


class CloseNetwork(nn.Module):
    def __init__(self, classes=len(CLASSES)):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5, 1, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, 2, 1)
        self.conv3 = nn.Conv2d(32, 32, 3, 2, 1)
        self.dense = nn.Linear(6 * 6 * 32, 64)
        self.output = nn.Linear(64, classes)
        self.dropout = nn.Dropout(0.2)

    def __call__(self, x):
        x = nn.relu(self.conv1(x[..., None]))
        x = nn.relu(self.conv3(nn.relu(self.conv2(x))))
        return self.output(nn.relu(self.dense(self.dropout(x.reshape(len(x), -1)))))


class CloseFinder:
    """The trained network as the app uses it."""

    def __init__(self, file):
        weights, info = mx.load(str(file), return_metadata=True)
        self.classes, self.good = json.loads(info["classes"]), int(info["good"])
        self.network = CloseNetwork(len(self.classes))
        self.network.load_weights(list(weights.items()))
        self.network.eval()

    def chances(self, windows):
        parts = [mx.softmax(self.network(mx.array(windows[k:k + 2048])), -1) for k in range(0, len(windows), 2048)]
        return np.concatenate([np.array(p) for p in parts])

    def find(self, pixels):
        """The way out in this piece of the screen (height x width x RGB), or None if it sees none.
        "labelled" means that there is text beside it, and then it may do more than close the ad:
        some of them say "Open store"."""
        windows, places = windows_of(pixels)
        chances = self.chances(windows)
        good = chances[:, : self.good].sum(1)
        best = None
        for k in np.argsort(-good)[:12]:
            if good[k] < SURE:
                break
            around = np.hypot(places[:, 0] - places[k, 0], places[:, 1] - places[k, 1]) < 0.16 * places[k, 2]
            agree = around & (good > SURE)
            if agree.sum() >= 3 and (best is None or agree.sum() > best["agree"]):
                x, y = places[agree, :2].mean(0)
                word = self.classes[int(chances[agree][:, : self.good].sum(0).argmax())]
                best = dict(x=float(x), y=float(y), sure=float(good[agree].mean()), what=word, agree=int(agree.sum()))
        if best:
            dx, dy = np.abs(places[:, 0] - best["x"]), np.abs(places[:, 1] - best["y"])
            beside = (dy < 5) & (dx > 14) & (dx < 48) & (places[:, 2] <= 25)
            best["labelled"] = bool(beside.any() and (chances[beside, self.classes.index("text")] > 0.6).mean() > 0.5)
        return best


# ------------------------------------------------------------------ training
def train(images, labels, network, steps, seed):
    picker = np.random.default_rng(seed)
    schedule = optim.join_schedules([optim.linear_schedule(1e-5, 1.5e-3, 200), optim.cosine_decay(1.5e-3, steps - 200)], [200])
    optimizer = optim.AdamW(schedule, weight_decay=1e-2)
    gradient_of = nn.value_and_grad(network, lambda net, x, y: nn.losses.cross_entropy(net(x), y, reduction="mean"))
    network.train()
    for _ in range(steps):
        pick = picker.integers(len(images), size=256)
        x = images[pick] * picker.uniform(0.8, 1.2, (256, 1, 1)) + picker.normal(0, 0.05, (256, SIDE, SIDE))
        _, gradient = gradient_of(network, mx.array(x.astype(np.float32)), mx.array(labels[pick]))
        gradient, _ = optim.clip_grad_norm(gradient, 1.0)
        optimizer.update(network, gradient)
        mx.eval(network.state, optimizer.state)
    network.eval()


def write(network, file="models/close_network.safetensors"):
    mx.save_safetensors(file, dict(nn.utils.tree_flatten(network.parameters())), {"side": str(SIDE), "good": str(GOOD), "classes": json.dumps(CLASSES)})
    return CloseFinder(file)


def exam(finder, with_one, without):
    right = wrong = 0
    for pixels, (x, y) in with_one:
        found = finder.find(pixels)
        if found:
            hit = math.hypot(found["x"] - x, found["y"] - y) < 6
            right, wrong = right + hit, wrong + (not hit)
    fooled = sum(finder.find(pixels) is not None for pixels, _ in without)
    return right / len(with_one), wrong / len(with_one), fooled / len(without)


def main():
    start = time.time()
    mx.set_cache_limit(2**29)
    mx.random.seed(0)
    with Pool(8) as pool:
        parts = pool.map(examples, [(4000, seed) for seed in range(40)])
        images, labels = np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts])
        empty = sum(pool.map(scenes, [(100, 1000 + k, False) for k in range(16)]), [])
        with_one = sum(pool.map(scenes, [(75, 2000 + k, True) for k in range(8)]), [])
        without = sum(pool.map(scenes, [(150, 3000 + k, False) for k in range(8)]), [])
    print(f"{len(images)} windows drawn in {time.time() - start:.0f}s", flush=True)

    network = CloseNetwork()
    for lesson, steps in enumerate((2500, 2500, 3000)):
        train(images, labels, network, steps, lesson)
        finder = write(network)
        found, elsewhere, fooled = exam(finder, with_one, without) if lesson == 2 else exam(finder, with_one[:150], without[:300])
        print(f"lesson {lesson + 1} {time.time() - start:.0f}s: finds {found * 100:.1f}% of the ways out, taps elsewhere {elsewhere * 100:.2f}%, sees one that is not there in {fooled * 100:.2f}% of the corners", flush=True)
        if lesson < 2:  # the spots that fooled it, in corners with no way out, are its next lesson
            hard = []
            for pixels, _ in empty[lesson * 800:(lesson + 1) * 800]:
                windows, _ = windows_of(pixels)
                hard.append(windows[finder.chances(windows)[:, :GOOD].sum(1) > 0.3])
            hard = np.concatenate(hard)[:20000]
            print(f"   {len(hard)} windows fooled it", flush=True)
            images = np.concatenate([images, np.tile(hard, (2, 1, 1))])
            labels = np.concatenate([labels, np.full(2 * len(hard), CLASSES.index("nothing"), np.int32)])


if __name__ == "__main__":
    main()
