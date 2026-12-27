"""The second neural network: it looks at a button and says whether pressing it moves the game on.

Between levels the game shows gifts, prizes and rankings. This network tells the buttons that lead
to the next level ("Continue", "Collect", "Level 12") from the ones to stay away from ("Watch ad",
"Buy", "Install"). It is a small convolutional network trained from scratch on buttons that this
program draws itself, in Portuguese and in English. No text recognition is involved: it learns what
each word looks like.

    python neural_network/button_network.py        # writes models/button_network.safetensors
"""
import json
import random
import string
import time
from multiprocessing import Pool

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

WIDTH, HEIGHT = 96, 22  # size at which the network sees a button
EXAM = 96               # buttons stored with the network, so the app can check it never gets worse

# ------------------------------------------------------------------ what the buttons say
GO_ON = """Continuar|Continue|Recolher|Recolher tudo|Receber|Receber prémio|Reclamar|Resgatar|Coletar|Collect|Claim|OK|Ok|Seguinte|Próximo|Próximo nível|Next|Next level|
Entendi|Percebi|Boa!|Fixe!|Ótimo!|Fechar|Close|Toca para continuar|Toque para continuar|Tap to continue|Toca para fechar|Toca para recolher|Toca para abrir|
Agora não|Mais tarde|Não, obrigado|Saltar|No thanks|Later|Skip""".replace("\n", "").split("|")
CLOSING = ["Close", "Fechar", "Skip", "Saltar"]  # the ones that also close ads
AD_WORDS = ["Open Website", "Open store", "Abrir loja", "Abrir site", "Visit site", "Visitar site", "Ver mais", "See more", "Ad", "Anúncio", "Details", "Detalhes", "Install app", "Close-up", "Skipper", "Closer"]
COMMON = ["Continuar"] * 3 + ["Recolher"] * 3 + ["Toca para continuar"] * 3
STAY_AWAY = """Ver anúncio|Ver vídeo|Assistir|Assistir ao vídeo|Watch|Watch ad|Grátis|Free|Duplicar|Recolher x2|Receber x2|Recolher x3|Claim x2|Dobrar|Comprar|Comprar agora|Buy|Buy now|
Instalar|Install|Install now|Instalar agora|Download|Transferir|Play now|Jogar agora|Saber mais|Learn more|Subscrever|Subscribe|Experimentar|Testar grátis|Try free|Avaliar|Rate us|
Partilhar|Share|Convidar|Convidar amigos|Invite|Permitir|Allow|Ativar|Aceitar|Accept|Compreendo|Concordo|Entrar|Iniciar sessão|Sign in|Sign up|Remover anúncios|Sem anúncios|Loja|
Shop|Shop now|Reviver|Revive|Obter|Get|GET|Abrir|Open|Ligar|Confirmar|Apagar|Oferta|Oferta especial|Mudar nome|Definições|Pagar|Restaurar""".replace("\n", "").split("|")

# One class per word is much easier to learn than a plain yes or no. The first ones mean "go on".
CLASSES = ["level"] + sorted(set(GO_ON)) + sorted(set(STAY_AWAY)) + ["video", "something else", "noise"]
GOOD = 1 + len(set(GO_ON))
INDEX = {name: i for i, name in enumerate(CLASSES)}

# ------------------------------------------------------------------ drawing buttons
# (Pillow and the dictionary are only needed for training, so the app can live without them)
EXTRA = "/System/Library/Fonts/Supplemental/"
FONTS = [(EXTRA + name, 0) for name in ("Arial Bold.ttf", "Arial Rounded Bold.ttf", "Tahoma Bold.ttf", "Trebuchet MS Bold.ttf", "Verdana Bold.ttf", "Arial Narrow Bold.ttf")]
FONTS += [("/System/Library/Fonts/" + name, face) for name, face in (("HelveticaNeue.ttc", 1), ("Helvetica.ttc", 1), ("Avenir Next.ttc", 0), ("Avenir Next.ttc", 2), ("SFNSRounded.ttf", 0), ("SFNS.ttf", 0))]
_dictionary, _fonts = [], {}


def font(index, size):
    from PIL import ImageFont
    if (index, size) not in _fonts:
        path, face = FONTS[index]
        f = ImageFont.truetype(path, size, index=face)
        if "SFNS" in path:
            try:
                f.set_variation_by_name("Bold")
            except Exception:
                pass
        _fonts[index, size] = f
    return _fonts[index, size]


def random_words():
    if not _dictionary:
        _dictionary.extend(w for w in open("/usr/share/dict/words").read().split() if 3 <= len(w) <= 11 and w.islower())
    r = random.random()
    if r < 0.5:
        return random.choice(_dictionary).capitalize()
    if r < 0.7:
        return " ".join(random.choice(_dictionary) for _ in range(2)).capitalize()
    if r < 0.85:
        return f"{random.choice(['€ ', '$', ''])}{random.randint(0, 99)}{random.choice(',.')}{random.choice(['99', '49', '29'])}{random.choice([' €', '', ''])}"
    return "".join(random.choice(string.ascii_letters + string.digits) for _ in range(random.randint(2, 12)))


def draw(text, video=False):
    """A button, or plain light text on a dark background, with random font, size and colours."""
    from PIL import Image, ImageDraw
    w, h = random.randint(200, 420), random.randint(50, 92)
    orange = (241 + random.randint(-14, 14), 150 + random.randint(-16, 16), 45 + random.randint(-22, 28))
    fill = tuple(random.randint(0, 255) for _ in range(3)) if random.random() < 0.35 else orange
    ink = (255, 255, 255)
    text_only = text.startswith(("Toca", "Toque", "Tap", "Saltar para", "Skip to")) or random.random() < 0.12
    if text_only:
        fill, ink = tuple(random.randint(10, 60) for _ in range(3)), (random.randint(235, 255), random.randint(205, 255), random.randint(90, 255))
    elif random.random() < 0.12:
        ink = tuple(random.randint(0, 90) for _ in range(3))
    if sum(abs(a - b) for a, b in zip(fill, ink)) < 200:
        fill = (60, 60, 60) if sum(ink) > 380 else (235, 235, 235)
    around = tuple(random.randint(15, 60) for _ in range(3)) if random.random() < 0.7 else (246, 242, 236)
    image = Image.new("RGB", (w, h), around)
    pen = ImageDraw.Draw(image)
    if text_only:
        pen.rectangle((0, 0, w, h), fill=fill)
    else:
        pen.rounded_rectangle((0, 0, w - 1, h - 1), random.randint(h // 4, h // 2), fill=fill)

    face, size = random.randrange(len(FONTS)), int(h * (random.uniform(0.62, 0.8) if text_only else random.uniform(0.38, 0.56)))
    while size > 9 and font(face, size).getlength(text) > w * (0.97 if text_only else 0.8):
        size -= 1
    f = font(face, size)
    x, y = (w - f.getlength(text)) / 2 + random.uniform(-3, 3), h / 2 + random.uniform(-0.05, 0.05) * h
    if video:  # the little "play" symbol that means an ad
        s = size * random.uniform(0.8, 1.15)
        x += s * 0.7
        a = x - s * 1.35
        if random.random() < 0.5:
            pen.rounded_rectangle((a, y - s / 2, a + s * 1.1, y + s / 2), s * 0.2, fill=ink)
            pen.polygon([(a + s * 0.4, y - s * 0.25), (a + s * 0.4, y + s * 0.25), (a + s * 0.8, y)], fill=fill)
        else:
            pen.polygon([(a, y - s / 2), (a, y + s / 2), (a + s * 0.9, y)], fill=ink)
    if random.random() < 0.25:
        pen.text((x, y + 2), text, font=f, fill=tuple(int(c * 0.7) for c in fill), anchor="lm")
    pen.text((x, y), text, font=f, fill=ink, anchor="lm")

    pixels = np.asarray(image, np.float32)
    top, bottom, left, right = (random.randint(-3, 4) for _ in range(4))  # the app never crops perfectly
    pixels = pixels[max(0, top):h - max(0, bottom), max(0, left):w - max(0, right)]
    pad = [(-min(0, top), -min(0, bottom)), (-min(0, left), -min(0, right)), (0, 0)]
    return shrink(np.pad(pixels, pad, mode="edge"))


def draw_small(text):
    """The small plain buttons in the corner of an ad, such as "Close": dark on light, or the opposite."""
    from PIL import Image, ImageDraw
    zoom, h = 4, random.randint(20, 38)
    light, tint = random.random() < 0.5, random.randint(0, 45)
    fill, ink = ((255 - tint,) * 3, (random.randint(0, 80),) * 3) if light else ((tint,) * 3, (random.randint(200, 255),) * 3)
    if random.random() < 0.2:
        fill, ink = tuple(random.randint(0, 150) for _ in range(3)), (255, 255, 255)
    f = font(random.randrange(len(FONTS)), int(h * random.uniform(0.38, 0.6) * zoom))
    w = max(h, int(f.getlength(text) / zoom + h * random.uniform(0.5, 1.6)))
    image = Image.new("RGB", (w * zoom, h * zoom), tuple(random.randint(0, 255) for _ in range(3)))
    pen = ImageDraw.Draw(image)
    pen.rounded_rectangle((0, 0, w * zoom - 1, h * zoom - 1), random.uniform(0.15, 0.5) * h * zoom, fill=fill)
    pen.text((w * zoom / 2 + random.uniform(-4, 4), h * zoom / 2 + random.uniform(-4, 4)), text, font=f, fill=ink, anchor="mm")
    pixels = np.asarray(image.resize((w, h), 4), np.float32)  # as small as on the screen
    top, bottom, left, right = (random.randint(0, 2) for _ in range(4))
    return shrink(pixels[top:h - bottom, left:w - right])


def shrink(pixels):
    """To WIDTH x HEIGHT, in grey and with even contrast."""
    grey = pixels @ np.array([0.299, 0.587, 0.114], np.float32)
    h, w = grey.shape
    total = np.zeros((h + 1, w + 1))
    total[1:, 1:] = grey.cumsum(0).cumsum(1)
    y0, x0 = np.arange(HEIGHT) * h // HEIGHT, np.arange(WIDTH) * w // WIDTH
    y1, x1 = np.maximum(y0 + 1, (np.arange(HEIGHT) + 1) * h // HEIGHT), np.maximum(x0 + 1, (np.arange(WIDTH) + 1) * w // WIDTH)
    small = (total[y1][:, x1] - total[y0][:, x1] - total[y1][:, x0] + total[y0][:, x0]) / ((y1 - y0)[:, None] * (x1 - x0)[None])
    return ((small - small.mean()) / (small.std() + 1)).astype(np.float32)


def example():
    if random.random() < 0.2:  # a small button of an ad
        r = random.random()
        word = random.choice(CLOSING) if r < 0.45 else random.choice(STAY_AWAY) if r < 0.75 else random.choice(AD_WORDS) if r < 0.9 else random_words()
        return draw_small(word), INDEX.get(word, INDEX["something else"])
    r = random.random()
    level = f"{random.choice(['Nível', 'Nível', 'Nível', 'Level', 'NÍVEL'])} {random.choice([random.randint(1, 60), random.randint(1, 999)])}"
    if random.random() < 0.25:  # when the big button is for a special event
        level = f"{random.choice(['Saltar para o Nível', 'Saltar para o Nível', 'Skip to Level'])} {random.randint(1, 999)}"
    if r < 0.15:
        return draw(level), INDEX["level"]
    if r < 0.48:
        word = random.choice(GO_ON + COMMON)
        return draw(word), INDEX[word]
    if r < 0.56:
        return draw(random.choice(GO_ON + [level] * 8), video=True), INDEX["video"]
    if r < 0.84:
        word = random.choice(STAY_AWAY)
        return draw(word), INDEX[word]
    if r < 0.98:
        return draw(random_words()), INDEX["something else"]
    return shrink(np.random.rand(20, 60, 3).astype(np.float32).repeat(3, 0).repeat(4, 1) * 255), INDEX["noise"]


def examples(job):
    count, seed = job
    random.seed(seed)
    np.random.seed(seed)
    drawn = [example() for _ in range(count)]
    return np.stack([x for x, _ in drawn]), np.array([y for _, y in drawn], np.int32)


# ------------------------------------------------------------------ the network
class ButtonNetwork(nn.Module):
    def __init__(self, classes=len(CLASSES)):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5, 2, 2)
        self.conv2 = nn.Conv2d(16, 32, 3, 2, 1)
        self.conv3 = nn.Conv2d(32, 32, 3, 2, 1)
        self.dense = nn.Linear(12 * 3 * 32, 96)
        self.output = nn.Linear(96, classes)
        self.dropout = nn.Dropout(0.2)

    def __call__(self, x):
        x = x[..., None]
        for layer in (self.conv1, self.conv2, self.conv3):
            x = nn.relu(layer(x))
        return self.output(nn.relu(self.dense(self.dropout(x.reshape(len(x), -1)))))


class ButtonReader:
    """The trained network as the app uses it: gives its opinion on a button, and keeps learning."""

    def __init__(self, file, learned_file=None):
        weights, info = mx.load(str(file), return_metadata=True)
        self.classes, self.good, self.learned_file = json.loads(info["classes"]), int(info["good"]), learned_file
        self.exam, self.exam_good = weights.pop("exam.images").reshape(-1, HEIGHT, WIDTH), np.array(weights.pop("exam.labels")) < self.good
        self.network = ButtonNetwork(len(self.classes))
        self.network.load_weights(list(weights.items()))
        self.network.eval()
        if learned_file and learned_file.exists():
            passed = self.exam_score()
            try:
                self.network.load_weights(str(learned_file))
                if self.exam_score() >= passed - 4:
                    return
            except ValueError:
                pass
            self.network.load_weights(list(weights.items()))

    def chances(self, images):
        return mx.softmax(self.network(mx.array(images)), -1)

    def exam_score(self):
        return int(((np.array(self.chances(self.exam))[:, : self.good].sum(1) > 0.5) == self.exam_good).sum())

    def opinion(self, pixels):
        """pixels: the button cut out of the screen, height x width x RGB."""
        chances = np.array(self.chances(shrink(pixels)[None]))[0]
        return dict(moves_on=float(chances[: self.good].sum()), word=self.classes[int(chances.argmax())])

    def learn_that_it_moves_on(self, pixels):
        """The person pressed this button and it worked. Only the last two layers change, and nothing
        is kept if it starts to fail the exam."""
        image, before, passed = mx.array(shrink(pixels)[None]), dict(nn.utils.tree_flatten(self.network.parameters())), self.exam_score()
        for layer in (self.network.conv1, self.network.conv2, self.network.conv3):
            layer.freeze()
        optimizer = optim.SGD(0.003)
        surprise = nn.value_and_grad(self.network, lambda net, x: -mx.log(mx.softmax(net(x), -1)[0, : self.good].sum() + 1e-6))
        for _ in range(25):
            value, gradient = surprise(self.network, image)
            if float(value) < 0.03:
                break
            gradient, _ = optim.clip_grad_norm(gradient, 1.0)
            optimizer.update(self.network, gradient)
            mx.eval(self.network.parameters())
        self.network.unfreeze()
        if self.exam_score() < passed - 1:
            self.network.load_weights(list(before.items()))
            return False
        if self.learned_file:
            self.network.save_weights(str(self.learned_file))
        return True


def main():
    start = time.time()
    mx.set_cache_limit(2**29)
    with Pool(10) as pool:
        parts = pool.map(examples, [(5000, seed) for seed in range(40)])
    images, labels = np.concatenate([x for x, _ in parts]), np.concatenate([y for _, y in parts])
    test, test_labels, images, labels = images[-8000:], labels[-8000:], images[:-8000], labels[:-8000]
    print(f"{len(images)} buttons drawn in {time.time() - start:.0f}s", flush=True)

    mx.random.seed(0)
    network, steps, picker = ButtonNetwork(), 7000, np.random.default_rng(0)
    schedule = optim.join_schedules([optim.linear_schedule(1e-5, 1e-3, 400), optim.cosine_decay(1e-3, steps - 400)], [400])
    optimizer = optim.AdamW(schedule, weight_decay=1e-2)
    gradient_of = nn.value_and_grad(network, lambda net, x, y: nn.losses.cross_entropy(net(x), y, reduction="mean"))

    for step in range(1, steps + 1):
        pick = picker.integers(len(images), size=256)
        x = images[pick] * picker.uniform(0.8, 1.2, (256, 1, 1)) + picker.normal(0, 0.08, (256, HEIGHT, WIDTH))
        x = np.roll(x, picker.integers(-1, 2), 2).astype(np.float32)
        value, gradient = gradient_of(network, mx.array(x), mx.array(labels[pick]))
        gradient, _ = optim.clip_grad_norm(gradient, 1.0)
        optimizer.update(network, gradient)
        mx.eval(network.state, optimizer.state)
        if step == 400 or step % 1000 == 0:
            network.eval()
            chance = np.concatenate([np.array(mx.softmax(network(mx.array(test[k:k + 1000])), -1)) for k in range(0, len(test), 1000)])
            network.train()
            go, good = chance[:, :GOOD].sum(1), test_labels < GOOD
            print(f"step {step} {time.time() - start:.0f}s: right word {(chance.argmax(1) == test_labels).mean() * 100:.1f}% | "
                  f"at 90% certainty: finds {(go[good] > 0.9).mean() * 100:.1f}% of the good buttons, falls for {(go[~good] > 0.9).mean() * 100:.2f}% of the bad ones", flush=True)

    network.eval()
    weights = {name: value for name, value in nn.utils.tree_flatten(network.parameters())}
    weights["exam.images"], weights["exam.labels"] = mx.array(test[:EXAM].reshape(EXAM, -1)), mx.array(test_labels[:EXAM].astype(np.float32))
    mx.save_safetensors("models/button_network.safetensors", weights, {"width": str(WIDTH), "height": str(HEIGHT), "good": str(GOOD), "classes": json.dumps(CLASSES, ensure_ascii=False)})
    chance = np.array(mx.softmax(network(mx.array(test[:EXAM])), -1))[:, :GOOD].sum(1)
    print("first exam answers:", np.round(chance[:6], 4).tolist())


if __name__ == "__main__":
    main()
