"""Treina, do zero, a nossa segunda rede: ver um botão e dizer se faz avançar no jogo.

Não usa nenhum leitor de texto nem IA já feita. Aprende com imagens de botões que
este programa desenha: uns que avançam ("Recolher", "Nível 12") e outros a evitar
("Ver anúncio", "Comprar", "Instalar", palavras ao calhas).

Uso: .venv/bin/python src/treinar_botoes.py    -> pagina/botoes.js
"""
import base64, json, math, random, string, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim

LW, LH = 96, 22   # tamanho a que a rede vê o botão
SUP = "/System/Library/Fonts/Supplemental/"
FONTES = [(SUP + f, 0) for f in ("Arial Bold.ttf", "Arial Rounded Bold.ttf", "Tahoma Bold.ttf", "Trebuchet MS Bold.ttf", "Verdana Bold.ttf", "Arial Narrow Bold.ttf")]
FONTES += [("/System/Library/Fonts/HelveticaNeue.ttc", 1), ("/System/Library/Fonts/Helvetica.ttc", 1), ("/System/Library/Fonts/Avenir Next.ttc", 0), ("/System/Library/Fonts/Avenir Next.ttc", 2), ("/System/Library/Fonts/SFNSRounded.ttf", 0), ("/System/Library/Fonts/SFNS.ttf", 0)]
_f = {}
def fonte(k, t):
    if (k, t) not in _f:
        f = ImageFont.truetype(FONTES[k][0], t, index=FONTES[k][1])
        if "SFNS" in FONTES[k][0]:
            try: f.set_variation_by_name("Bold")
            except Exception: pass
        _f[k, t] = f
    return _f[k, t]

BOM = ["Continuar", "Continuar", "Continuar", "Continue", "Recolher", "Recolher", "Recolher", "Recolher tudo", "Receber", "Receber prémio", "Reclamar", "Resgatar", "Coletar", "Collect", "Claim", "OK", "Ok", "Seguinte", "Próximo", "Próximo nível", "Next",
       "Next level", "Entendi", "Percebi", "Boa!", "Fixe!", "Ótimo!", "Fechar", "Close", "Toca para continuar", "Toca para continuar", "Toca para continuar", "Toque para continuar", "Tap to continue", "Toca para fechar", "Toca para recolher", "Toca para abrir", "Agora não", "Mais tarde", "Não, obrigado", "Saltar", "No thanks", "Later", "Skip"]
MAU = ["Ver anúncio", "Ver vídeo", "Assistir", "Assistir ao vídeo", "Watch", "Watch ad", "Grátis", "Free", "Duplicar", "Recolher x2", "Receber x2", "Recolher x3", "Claim x2", "Dobrar", "Comprar", "Comprar agora", "Buy", "Buy now", "Instalar", "Install", "Install now", "Instalar agora",
       "Download", "Transferir", "Play now", "Jogar agora", "Saber mais", "Learn more", "Subscrever", "Subscribe", "Experimentar", "Testar grátis", "Try free", "Avaliar", "Rate us", "Partilhar", "Share", "Convidar", "Convidar amigos", "Invite", "Permitir", "Allow", "Ativar", "Aceitar", "Accept",
       "Compreendo", "Concordo", "Entrar", "Iniciar sessão", "Sign in", "Sign up", "Remover anúncios", "Sem anúncios", "Loja", "Shop", "Shop now", "Reviver", "Revive", "Obter", "Get", "GET", "Abrir", "Open", "Ligar", "Confirmar", "Apagar", "Oferta", "Oferta especial", "Mudar nome", "Definições", "Pagar", "Restaurar"]

def palavra():
    r = random.random()
    if r < .5: return random.choice(PAL).capitalize()
    if r < .7: return " ".join(random.choice(PAL) for _ in range(2)).capitalize()
    if r < .85: return f"{random.choice(['€ ', '$', ''])}{random.randint(0, 99)}{random.choice([',', '.'])}{random.choice(['99', '49', '29'])}{random.choice([' €', '', ''])}"
    return "".join(random.choice(string.ascii_letters + string.digits) for _ in range(random.randint(2, 12)))
PAL = [w for w in open("/usr/share/dict/words").read().split() if 3 <= len(w) <= 11 and w.islower()]

def desenhar(texto, video=False):
    """Um botão (ou só texto claro num fundo escuro) com letra, tamanho e folgas ao calhas."""
    w = random.randint(200, 420); h = random.randint(50, 92); esc = 1
    fundo = tuple(random.randint(0, 255) for _ in range(3)) if random.random() < .35 else (241 + random.randint(-14, 14), 150 + random.randint(-16, 16), 45 + random.randint(-22, 28))
    letra = (255, 255, 255)
    so_texto = "Toc" in texto or "Toq" in texto or "Tap" in texto or random.random() < .12
    if so_texto: fundo = tuple(random.randint(10, 60) for _ in range(3)); letra = (random.randint(235, 255), random.randint(205, 255), random.randint(90, 255))
    elif random.random() < .12: letra = tuple(random.randint(0, 90) for _ in range(3))
    if sum(abs(a - b) for a, b in zip(fundo, letra)) < 200: fundo = (60, 60, 60) if sum(letra) > 380 else (235, 235, 235)
    im = Image.new("RGB", (w, h), tuple(random.randint(15, 60) for _ in range(3)) if random.random() < .7 else (246, 242, 236)); d = ImageDraw.Draw(im)
    if so_texto: d.rectangle((0, 0, w, h), fill=fundo)
    else: d.rounded_rectangle((0, 0, w - 1, h - 1), random.randint(h // 4, h // 2), fill=fundo)
    k = random.randrange(len(FONTES)); t = int(h * (random.uniform(.62, .8) if so_texto else random.uniform(.38, .56)))
    while t > 9 and fonte(k, t).getlength(texto) > w * (.97 if so_texto else .8): t -= 1
    f = fonte(k, t); L = f.getlength(texto); x = (w - L) / 2 + random.uniform(-3, 3); y = h / 2 + random.uniform(-.05, .05) * h
    if video:                     # símbolo de vídeo ao lado do texto
        s = t * random.uniform(.8, 1.15); x += s * .7; a = x - s * 1.35
        if random.random() < .5: d.rounded_rectangle((a, y - s / 2, a + s * 1.1, y + s / 2), s * .2, fill=letra); d.polygon([(a + s * .4, y - s * .25), (a + s * .4, y + s * .25), (a + s * .8, y)], fill=fundo)
        else: d.polygon([(a, y - s / 2), (a, y + s / 2), (a + s * .9, y)], fill=letra)
    if random.random() < .25: d.text((x, y + 2), texto, font=f, fill=tuple(int(c * .7) for c in fundo), anchor="lm")
    d.text((x, y), texto, font=f, fill=letra, anchor="lm")
    a = np.asarray(im, np.float32)
    m = [random.randint(-3, 4) for _ in range(4)]          # recorte imperfeito
    a = a[max(0, m[0]):h - max(0, m[1]), max(0, m[2]):w - max(0, m[3])]
    if min(m) < 0: a = np.pad(a, ((-min(0, m[0]), -min(0, m[1])), (-min(0, m[2]), -min(0, m[3])), (0, 0)), mode="edge")
    return olhar(a)

def olhar(a):
    """Reduz a imagem a LW x LH em cinzento e acerta o contraste. Igual ao de navegar.js."""
    g = a @ np.array([.299, .587, .114], np.float32); H, W = g.shape
    s = np.zeros((H + 1, W + 1)); s[1:, 1:] = g.cumsum(0).cumsum(1)
    y0 = (np.arange(LH) * H // LH); y1 = np.maximum(y0 + 1, (np.arange(LH) + 1) * H // LH); x0 = (np.arange(LW) * W // LW); x1 = np.maximum(x0 + 1, (np.arange(LW) + 1) * W // LW)
    o = (s[y1][:, x1] - s[y0][:, x1] - s[y1][:, x0] + s[y0][:, x0]) / ((y1 - y0)[:, None] * (x1 - x0)[None])
    return ((o - o.mean()) / (o.std() + 1)).astype(np.float32)

# A rede aprende a dizer QUE botão é (uma classe por palavra). As primeiras classes
# são as que fazem avançar; "avançar" é a soma das probabilidades delas.
B1, M1 = sorted(set(BOM)), sorted(set(MAU))
CLASSES = ["nível"] + B1 + M1 + ["vídeo", "outra coisa", "nada"]
BONS = 1 + len(B1)
IND = {c: i for i, c in enumerate(CLASSES)}

def exemplo(_=0):
    r = random.random()
    if r < .15: return desenhar(f"{random.choice(['Nível', 'Nível', 'Nível', 'Level', 'NÍVEL'])} {random.choice([random.randint(1, 60), random.randint(1, 999)])}"), 0
    if r < .48: w = random.choice(BOM); return desenhar(w), IND[w]
    if r < .56: return desenhar(random.choice(BOM + [f"Nível {random.randint(1, 99)}"] * 8), video=True), IND["vídeo"]
    if r < .84: w = random.choice(MAU); return desenhar(w), IND[w]
    if r < .98: return desenhar(palavra()), IND["outra coisa"]
    return olhar(np.random.rand(20, 60, 3).astype(np.float32).repeat(3, 0).repeat(4, 1) * 255), IND["nada"]


class Olho(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 16, 5, 2, 2); self.c2 = nn.Conv2d(16, 32, 3, 2, 1); self.c3 = nn.Conv2d(32, 32, 3, 2, 1)
        self.d1 = nn.Linear(12 * 3 * 32, 96); self.d2 = nn.Linear(96, len(CLASSES)); self.drop = nn.Dropout(.2)
    def __call__(self, x):
        x = nn.relu(self.c1(x[..., None])); x = nn.relu(self.c2(x)); x = nn.relu(self.c3(x))
        return self.d2(nn.relu(self.d1(self.drop(x.reshape(len(x), -1)))))


def lote_de(args):
    n, seed = args; random.seed(seed); np.random.seed(seed)
    e = [exemplo() for _ in range(n)]
    return np.stack([x for x, _ in e]), np.array([y for _, y in e], np.int32)


if __name__ == "__main__":
    from multiprocessing import Pool
    mx.set_cache_limit(2**29); t0 = time.time()
    with Pool(10) as p: partes = p.map(lote_de, [(4000, s) for s in range(40)])
    X = np.concatenate([a for a, _ in partes]); Y = np.concatenate([b for _, b in partes]); T, YT = X[-8000:], Y[-8000:]; X, Y = X[:-8000], Y[:-8000]
    print(f"{len(X)} botões desenhados em {time.time() - t0:.0f}s", flush=True)
    mx.random.seed(0); rede = Olho(); passos = 6000; opt = optim.AdamW(optim.join_schedules([optim.linear_schedule(1e-5, 1e-3, 400), optim.cosine_decay(1e-3, passos - 400)], [400]), weight_decay=1e-2); rng = np.random.default_rng(0)
    perda = lambda r, x, y: nn.losses.cross_entropy(r(x), y, reduction="mean")
    f = nn.value_and_grad(rede, perda)
    for i in range(passos):
        q = rng.integers(len(X), size=256); x = X[q] * rng.uniform(.8, 1.2, (256, 1, 1)) + rng.normal(0, .08, (256, LH, LW))
        x = np.roll(x, rng.integers(-1, 2), 2).astype(np.float32)
        v, g = f(rede, mx.array(x), mx.array(Y[q])); g, _ = optim.clip_grad_norm(g, 1.0); opt.update(rede, g); mx.eval(rede.state, opt.state)
        if i == 399 or i % 1000 == 999:
            rede.eval(); z = np.concatenate([np.array(mx.softmax(rede(mx.array(T[k:k + 1000])), -1)) for k in range(0, 8000, 1000)]); rede.train()
            s = z[:, :BONS].sum(1); bom = YT < BONS
            print(f"passo {i + 1} {time.time() - t0:.0f}s perda {float(v):.2f}: palavra certa {(z.argmax(1) == YT).mean() * 100:.1f}% | a 90% de certeza: apanha {(s[bom] > .9).mean() * 100:.1f}% dos bons, engana-se em {(s[~bom] > .9).mean() * 100:.2f}% dos maus", flush=True)
    rede.eval(); w = dict(nn.utils.tree_flatten(rede.parameters())); ordem = ["c1.weight", "c1.bias", "c2.weight", "c2.bias", "c3.weight", "c3.bias", "d1.weight", "d1.bias", "d2.weight", "d2.bias"]
    b = np.concatenate([np.array(w[k]).reshape(-1) for k in ordem]).astype(np.float16)
    prova = [dict(x=np.round(T[k], 3).reshape(-1).tolist(), p=float(np.array(mx.softmax(rede(mx.array(T[k:k + 1])), -1))[0, :BONS].sum())) for k in range(3)]
    open("pagina/botoes.js", "w").write("// Gerado por src/treinar_botoes.py: a rede dos botões, treinada do zero.\nconst BOTOES = " + json.dumps(dict(lw=LW, lh=LH, exame=[int(k) for k in YT[:96]], exameImg=base64.b64encode((T[:96] * 32 + 128).clip(0, 255).astype(np.uint8).tobytes()).decode(), classes=CLASSES, bons=BONS, pesos=base64.b64encode(b.tobytes()).decode())) + ';\nif (typeof module !== "undefined") module.exports = { BOTOES };\n')
    json.dump(prova, open("modelos/botoes_prova.json", "w")); print(len(b), "números na rede")
