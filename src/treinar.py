"""Treina a rede a jogar Meowdoku, só com a experiência dela própria.

A rede olha para o tabuleiro e dá a cada casa uma nota ("acho que há aqui um gato").
Joga, o jogo diz se acertou ou falhou, e insiste até resolver o puzzle. Quando
resolve, sabe onde estavam os gatos, porque os encontrou, e aprende com esse jogo.
As regras e a solução nunca lhe são dadas: o ficheiro de puzzles só é usado pelo
"jogo" para responder certo ou errado a cada tentativa.

Uso: .venv/bin/python src/treinar.py --jogos 3000000 --saida modelos/final
"""
import argparse, json, math, os, time
from functools import partial
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

NMAX = 10          # maior tabuleiro que a rede aceita
ENTRADAS = 3 + 2 * NMAX  # gato, falhada, livre + linha e coluna (em one-hot)
VIDAS = 3


# ---------------------------------------------------------------- puzzles
def ler(ficheiro, n):
    d = np.fromfile(ficheiro, dtype=np.uint8).reshape(-1, n * n + n)
    reg = d[:, : n * n].copy()
    gato = np.zeros_like(reg)
    linhas = np.arange(n)
    gato[np.arange(len(d))[:, None], linhas * n + d[:, n * n:]] = 1
    return reg, gato


def simetrias(n):
    """As 8 rotações/reflexões do tabuleiro, como permutações das casas."""
    base = np.arange(n * n).reshape(n, n)
    out = []
    for k in range(4):
        r = np.rot90(base, k)
        out += [r.reshape(-1), r[:, ::-1].reshape(-1)]
    return np.stack(out)


def canonico(reg, n):
    """Chave igual para puzzles que são o mesmo a menos de rotação, reflexão ou cores."""
    formas = []
    for s in simetrias(n):
        r = reg[:, s].astype(np.int64)
        # renumera as cores pela ordem em que aparecem
        prim = np.stack([np.argmax(r == g, axis=1) for g in range(n)], 1)
        novo = np.argsort(np.argsort(prim, 1), 1)
        formas.append(np.take_along_axis(novo, r, 1).astype(np.uint8))
    return [min(f[i].tobytes() for f in formas) for i in range(len(reg))]


def carregar(n, pasta="dados"):
    reg, gato = ler(f"{pasta}/treino_{n}.bin", n)
    treg, tgato = ler(f"{pasta}/teste_{n}.bin", n)
    # nenhum puzzle de teste pode aparecer no treino, nem rodado
    teste = set(canonico(treg, n))
    fica = np.array([k not in teste for k in canonico(reg, n)])
    return reg[fica], gato[fica], treg, tgato


# ---------------------------------------------------------------- rede
def matriz_vizinhos(n):
    r, c = np.divmod(np.arange(n * n), n)
    perto = (abs(r[:, None] - r) <= 1) & (abs(c[:, None] - c) <= 1)
    np.fill_diagonal(perto, False)
    return mx.array(perto.astype(np.float32) / 8)


def posicoes(n):
    r, c = np.divmod(np.arange(n * n), n)
    p = np.zeros((n * n, 2 * NMAX), np.float32)
    p[np.arange(n * n), r] = 1
    p[np.arange(n * n), NMAX + c] = 1
    return mx.array(p)


VIZ = {n: matriz_vizinhos(n) for n in range(4, NMAX + 1)}
POS = {n: posicoes(n) for n in range(4, NMAX + 1)}


class Bloco(nn.Module):
    """Cada casa junta o que se passa na sua linha, coluna, cor, vizinhança e tabuleiro."""

    def __init__(self, h):
        super().__init__()
        self.a = nn.Linear(6 * h, h)
        self.b = nn.Linear(h, h)
        self.b.weight = self.b.weight * 0.1

    def __call__(self, h, n, G, Gn, viz):
        B, C, H = h.shape
        q = h.reshape(B, n, n, H)
        lin = mx.broadcast_to(q.mean(2, keepdims=True), q.shape).reshape(B, C, H)
        col = mx.broadcast_to(q.mean(1, keepdims=True), q.shape).reshape(B, C, H)
        cor = G @ (Gn.transpose(0, 2, 1) @ h)
        viz = viz @ h
        tudo = mx.broadcast_to(h.mean(1, keepdims=True), h.shape)
        return h + self.b(nn.relu(self.a(mx.concatenate([h, lin, col, cor, viz, tudo], -1))))


class Rede(nn.Module):
    def __init__(self, h=64, camadas=6):
        super().__init__()
        self.entrada = nn.Linear(ENTRADAS, h)
        self.blocos = [Bloco(h) for _ in range(camadas)]
        self.saida = nn.Linear(h, 1)

    def __call__(self, reg, estado, n):
        """reg: cor de cada casa. estado: 0 livre, 1 gato, 2 tentativa falhada."""
        B, C = reg.shape
        x = mx.stack([estado == 1, estado == 2, estado == 0], -1).astype(mx.float32)
        x = mx.concatenate([x, mx.broadcast_to(POS[n], (B, C, 2 * NMAX))], -1)
        G = (reg[..., None] == mx.arange(n)).astype(mx.float32)
        Gn = G / G.sum(1, keepdims=True)
        h = self.entrada(x)
        for b in self.blocos:
            h = b(h, n, G, Gn, VIZ[n])
        return self.saida(h)[..., 0]


# ---------------------------------------------------------------- jogar
def jogar(prever, reg, gato, n, temp, rng, max_erros=None):
    """Joga todos os puzzles até ao fim (ou até max_erros). temp=0 joga sempre a melhor casa.

    Devolve `ordem` (em que jogada foi tentada cada casa, 255 = nunca), o nº de
    jogadas, os erros e quantas jogadas quebraram uma regra já visível no tabuleiro.
    """
    B, C = reg.shape
    ordem = np.full((B, C), 255, np.uint8)
    estado = np.zeros((B, C), np.uint8)
    T = np.zeros(B, int); erros = np.zeros(B, int); ilegais = np.zeros(B, int)
    vivos = np.arange(B)
    r, c = np.divmod(np.arange(C), n)
    ataca = (r[:, None] == r) | (c[:, None] == c) | ((abs(r[:, None] - r) <= 1) & (abs(c[:, None] - c) <= 1))
    passo = 0
    while len(vivos):
        nota = prever(reg[vivos], estado[vivos], n)
        if temp > 0:
            nota = nota / temp + rng.gumbel(size=nota.shape)
        nota = np.where(estado[vivos] > 0, -1e9, nota)
        a = nota.argmax(1)
        certo = gato[vivos, a] == 1
        gatos = estado[vivos] == 1
        ilegais[vivos] += ((gatos & (ataca[a] | (reg[vivos] == reg[vivos, a][:, None]))).any(1))
        estado[vivos, a] = np.where(certo, 1, 2)
        ordem[vivos, a] = passo
        T[vivos] += 1
        erros[vivos] += ~certo
        passo += 1
        segue = (estado[vivos] == 1).sum(1) < n
        if max_erros: segue &= erros[vivos] < max_erros
        vivos = vivos[segue]
    return ordem, T, erros, ilegais


def prever_com(rede, lote=2048):
    f = {}
    def prever(reg, estado, n):
        if n not in f:
            f[n] = mx.compile(lambda a, b: rede(a, b, n), inputs=rede.state)
        B, out = len(reg), []
        # tamanhos fixos para a compilação não se repetir a cada jogada
        for i in range(0, B, lote):
            a, b = reg[i:i + lote], estado[i:i + lote]
            k = len(a); alvo = next(x for x in (64, 512, lote) if x >= k)
            if k < alvo:
                a = np.concatenate([a, np.zeros((alvo - k, a.shape[1]), np.uint8) + np.arange(a.shape[1], dtype=np.uint8) % n])
                b = np.concatenate([b, np.zeros((alvo - k, b.shape[1]), np.uint8)])
            out.append(np.array(f[n](mx.array(a), mx.array(b)))[:k])
        return np.concatenate(out)
    return prever


def avaliar(rede, testes, quantos=1000):
    """Joga puzzles que nunca viu, sem explorar."""
    res = {}
    for n, (reg, gato) in testes.items():
        _, T, erros, ilegais = jogar(prever_com(rede), reg[:quantos], gato[:quantos], n, 0, None, VIDAS)
        res[n] = dict(vitorias=float((erros < VIDAS).mean()), perfeitos=float((erros == 0).mean()),
                      ilegais=float(ilegais.sum() / T.sum()))
    return res


# ---------------------------------------------------------------- memória e treino
class Memoria:
    """Guarda os últimos jogos completos de um tamanho de tabuleiro."""

    def __init__(self, n, cap):
        C = n * n
        self.n, self.cap, self.k, self.total = n, cap, 0, 0
        self.reg = np.zeros((cap, C), np.uint8); self.gato = np.zeros((cap, C), np.uint8)
        self.ordem = np.zeros((cap, C), np.uint8); self.T = np.zeros(cap, int)
        self.sim = simetrias(n)

    def juntar(self, reg, gato, ordem, T):
        i = (self.k + np.arange(len(reg))) % self.cap
        self.reg[i], self.gato[i], self.ordem[i], self.T[i] = reg, gato, ordem, T
        self.k = (self.k + len(reg)) % self.cap
        self.total = min(self.total + len(reg), self.cap)

    def amostra(self, B, rng):
        i = rng.integers(self.total, size=B)
        t = (rng.random(B) * self.T[i]).astype(int)      # um momento qualquer do jogo
        s = self.sim[rng.integers(8, size=B)]            # visto de um ângulo qualquer
        linhas = i[:, None]
        reg, gato, ordem = self.reg[linhas, s], self.gato[linhas, s], self.ordem[linhas, s]
        estado = np.where(ordem < t[:, None], np.where(gato == 1, 1, 2), 0).astype(np.uint8)
        return reg, estado, gato


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jogos", type=int, default=300_000)
    p.add_argument("--tamanhos", type=int, nargs="+", default=[5, 6, 7, 8, 9, 10])
    p.add_argument("--h", type=int, default=64)
    p.add_argument("--camadas", type=int, default=6)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--lote", type=int, default=512)
    p.add_argument("--jogos_por_ronda", type=int, default=512)
    p.add_argument("--passos_por_ronda", type=int, default=8)
    p.add_argument("--temp", type=float, default=0.5)
    p.add_argument("--memoria", type=int, default=100_000)
    p.add_argument("--fotos", type=int, nargs="*", default=[0])
    p.add_argument("--aval", type=int, default=20, help="nº de avaliações, espaçadas em log")
    p.add_argument("--saida", default="modelos/teste")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    os.makedirs(a.saida, exist_ok=True)
    mx.set_cache_limit(2**30)  # sem isto o MLX guarda ~17 GB em cache e o Mac fica sem memória
    rng = np.random.default_rng(a.seed); mx.random.seed(a.seed)
    treino, testes = {}, {}
    for n in a.tamanhos:
        reg, gato, treg, tgato = carregar(n)
        treino[n] = (reg, gato); testes[n] = (treg, tgato)
    rede = Rede(a.h, a.camadas); mx.eval(rede.parameters())
    nparam = sum(v.size for _, v in nn.utils.tree_flatten(rede.parameters()))
    print(f"{nparam} parâmetros;", {n: len(v[0]) for n, v in treino.items()}, "puzzles de treino", flush=True)

    mem = {n: Memoria(n, a.memoria) for n in a.tamanhos}
    total_passos = a.jogos // a.jogos_por_ronda * a.passos_por_ronda
    ritmo = lambda i: a.lr * min(1, (i + 1) / 200) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * min(1, i / total_passos))))
    opt = optim.AdamW(learning_rate=a.lr, weight_decay=1e-4)

    def perda(rede, reg, estado, gato, n):
        z = rede(reg, estado, n)
        livre = (estado == 0).astype(mx.float32)
        return (nn.losses.binary_cross_entropy(z, gato.astype(mx.float32), reduction="none") * livre).sum() / livre.sum()

    passo_fn = {}
    def passo(n, reg, estado, gato):
        if n not in passo_fn:
            @partial(mx.compile, inputs=[rede.state, opt.state], outputs=[rede.state, opt.state])
            def f(reg, estado, gato):
                v, g = nn.value_and_grad(rede, perda)(rede, reg, estado, gato, n)
                g, _ = optim.clip_grad_norm(g, 1.0)
                opt.update(rede, g)
                return v
            passo_fn[n] = f
        return passo_fn[n](mx.array(reg), mx.array(estado), mx.array(gato))

    hist, jogos, i, t0 = [], 0, 0, time.time()
    fotos = sorted(a.fotos)
    marcos = sorted(set([0] + fotos + [int(x) for x in np.geomspace(1000, a.jogos, a.aval)]))
    prever = prever_com(rede)
    perto = 0.0
    while True:
        while fotos and jogos >= fotos[0]:
            rede.save_weights(f"{a.saida}/foto_{fotos.pop(0)}.safetensors")
        if marcos and (jogos >= marcos[0] or jogos >= a.jogos):
            while marcos and jogos >= marcos[0]: marcos.pop(0)
            r = avaliar(rede, testes)
            hist.append(dict(jogos=jogos, segundos=round(time.time() - t0, 1), perda=perto, res=r))
            json.dump(hist, open(f"{a.saida}/historico.json", "w"))
            print(f"{jogos:>9} jogos {time.time()-t0:6.0f}s perda {perto:.4f} | " +
                  " ".join(f"{n}x{n}: {v['vitorias']*100:.0f}%/{v['perfeitos']*100:.0f}%" for n, v in r.items()), flush=True)
        if jogos >= a.jogos: break
        # 1. joga
        n = a.tamanhos[(jogos // a.jogos_por_ronda) % len(a.tamanhos)]
        reg, gato = treino[n]
        q = rng.integers(len(reg), size=a.jogos_por_ronda)
        ordem, T, _, _ = jogar(prever, reg[q], gato[q], n, a.temp, rng)
        mem[n].juntar(reg[q], gato[q], ordem, T)
        jogos += a.jogos_por_ronda
        # 2. aprende com o que jogou
        for _ in range(a.passos_por_ronda):
            opt.learning_rate = ritmo(i); i += 1
            v = passo(n, *mem[n].amostra(a.lote, rng))
            mx.eval(rede.state, opt.state)
        perto = float(v)
    rede.save_weights(f"{a.saida}/final.safetensors")
    json.dump(vars(a), open(f"{a.saida}/config.json", "w"))


if __name__ == "__main__":
    main()
