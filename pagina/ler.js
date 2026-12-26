// Lê um tabuleiro de Meowdoku a partir dos píxeis de uma captura do jogo,
// e põe a rede a resolvê-lo.

// Junta píxeis vizinhos quase da mesma cor e devolve as manchas quadradas.
function manchasQuadradas(px, W, H) {
  const visto = new Uint8Array(W * H), pilha = new Int32Array(W * H), out = [];
  for (let ini = 0; ini < W * H; ini++) {
    if (visto[ini]) continue;
    const s = ini * 4, r = px[s], g = px[s + 1], b = px[s + 2];
    let k = 0, area = 0, x0 = W, x1 = 0, y0 = H, y1 = 0;
    pilha[k++] = ini; visto[ini] = 1;
    while (k) {
      const i = pilha[--k], x = i % W, y = (i - x) / W, o = i * 4;
      area++;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      for (let d = 0; d < 4; d++) {
        const j = d === 0 ? (x > 0 ? i - 1 : -1) : d === 1 ? (x < W - 1 ? i + 1 : -1) : d === 2 ? i - W : i + W;
        if (j < 0 || j >= W * H || visto[j]) continue;
        const q = j * 4;
        if (Math.abs(px[q] - px[o]) > 9 || Math.abs(px[q + 1] - px[o + 1]) > 9 || Math.abs(px[q + 2] - px[o + 2]) > 9) continue;
        if (Math.abs(px[q] - r) > 26 || Math.abs(px[q + 1] - g) > 26 || Math.abs(px[q + 2] - b) > 26) continue;
        visto[j] = 1; pilha[k++] = j;
      }
    }
    const w = x1 - x0 + 1, h = y1 - y0 + 1, lado = Math.max(w, h);
    if (lado < 12 || lado > W * 0.35 || Math.min(w, h) / lado < 0.85 || area < 0.35 * w * h) continue;
    if (Math.min(r, g, b) > 225) continue; // branco e fundo claro
    out.push({ x: (x0 + x1) / 2, y: (y0 + y1) / 2, lado });
  }
  return out;
}

// Entre as manchas, procura a maior grelha regular. Devolve n, origem e passo.
function encontrarGrelha(m) {
  const pai = m.map((_, i) => i), raiz = (i) => { while (pai[i] !== i) i = pai[i] = pai[pai[i]]; return i; }, passos = [];
  for (let a = 0; a < m.length; a++) for (let b = a + 1; b < m.length; b++) {
    const L = Math.max(m[a].lado, m[b].lado);
    if (Math.min(m[a].lado, m[b].lado) / L < 0.88) continue;
    const dx = Math.abs(m[a].x - m[b].x), dy = Math.abs(m[a].y - m[b].y), d = Math.max(dx, dy);
    if (Math.min(dx, dy) > 0.08 * L || d < 0.98 * L || d > 1.4 * L) continue;
    pai[raiz(a)] = raiz(b); passos.push([a, d]);
  }
  const grupos = {};
  m.forEach((_, i) => (grupos[raiz(i)] ||= []).push(m[i]));
  const g = Object.values(grupos).sort((a, b) => b.length - a.length)[0];
  if (!g || g.length < 10) return null;
  const dentro = new Set(g), ds = passos.filter(([a]) => dentro.has(m[a])).map(([, d]) => d).sort((a, b) => a - b);
  let passo = ds[ds.length >> 1];
  const x0 = Math.min(...g.map((q) => q.x)), y0 = Math.min(...g.map((q) => q.y));
  const X = Math.max(...g.map((q) => q.x)) - x0, Y = Math.max(...g.map((q) => q.y)) - y0;
  const n = Math.round(X / passo) + 1;
  if (n !== Math.round(Y / passo) + 1 || n < 4 || n > 14 || g.length < 0.5 * n * n) return null;
  passo = (X + Y) / 2 / (n - 1);
  const lados = g.map((q) => q.lado).sort((a, b) => a - b);
  return { n, x0, y0, passo, lado: lados[lados.length >> 1] };
}

const paraLab = ([r, g, b]) => {
  const f = (v) => { v /= 255; return v > 0.04045 ? ((v + 0.055) / 1.055) ** 2.4 : v / 12.92; };
  const [R, G, B] = [f(r), f(g), f(b)], h = (t) => (t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116);
  const x = h((0.4124 * R + 0.3576 * G + 0.1805 * B) / 0.9505), y = h(0.2126 * R + 0.7152 * G + 0.0722 * B), z = h((0.0193 * R + 0.1192 * G + 0.9505 * B) / 1.089);
  return [116 * y - 16, 500 * (x - y), 200 * (y - z)];
};

// Cor da casa, vista só na beira (o meio pode ter um gato ou uma marca).
function corDaCasa(px, W, H, cx, cy, meio) {
  const caixas = new Map();
  for (let y = Math.ceil(cy - 0.9 * meio); y <= cy + 0.9 * meio; y++) for (let x = Math.ceil(cx - 0.9 * meio); x <= cx + 0.9 * meio; x++) {
    const ax = Math.abs(x - cx) / meio, ay = Math.abs(y - cy) / meio;
    if (Math.max(ax, ay) < 0.72 || Math.min(ax, ay) > 0.8 || x < 0 || y < 0 || x >= W || y >= H) continue;
    const o = (y * W + x) * 4, k = (px[o] >> 3) * 1024 + (px[o + 1] >> 3) * 32 + (px[o + 2] >> 3);
    const c = caixas.get(k) || [0, 0, 0, 0];
    c[0]++; c[1] += px[o]; c[2] += px[o + 1]; c[3] += px[o + 2];
    caixas.set(k, c);
  }
  let top = [0];
  for (const c of caixas.values()) if (c[0] > top[0]) top = c;
  return [top[1] / top[0], top[2] / top[0], top[3] / top[0]];
}

// O que está no meio de uma casa: "gato" (muito preto), "x" (muito branco) ou nada.
function marcaDaCasa(px, W, H, cx, cy, lado) {
  let escuro = 0, claro = 0, t = 0;
  const m = lado * 0.3;
  for (let y = Math.round(cy - m); y <= cy + m; y++) for (let x = Math.round(cx - m); x <= cx + m; x++) {
    const o = (y * W + x) * 4; t++;
    if (Math.max(px[o], px[o + 1], px[o + 2]) < 85) escuro++;
    if (Math.min(px[o], px[o + 1], px[o + 2]) > 225) claro++;
  }
  return escuro / t > 0.15 ? "gato" : claro / t > 0.12 ? "x" : "";
}

// A pílula laranja do jogo ("Nível 3", "Continuar"): larga, baixa e ao centro.
function pilulaLaranja(px, W, H) {
  const laranja = (x, y) => { const o = (y * W + x) * 4; return px[o] > 215 && Math.abs(px[o + 1] - 150) < 22 && px[o + 2] < 90; };
  const linhas = [];
  for (let y = H >> 1; y < H; y++) {
    let a = -1, b = -1, k = 0;
    for (let x = 0; x < W; x++) if (laranja(x, y)) { if (a < 0) a = x; b = x; k++; }
    const ok = a >= 0 && b - a > 0.42 * W && b - a < 0.75 * W && Math.abs((a + b) / 2 - W / 2) < 0.03 * W && k > 0.45 * (b - a);
    if (ok) linhas.push([y, a, b]);
    else if (linhas.length > 0.04 * H) break;
    else linhas.length = 0;
  }
  if (linhas.length < 0.04 * H || linhas.length > 0.13 * H) return null;
  const x = Math.min(...linhas.map((l) => l[1])), x2 = Math.max(...linhas.map((l) => l[2])), y = linhas[0][0];
  return { x, y, w: x2 - x, h: linhas.length };
}

// Devolve { n, reg, cores, marca, x0, y0, passo } ou { erro }.
function lerTabuleiro(px, W, H) {
  const g = encontrarGrelha(manchasQuadradas(px, W, H));
  if (!g) return { erro: "sem tabuleiro" };
  const { n, x0, y0, passo, lado } = g, C = n * n, cor = [], marca = [];
  for (let i = 0; i < C; i++) {
    const cx = x0 + (i % n) * passo, cy = y0 + Math.floor(i / n) * passo;
    cor.push(corDaCasa(px, W, H, cx, cy, lado / 2));
    marca.push(marcaDaCasa(px, W, H, cx, cy, lado));
  }
  // junta as casas em n grupos de cor, sempre os dois grupos mais parecidos primeiro
  let grupos = cor.map((c, i) => ({ casas: [i], lab: paraLab(c) }));
  let maiorJunta = 0, separacao = Infinity;
  while (grupos.length > 1) {
    let a = 0, b = 1, d = Infinity;
    for (let i = 0; i < grupos.length; i++) for (let j = i + 1; j < grupos.length; j++) {
      const p = grupos[i].lab, q = grupos[j].lab, e = Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
      if (e < d) { d = e; a = i; b = j; }
    }
    if (grupos.length <= n) { separacao = d; break; }
    maiorJunta = Math.max(maiorJunta, d);
    const p = grupos[a], q = grupos[b], u = p.casas.length, v = q.casas.length;
    p.lab = p.lab.map((x, k) => (x * u + q.lab[k] * v) / (u + v));
    p.casas.push(...q.casas);
    grupos.splice(b, 1);
  }
  const reg = new Int8Array(C), cores = [];
  grupos.forEach((q, k) => { q.casas.forEach((i) => (reg[i] = k)); cores.push(cor[q.casas[0]].map(Math.round)); });
  const lido = { n, reg, cores, marca, x0, y0, passo, lado, maiorJunta, separacao };
  if (grupos.length !== n || separacao < maiorJunta * 1.2) return { ...lido, erro: "cores pouco claras" };
  for (let k = 0; k < n; k++) if (!ligadaSem(n, reg, k, -1)) return { ...lido, erro: "cores pouco claras" };
  return lido;
}

// A solução cumpre todas as regras?
function cumpreRegras(n, reg, sol) {
  return new Set(sol).size === n && new Set(sol.map((c, r) => reg[r * n + c])).size === n && sol.every((c, r) => c >= 0 && (r === 0 || Math.abs(c - sol[r - 1]) > 1));
}

// A rede joga o puzzle de cabeça, sem o jogo lhe dizer se acertou. No fim
// verifica as regras; se não bater certo, tenta outra vez a arriscar um pouco.
function resolverComIA(rede, n, reg, rng) {
  const unica = (s) => outraSolucao(n, reg, s) === null;
  if (n <= NMAX) for (let t = 0; t < 60; t++) {
    const estado = new Uint8Array(n * n), sol = new Array(n).fill(-1), ordem = [];
    for (let k = 0; k < n; k++) {
      const z = rede.frente(n, reg, estado);
      let a = -1, melhor = -Infinity;
      for (let i = 0; i < n * n; i++) {
        if (estado[i]) continue;
        const v = t ? z[i] / 0.8 - Math.log(-Math.log(rng() + 1e-12) + 1e-12) : z[i];
        if (v > melhor) { melhor = v; a = i; }
      }
      estado[a] = 1; sol[Math.floor(a / n)] = a % n;
      ordem.push({ casa: a, certeza: 1 / (1 + Math.exp(-z[a])) });
    }
    if (cumpreRegras(n, reg, sol)) return { sol, ordem, tentativas: t + 1, unica: unica(sol) };
  }
  return null; // a rede ainda não consegue este
}

if (typeof module !== "undefined") {
  Object.assign(globalThis, require("./jogo.js"), { NMAX: require("./rede.js").NMAX });
  module.exports = { lerTabuleiro, marcaDaCasa, pilulaLaranja, resolverComIA, cumpreRegras };
}
