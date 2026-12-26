// Sair dos ecrãs que não são níveis: prendas, prémios, classificações.
// A decisão é da nossa rede dos botões (src/treinar_botoes.py), treinada do zero,
// e do que a pessoa lhe ensinou a carregar. Não há leitor de texto nem IA já feita.

// Recorte -> imagem pequena em cinzento, com o contraste acertado. Igual a olhar() em Python.
function olhar(px, W, H, r, lw, lh) {
  const x0 = Math.max(0, Math.round(r.x)), y0 = Math.max(0, Math.round(r.y)), w = Math.min(W, Math.round(r.x + r.w)) - x0, h = Math.min(H, Math.round(r.y + r.h)) - y0, o = new Float32Array(lw * lh);
  for (let j = 0; j < lh; j++) for (let i = 0; i < lw; i++) {
    const a = Math.floor((j * h) / lh), b = Math.max(a + 1, Math.floor(((j + 1) * h) / lh)), c = Math.floor((i * w) / lw), d = Math.max(c + 1, Math.floor(((i + 1) * w) / lw));
    let s = 0;
    for (let y = a; y < b; y++) for (let x = c; x < d; x++) { const q = ((y0 + y) * W + x0 + x) * 4; s += 0.299 * px[q] + 0.587 * px[q + 1] + 0.114 * px[q + 2]; }
    o[j * lw + i] = s / ((b - a) * (d - c));
  }
  const m = o.reduce((a, b) => a + b, 0) / o.length, dp = Math.sqrt(o.reduce((a, b) => a + (b - m) ** 2, 0) / o.length);
  return o.map((v) => (v - m) / (dp + 1));
}

class RedeBotoes {
  constructor(B) {
    Object.assign(this, { lw: B.lw, lh: B.lh, classes: B.classes, bons: B.bons });
    const b = atob(B.pesos), P = (this.P = new Float32Array(b.length / 2)), K = B.classes.length;
    for (let k = 0; k < P.length; k++) { const h = b.charCodeAt(2 * k) | (b.charCodeAt(2 * k + 1) << 8), s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023; P[k] = e === 0 ? s * f * 2 ** -24 : s * (1 + f / 1024) * 2 ** (e - 15); }
    let o = 0;
    const camada = (n, t, viés) => { const c = { w: o, b: o + t }; o += t + viés; return Object.assign(c, n); };
    this.c = [camada({ e: 1, s: 16, k: 5 }, 16 * 25, 16), camada({ e: 16, s: 32, k: 3 }, 32 * 9 * 16, 32), camada({ e: 32, s: 32, k: 3 }, 32 * 9 * 32, 32)];
    this.d1 = camada({ e: 1152, s: 96 }, 1152 * 96, 96); this.d2 = camada({ e: 96, s: K }, 96 * K, K);
    const x = atob(B.exameImg);
    this.exame = B.exame.map((y, i) => ({ y, x: Float32Array.from({ length: B.lw * B.lh }, (_, k) => (x.charCodeAt(i * B.lw * B.lh + k) - 128) / 32) }));
  }
  // convoluções com passo 2; os dados são [linha][coluna][canal], como no MLX
  tracos(x) {
    const { P } = this;
    let a = x, h = this.lh, w = this.lw;
    for (const c of this.c) {
      const H = Math.ceil(h / 2), W = Math.ceil(w / 2), m = (c.k - 1) / 2, o = new Float32Array(H * W * c.s);
      for (let i = 0; i < H; i++) for (let j = 0; j < W; j++) for (let s = 0; s < c.s; s++) {
        let v = P[c.b + s], q = c.w + s * c.k * c.k * c.e;
        for (let p = 0; p < c.k; p++) for (let r = 0; r < c.k; r++, q += c.e) {
          const y = 2 * i + p - m, z = 2 * j + r - m;
          if (y < 0 || z < 0 || y >= h || z >= w) continue;
          const t = (y * w + z) * c.e;
          for (let e = 0; e < c.e; e++) v += P[q + e] * a[t + e];
        }
        o[(i * W + j) * c.s + s] = v > 0 ? v : 0;
      }
      a = o; h = H; w = W;
    }
    return a;
  }
  densa(c, a, relu) {
    const o = new Float32Array(c.s);
    for (let s = 0; s < c.s; s++) { let v = this.P[c.b + s]; for (let e = 0; e < c.e; e++) v += this.P[c.w + s * c.e + e] * a[e]; o[s] = relu && v < 0 ? 0 : v; }
    return o;
  }
  ver(x) {
    const t = this.tracos(x), h = this.densa(this.d1, t, true), z = this.densa(this.d2, h, false), m = Math.max(...z);
    let p = z.map((v) => Math.exp(v - m)); const s = p.reduce((a, b) => a + b, 0); p = p.map((v) => v / s);
    return { t, h, p, avanca: p.slice(0, this.bons).reduce((a, b) => a + b, 0), classe: this.classes[p.indexOf(Math.max(...p))] };
  }
  nota() { return this.exame.filter((e) => this.ver(e.x).avanca > 0.5 === e.y < this.bons).length; }
  // Aprende que este botão faz (ou não) avançar. Só mexe nas duas últimas camadas,
  // e desfaz tudo se passar a reconhecer pior os botões do exame.
  aprender(x, avanca) {
    const antes = this.P.slice(), nota = this.nota();
    for (let k = 0; k < 25; k++) {
      const { t, h, p, avanca: s } = this.ver(x);
      if (avanca ? s > 0.97 : s < 0.03) break;
      const d = p.map((v, i) => v - (i < this.bons === avanca ? v / Math.max(1e-6, avanca ? s : 1 - s) : 0)), dh = new Float32Array(96), lr = 0.01;
      for (let i = 0; i < this.d2.s; i++) for (let e = 0; e < 96; e++) { dh[e] += d[i] * this.P[this.d2.w + i * 96 + e]; this.P[this.d2.w + i * 96 + e] -= lr * d[i] * h[e]; }
      for (let i = 0; i < 96; i++) { if (h[i] <= 0) continue; for (let e = 0; e < 1152; e++) this.P[this.d1.w + i * 1152 + e] -= lr * 0.1 * dh[i] * t[e]; }
    }
    if (this.nota() < nota - 1) { this.P.set(antes); return false; }
    return true;
  }
}

// Manchas de uma cor dentro de limites de tamanho.
function manchasDe(eh, W, H, y0, lim) {
  const visto = new Uint8Array(W * H), out = [], pilha = [];
  for (let i = y0 * W; i < W * H; i++) {
    if (visto[i] || !eh(i)) continue;
    let a = W, b = 0, c = H, d = 0, k = 0;
    pilha.push(i); visto[i] = 1;
    while (pilha.length) {
      const q = pilha.pop(), x = q % W, y = (q - x) / W; k++;
      if (x < a) a = x; if (x > b) b = x; if (y < c) c = y; if (y > d) d = y;
      for (const j of [x > 0 ? q - 1 : -1, x < W - 1 ? q + 1 : -1, q - W, q + W]) if (j >= y0 * W && j < W * H && !visto[j] && eh(j)) { visto[j] = 1; pilha.push(j); }
    }
    const w = b - a + 1, h = d - c + 1;
    if (w > lim[0] * W && w < lim[1] * W && h > lim[2] * H && h < lim[3] * H && k > 0.45 * w * h) out.push({ x: a, y: c, w, h });
  }
  return out;
}

// Sítios onde pode fazer sentido tocar: as pílulas laranja do jogo e o texto
// amarelo ao fundo dos ecrãs escuros ("Toca para continuar").
function candidatos(px, W, H) {
  const laranja = (i) => px[4 * i] > 210 && Math.abs(px[4 * i + 1] - 150) < 28 && px[4 * i + 2] < 100;
  const l = manchasDe(laranja, W, H, Math.floor(0.2 * H), [0.2, 0.8, 0.035, 0.14]);
  const amarelo = (i) => px[4 * i] > 215 && px[4 * i + 1] > 180 && px[4 * i + 2] < 185 && px[4 * i] - px[4 * i + 2] > 60;
  // a faixa amarela mais ao fundo, de baixo para cima
  let a = W, b = 0, c = H, d = 0, k = 0, vazias = 0;
  for (let y = Math.floor(0.99 * H); y > 0.8 * H && !(k && vazias > 4); y--) {
    let nesta = 0;
    for (let x = Math.floor(0.12 * W); x < 0.88 * W; x++) if (amarelo(y * W + x)) { nesta++; if (x < a) a = x; if (x > b) b = x; }
    if (nesta) { k += nesta; c = y; if (!d) d = y; vazias = 0; } else vazias++;
  }
  const w = b - a, h = d - c;
  if (k > 60 && w > 0.18 * W && h > 0.01 * H && h < 0.05 * H && Math.abs((a + b) / 2 - W / 2) < 0.06 * W) {
    let escuro = 0, t = 0;
    for (let x = a; x < b; x += 3) for (const y of [c - 4, Math.min(H - 1, d + 4)]) { const q = (y * W + x) * 4; t++; if (Math.max(px[q], px[q + 1], px[q + 2]) < 90) escuro++; }
    if (escuro > 0.8 * t) l.push({ x: a - 0.12 * h, y: c - 0.18 * h, w: w + 0.24 * h, h: 1.36 * h });
  }
  return l;
}

// Um retrato minúsculo do ecrã, para reconhecer um ecrã já ensinado.
const RW = 12, RH = 18;
function retrato(px, W, H) {
  const o = [];
  for (let j = 0; j < RH; j++) for (let i = 0; i < RW; i++) {
    const s = [0, 0, 0]; let k = 0;
    for (let y = Math.floor((j * (H - 34)) / RH) + 34; y < ((j + 1) * (H - 34)) / RH + 34; y += 3) for (let x = Math.floor((i * W) / RW); x < ((i + 1) * W) / RW; x += 3) { const q = (Math.min(H - 1, Math.floor(y)) * W + Math.min(W - 1, x)) * 4; s[0] += px[q]; s[1] += px[q + 1]; s[2] += px[q + 2]; k++; }
    o.push(...s.map((v) => Math.round(v / k)));
  }
  return o;
}
const distancia = (a, b) => a.reduce((s, v, i) => s + Math.abs(v - b[i]), 0) / a.length;

// Botão à volta de um toque: a mancha de cor lisa onde a pessoa carregou.
function botaoEm(px, W, H, x, y) {
  for (const [dx, dy] of [[0, 0], [0, -0.022], [0, 0.022], [-0.1, 0], [0.1, 0]]) {
    const i = Math.round(y + dy * H) * W + Math.round(x + dx * W), r = px[4 * i], g = px[4 * i + 1], b = px[4 * i + 2];
    const eh = (j) => Math.abs(px[4 * j] - r) < 22 && Math.abs(px[4 * j + 1] - g) < 22 && Math.abs(px[4 * j + 2] - b) < 22;
    const m = manchasDe(eh, W, H, 0, [0.15, 0.85, 0.03, 0.14]).find((q) => x >= q.x && x <= q.x + q.w && y >= q.y && y <= q.y + q.h);
    if (m) return m;
  }
  return null;
}

if (typeof module !== "undefined") module.exports = { olhar, RedeBotoes, candidatos, retrato, distancia, botaoEm };
