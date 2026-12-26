// A rede neuronal, escrita à mão: joga (frente) e aprende (trás).
// É a mesma arquitetura de src/treinar.py, por isso os pesos treinados lá
// funcionam aqui. Corre no Node, no browser e dentro de um Worker.

const NMAX = 10, ENTRADAS = 3 + 2 * NMAX;

// y[yo..] += W x, em que W tem H linhas, começa em `o` e salta `passo` por linha
function matVec(W, o, passo, H, x, xo, y, yo) {
  for (let i = 0; i < H; i++) {
    let s = 0;
    const w = o + i * passo;
    for (let j = 0; j < H; j++) s += W[w + j] * x[xo + j];
    y[yo + i] += s;
  }
}
// y += W^T d
function matTVec(W, o, passo, H, d, dOff, y, yo) {
  for (let i = 0; i < H; i++) {
    const v = d[dOff + i];
    if (v === 0) continue;
    const w = o + i * passo;
    for (let j = 0; j < H; j++) y[yo + j] += v * W[w + j];
  }
}
// G += d x^T
function externo(G, o, passo, H, d, dOff, x, xo) {
  for (let i = 0; i < H; i++) {
    const v = d[dOff + i];
    if (v === 0) continue;
    const w = o + i * passo;
    for (let j = 0; j < H; j++) G[w + j] += v * x[xo + j];
  }
}

class Rede {
  constructor(H, camadas, rng) {
    this.H = H; this.camadas = camadas;
    let k = 0;
    const pede = (t) => { const o = k; k += t; return o; };
    this.eW = pede(H * ENTRADAS); this.eb = pede(H);
    this.bl = [];
    for (let l = 0; l < camadas; l++) this.bl.push({ aW: pede(6 * H * H), ab: pede(H), bW: pede(H * H), bb: pede(H) });
    this.sW = pede(H); this.sb = pede(1);
    this.total = k;
    this.P = new Float32Array(k);
    if (rng) {
      const enche = (o, t, lim) => { for (let i = 0; i < t; i++) this.P[o + i] = (rng() * 2 - 1) * lim; };
      const e = 1 / Math.sqrt(ENTRADAS), a = 1 / Math.sqrt(6 * H), b = 1 / Math.sqrt(H);
      enche(this.eW, H * ENTRADAS, e); enche(this.eb, H, e);
      for (const q of this.bl) { enche(q.aW, 6 * H * H, a); enche(q.ab, H, a); enche(q.bW, H * H, 0.1 * b); enche(q.bb, H, b); }
      enche(this.sW, H, b); enche(this.sb, 1, b);
    }
    this.viz = {};
  }

  vizinhos(n) {
    if (this.viz[n]) return this.viz[n];
    const v = [];
    for (let i = 0; i < n * n; i++) {
      const r = Math.floor(i / n), c = i % n, l = [];
      for (let a = r - 1; a <= r + 1; a++) for (let b = c - 1; b <= c + 1; b++)
        if ((a !== r || b !== c) && a >= 0 && b >= 0 && a < n && b < n) l.push(a * n + b);
      v.push(l);
    }
    return (this.viz[n] = v);
  }

  // reg: cor de cada casa; estado: 0 livre, 1 gato, 2 tentativa falhada.
  // Devolve uma nota por casa (positiva = "acho que há gato").
  frente(n, reg, estado, guarda) {
    const { H, P } = this, C = n * n, viz = this.vizinhos(n);
    const tam = new Float32Array(n);
    for (let i = 0; i < C; i++) tam[reg[i]]++;
    let h = new Float32Array(C * H);
    for (let i = 0; i < C; i++) {
      const e0 = estado[i] === 1 ? 0 : estado[i] === 2 ? 1 : 2, e1 = 3 + Math.floor(i / n), e2 = 3 + NMAX + (i % n);
      for (let k = 0; k < H; k++) { const w = this.eW + k * ENTRADAS; h[i * H + k] = P[w + e0] + P[w + e1] + P[w + e2] + P[this.eb + k]; }
    }
    const memo = [];
    for (const b of this.bl) {
      // médias por linha, coluna, cor, vizinhança e tabuleiro
      const lin = new Float32Array(n * H), col = new Float32Array(n * H), cor = new Float32Array(n * H), tudo = new Float32Array(H), vz = new Float32Array(C * H);
      for (let i = 0; i < C; i++) {
        const r = Math.floor(i / n) * H, c = (i % n) * H, g = reg[i] * H, o = i * H, ig = 1 / tam[reg[i]];
        for (let k = 0; k < H; k++) { const v = h[o + k]; lin[r + k] += v / n; col[c + k] += v / n; cor[g + k] += v * ig; tudo[k] += v / C; }
        for (const j of viz[i]) for (let k = 0; k < H; k++) vz[o + k] += h[j * H + k] / 8;
      }
      const S = 6 * H, uL = new Float32Array(n * H), uC = new Float32Array(n * H), uG = new Float32Array(n * H), uT = new Float32Array(H);
      for (let a = 0; a < n; a++) {
        matVec(P, b.aW + H, S, H, lin, a * H, uL, a * H);
        matVec(P, b.aW + 2 * H, S, H, col, a * H, uC, a * H);
        matVec(P, b.aW + 3 * H, S, H, cor, a * H, uG, a * H);
      }
      matVec(P, b.aW + 5 * H, S, H, tudo, 0, uT, 0);
      const u = new Float32Array(C * H), nh = new Float32Array(C * H);
      for (let i = 0; i < C; i++) {
        const o = i * H, r = Math.floor(i / n) * H, c = (i % n) * H, g = reg[i] * H;
        matVec(P, b.aW, S, H, h, o, u, o);
        matVec(P, b.aW + 4 * H, S, H, vz, o, u, o);
        for (let k = 0; k < H; k++) {
          const v = u[o + k] + uL[r + k] + uC[c + k] + uG[g + k] + uT[k] + P[b.ab + k];
          u[o + k] = v > 0 ? v : 0;
          nh[o + k] = h[o + k] + P[b.bb + k];
        }
        matVec(P, b.bW, H, H, u, o, nh, o);
      }
      if (guarda) memo.push({ h, lin, col, cor, tudo, vz, u });
      h = nh;
    }
    const z = new Float32Array(C);
    for (let i = 0; i < C; i++) { let s = P[this.sb]; for (let k = 0; k < H; k++) s += P[this.sW + k] * h[i * H + k]; z[i] = s; }
    if (guarda) this.memo = { h, camadas: memo, tam };
    return z;
  }

  // Soma em G os gradientes, dado dz = derivada da perda em cada nota.
  tras(n, reg, estado, dz, G) {
    const { H, P } = this, C = n * n, viz = this.vizinhos(n), S = 6 * H, { tam } = this.memo;
    let dh = new Float32Array(C * H);
    for (let i = 0; i < C; i++) {
      if (dz[i] === 0) continue;
      G[this.sb] += dz[i];
      for (let k = 0; k < H; k++) { G[this.sW + k] += dz[i] * this.memo.h[i * H + k]; dh[i * H + k] = dz[i] * P[this.sW + k]; }
    }
    for (let l = this.camadas - 1; l >= 0; l--) {
      const b = this.bl[l], m = this.memo.camadas[l];
      const du = new Float32Array(C * H), dL = new Float32Array(n * H), dC = new Float32Array(n * H), dG = new Float32Array(n * H), dT = new Float32Array(H), dv = new Float32Array(C * H);
      const novo = Float32Array.from(dh);
      for (let i = 0; i < C; i++) {
        const o = i * H, r = Math.floor(i / n) * H, c = (i % n) * H, g = reg[i] * H;
        for (let k = 0; k < H; k++) G[b.bb + k] += dh[o + k];
        externo(G, b.bW, H, H, dh, o, m.u, o);
        matTVec(P, b.bW, H, H, dh, o, du, o);
        for (let k = 0; k < H; k++) {
          if (m.u[o + k] <= 0) { du[o + k] = 0; continue; }
          const v = du[o + k];
          G[b.ab + k] += v; dL[r + k] += v; dC[c + k] += v; dG[g + k] += v; dT[k] += v;
        }
        externo(G, b.aW, S, H, du, o, m.h, o);
        externo(G, b.aW + 4 * H, S, H, du, o, m.vz, o);
        matTVec(P, b.aW, S, H, du, o, novo, o);
        matTVec(P, b.aW + 4 * H, S, H, du, o, dv, o);
      }
      const vL = new Float32Array(n * H), vC = new Float32Array(n * H), vG = new Float32Array(n * H), vT = new Float32Array(H);
      for (let a = 0; a < n * H; a += H) {
        externo(G, b.aW + H, S, H, dL, a, m.lin, a); matTVec(P, b.aW + H, S, H, dL, a, vL, a);
        externo(G, b.aW + 2 * H, S, H, dC, a, m.col, a); matTVec(P, b.aW + 2 * H, S, H, dC, a, vC, a);
        externo(G, b.aW + 3 * H, S, H, dG, a, m.cor, a); matTVec(P, b.aW + 3 * H, S, H, dG, a, vG, a);
      }
      externo(G, b.aW + 5 * H, S, H, dT, 0, m.tudo, 0); matTVec(P, b.aW + 5 * H, S, H, dT, 0, vT, 0);
      for (let i = 0; i < C; i++) {
        const o = i * H, r = Math.floor(i / n) * H, c = (i % n) * H, g = reg[i] * H, ig = 1 / tam[reg[i]];
        for (let k = 0; k < H; k++) novo[o + k] += (vL[r + k] + vC[c + k]) / n + vG[g + k] * ig + vT[k] / C;
        for (const j of viz[i]) for (let k = 0; k < H; k++) novo[o + k] += dv[j * H + k] / 8;
      }
      dh = novo;
    }
    for (let i = 0; i < C; i++) {
      const e0 = estado[i] === 1 ? 0 : estado[i] === 2 ? 1 : 2, e1 = 3 + Math.floor(i / n), e2 = 3 + NMAX + (i % n);
      for (let k = 0; k < H; k++) { const v = dh[i * H + k], w = this.eW + k * ENTRADAS; G[w + e0] += v; G[w + e1] += v; G[w + e2] += v; G[this.eb + k] += v; }
    }
  }
}

// Joga um puzzle. temp = 0 joga sempre a melhor casa; temp > 0 experimenta.
// O jogo só responde "certo" ou "errado" a cada tentativa.
function jogarPuzzle(rede, p, temp, rng, maxErros) {
  const C = p.n * p.n, estado = new Uint8Array(C), jogadas = [];
  let certos = 0, erros = 0;
  while (certos < p.n && erros < maxErros) {
    const z = rede.frente(p.n, p.reg, estado);
    let a = -1, melhor = -Infinity;
    for (let i = 0; i < C; i++) {
      if (estado[i]) continue;
      const v = temp > 0 ? z[i] / temp - Math.log(-Math.log(rng() + 1e-12) + 1e-12) : z[i];
      if (v > melhor) { melhor = v; a = i; }
    }
    const certo = p.sol[Math.floor(a / p.n)] === a % p.n;
    estado[a] = certo ? 1 : 2;
    certo ? certos++ : erros++;
    jogadas.push(a);
  }
  return { jogadas, erros, resolvido: certos === p.n };
}

// Treina uma rede do zero: joga, guarda os jogos na memória e aprende com eles.
class Treinador {
  constructor(n, H, camadas, seed, lr) {
    this.n = n; this.rng = criarRng(seed); this.lr = lr || 3e-3;
    this.rede = new Rede(H, camadas, this.rng);
    const t = this.rede.total;
    this.G = new Float32Array(t); this.m = new Float32Array(t); this.v = new Float32Array(t);
    this.memoria = []; this.jogos = 0; this.passos = 0;
  }

  // Um jogo novo, até resolver (as falhas também ensinam).
  jogar() {
    const p = gerarPuzzle(this.n, this.rng);
    const j = jogarPuzzle(this.rede, p, 0.5, this.rng, Infinity);
    this.memoria[this.jogos % 6000] = { p, jogadas: j.jogadas };
    this.jogos++;
  }

  // Um passo de aprendizagem com momentos sorteados da memória.
  aprender(lote) {
    return this.aprenderCom(Array.from({ length: lote }, () => this.memoria[Math.floor(this.rng() * this.memoria.length)]));
  }

  // Um passo de aprendizagem com estes jogos, de qualquer tamanho.
  aprenderCom(jogos) {
    const { rede, G, m, v, rng } = this, lote = jogos.length;
    G.fill(0);
    let soma = 0;
    for (const { p, jogadas } of jogos) {
      const n = p.n, C = n * n;
      const estado = new Uint8Array(C), t = Math.floor(rng() * jogadas.length);
      // resolvido o puzzle, a rede já sabe quais das suas tentativas eram gatos
      const gato = (i) => p.sol[Math.floor(i / n)] === i % n;
      for (let k = 0; k < t; k++) estado[jogadas[k]] = gato(jogadas[k]) ? 1 : 2;
      const z = rede.frente(n, p.reg, estado, true), dz = new Float32Array(C), livres = C - t;
      for (let i = 0; i < C; i++) {
        if (estado[i]) continue;
        const s = 1 / (1 + Math.exp(-z[i])), y = gato(i) ? 1 : 0;
        dz[i] = (s - y) / livres / lote;
        soma -= Math.log((y ? s : 1 - s) + 1e-9) / livres / lote;
      }
      rede.tras(n, p.reg, estado, dz, G);
    }
    let norma = 0;
    for (let i = 0; i < G.length; i++) norma += G[i] * G[i];
    const corte = Math.min(1, 1 / (Math.sqrt(norma) + 1e-6));
    this.passos++;
    const lr = this.lr * Math.min(1, this.passos / 50), b1 = 1 - 0.9 ** this.passos, b2 = 1 - 0.999 ** this.passos;
    for (let i = 0; i < G.length; i++) {
      const g = G[i] * corte;
      m[i] = 0.9 * m[i] + 0.1 * g; v[i] = 0.999 * v[i] + 0.001 * g * g;
      rede.P[i] -= (lr * (m[i] / b1)) / (Math.sqrt(v[i] / b2) + 1e-8);
    }
    return soma;
  }
}

if (typeof module !== "undefined") {
  Object.assign(globalThis, require("./jogo.js"));
  module.exports = { NMAX, ENTRADAS, Rede, Treinador, jogarPuzzle };
}
