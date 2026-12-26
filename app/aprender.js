// A rede continua a aprender com os níveis que joga no jogo verdadeiro.
// Corre num Worker, para o painel não prender.

// Roda e espelha um puzzle: o mesmo nível visto de 8 maneiras.
function girar(p, k) {
  const { n } = p, reg = new Int8Array(n * n), sol = new Array(n);
  const vai = (r, c) => { for (let i = 0; i < (k & 3); i++) [r, c] = [c, n - 1 - r]; return k & 4 ? [r, n - 1 - c] : [r, c]; };
  for (let r = 0; r < n; r++) for (let c = 0; c < n; c++) { const [a, b] = vai(r, c); reg[a * n + b] = p.reg[r * n + c]; if (p.sol[r] === c) sol[a] = b; }
  return { n, reg, sol };
}

class Estudante {
  constructor(H, camadas, original, seed, atual, niveis) {
    this.t = new Treinador(5, H, camadas, seed, 1e-4); // passos pequenos: afinar sem esquecer
    this.t.rede.P.set(original);
    this.niveis = niveis || [];
    const r = criarRng(2026);
    this.exame = Array.from({ length: 48 }, (_, i) => this.momento(gerarPuzzle(6 + (i % 5), r), r));
    this.limite = this.perda(this.exame) * 1.15; // nunca pode ficar pior do que isto
    if (atual) { this.t.rede.P.set(atual); if (!(this.perda(this.exame) <= this.limite)) this.t.rede.P.set(original); }
  }
  aPrimeira(p) { const j = jogarPuzzle(this.t.rede, p, 0, null, 1); return j.resolvido; }
  // Gera puzzles até encontrar um que ela falhe. É com esses que mais aprende.
  procurarErro(ms) {
    const fim = Date.now() + ms;
    while (Date.now() < fim) { const p = gerarPuzzle(8 + Math.floor(this.t.rng() * 3), this.t.rng); if (!this.aPrimeira(p)) return p; }
    return null;
  }
  // Um jogo com os gatos por uma ordem qualquer.
  jogo(p) {
    const j = p.sol.map((c, r) => r * p.n + c), { rng } = this.t;
    for (let i = j.length - 1; i > 0; i--) { const k = Math.floor(rng() * (i + 1)); [j[i], j[k]] = [j[k], j[i]]; }
    return { p, jogadas: j };
  }
  momento(p, r) {
    const estado = new Uint8Array(p.n * p.n);
    p.sol.forEach((c, l) => { if (r() < 0.35) estado[l * p.n + c] = 1; });
    return { p, estado };
  }
  // Quanto a rede hesita nestes momentos (0 = certeza absoluta e certa).
  perda(momentos) {
    let s = 0, k = 0;
    for (const { p, estado } of momentos) {
      const z = this.t.rede.frente(p.n, p.reg, estado);
      z.forEach((v, i) => { if (estado[i]) return; const y = p.sol[Math.floor(i / p.n)] === i % p.n ? 1 : -1; s += Math.log1p(Math.exp(-y * v)); k++; });
    }
    return s / k;
  }
  // Aprende com um nível novo. Mistura-o com níveis antigos e puzzles gerados,
  // e só fica com o que aprendeu se não piorar no exame.
  estudar(p, passos, guardar) {
    const { t } = this, antes = t.rede.P.slice(), m = t.m.slice(), v = t.v.slice();
    this.niveis.push(p);
    for (let s = 0; s < passos; s++) {
      const lote = [];
      for (let i = 0; i < 5 && this.niveis.length; i++) {
        const q = i < 2 ? p : this.niveis[Math.floor(t.rng() * this.niveis.length)];
        lote.push(this.jogo(girar(q, Math.floor(t.rng() * 8))));
      }
      while (lote.length < 12) lote.push(this.jogo(gerarPuzzle(5 + Math.floor(t.rng() * 6), t.rng)));
      t.aprenderCom(lote);
    }
    if (guardar === false) this.niveis.pop();
    const aceite = this.perda(this.exame) <= this.limite;
    if (!aceite) { t.rede.P.set(antes); t.m.set(m); t.v.set(v); }
    return aceite;
  }
}

// O que corre no Worker: estuda cada nível que chega e, nos intervalos, os próprios erros.
function trabalhoEstudar() {
  let e, fila = [], casa = 0, ocupado = false;
  const dar = (m) => postMessage({ ...m, P: e.t.rede.P.slice() });
  function passo() {
    if (fila.length) {
      const { p, falhou } = fila.shift(), aceite = e.estudar(p, falhou ? 20 : 8);
      dar({ tipo: "nivel", aceite, aPrimeira: e.aPrimeira(p) });
      casa = Date.now() + 20000; // depois de cada nível, uns segundos de trabalho de casa
    } else if (Date.now() < casa) {
      const p = e.procurarErro(1500);
      if (p) dar({ tipo: "erro", aceite: e.estudar(p, 12, false) });
    } else { ocupado = false; postMessage({ tipo: "descanso" }); return; }
    setTimeout(passo, 30);
  }
  onmessage = ({ data: d }) => {
    if (d.original) e = new Estudante(d.H, d.camadas, d.original, d.seed, d.atual, d.niveis);
    if (d.p) fila.push(d);
    if (!ocupado && fila.length) { ocupado = true; passo(); }
  };
}

if (typeof module !== "undefined") {
  const raiz = require("path").join(__dirname, "../pagina/");
  Object.assign(globalThis, require(raiz + "jogo.js"), require(raiz + "rede.js"));
  module.exports = { girar, Estudante };
}
