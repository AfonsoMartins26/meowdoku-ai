// Meowdoku: regras e gerador de puzzles.
// Um puzzle n x n tem n regiões de cor. A solução tem exatamente um gato por
// linha, por coluna e por região, e dois gatos nunca se tocam (nem na diagonal).
// Este ficheiro corre tanto no Node como no browser.

function criarRng(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Devolve sol[linha] = coluna, com linhas vizinhas a pelo menos 2 colunas.
function gerarSolucao(n, rng) {
  const sol = new Array(n).fill(-1);
  function tentar(r, usadas) {
    if (r === n) return true;
    const cols = [];
    for (let c = 0; c < n; c++) {
      if (usadas & (1 << c)) continue;
      if (r > 0 && Math.abs(sol[r - 1] - c) < 2) continue;
      cols.push(c);
    }
    for (let i = cols.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [cols[i], cols[j]] = [cols[j], cols[i]];
    }
    for (const c of cols) {
      sol[r] = c;
      if (tentar(r + 1, usadas | (1 << c))) return true;
    }
    sol[r] = -1;
    return false;
  }
  tentar(0, 0);
  return sol;
}

// Procura uma solução diferente de `evitar`. Devolve null se não houver.
function outraSolucao(n, reg, evitar) {
  const sol = new Array(n).fill(-1);
  function tentar(r, cols, regs, igual) {
    if (r === n) return !igual;
    for (let c = 0; c < n; c++) {
      if (cols & (1 << c)) continue;
      if (r > 0 && Math.abs(sol[r - 1] - c) < 2) continue;
      const g = 1 << reg[r * n + c];
      if (regs & g) continue;
      sol[r] = c;
      if (tentar(r + 1, cols | (1 << c), regs | g, igual && evitar !== null && evitar[r] === c)) return true;
    }
    return false;
  }
  return tentar(0, 0, 0, evitar !== null) ? sol : null;
}

function vizinhos4(n, i) {
  const r = Math.floor(i / n), c = i % n, v = [];
  if (r > 0) v.push(i - n);
  if (r < n - 1) v.push(i + n);
  if (c > 0) v.push(i - 1);
  if (c < n - 1) v.push(i + 1);
  return v;
}

// A região g continua ligada se lhe tirarmos a casa `sem`?
function ligadaSem(n, reg, g, sem) {
  let inicio = -1, total = 0;
  for (let i = 0; i < n * n; i++) if (reg[i] === g && i !== sem) { inicio = i; total++; }
  if (total === 0) return false;
  const visto = new Uint8Array(n * n), pilha = [inicio];
  visto[inicio] = 1;
  let k = 0;
  while (pilha.length) {
    const i = pilha.pop();
    k++;
    for (const j of vizinhos4(n, i)) if (!visto[j] && j !== sem && reg[j] === g) { visto[j] = 1; pilha.push(j); }
  }
  return k === total;
}

function crescerRegioes(n, sol, rng) {
  const reg = new Int8Array(n * n).fill(-1);
  const peso = [];
  for (let r = 0; r < n; r++) { reg[r * n + sol[r]] = r; peso.push(0.15 + rng()); }
  let livres = n * n - n;
  while (livres > 0) {
    // escolhe uma região (com peso) e fá-la crescer uma casa
    let soma = 0;
    const fronteira = [];
    for (let i = 0; i < n * n; i++) {
      if (reg[i] !== -1) continue;
      for (const j of vizinhos4(n, i)) if (reg[j] !== -1) { fronteira.push([i, reg[j]]); soma += peso[reg[j]]; }
    }
    let x = rng() * soma, k = 0;
    while (k < fronteira.length - 1 && (x -= peso[fronteira[k][1]]) > 0) k++;
    reg[fronteira[k][0]] = fronteira[k][1];
    livres--;
  }
  return reg;
}

// Gera um puzzle com solução única: { n, reg, sol }.
function gerarPuzzle(n, rng) {
  for (;;) {
    const sol = gerarSolucao(n, rng);
    const reg = crescerRegioes(n, sol, rng);
    for (let it = 0; it < 60 * n; it++) {
      const outra = outraSolucao(n, reg, sol);
      if (outra === null) {
        // baralha os números das regiões para não revelarem a linha do gato
        const p = Array.from({ length: n }, (_, i) => i);
        for (let i = n - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [p[i], p[j]] = [p[j], p[i]]; }
        return { n, reg: reg.map((g) => p[g]), sol };
      }
      // estraga a solução extra: passa uma das casas dela para uma região vizinha
      const trocas = [];
      for (let r = 0; r < n; r++) {
        if (outra[r] === sol[r]) continue;
        const i = r * n + outra[r], g = reg[i];
        if (!ligadaSem(n, reg, g, i)) continue;
        for (const j of vizinhos4(n, i)) if (reg[j] !== g) trocas.push([i, reg[j]]);
      }
      if (trocas.length === 0) break;
      const [i, g] = trocas[Math.floor(rng() * trocas.length)];
      reg[i] = g;
    }
  }
}

if (typeof module !== "undefined") module.exports = { criarRng, gerarSolucao, outraSolucao, gerarPuzzle, ligadaSem, vizinhos4 };
