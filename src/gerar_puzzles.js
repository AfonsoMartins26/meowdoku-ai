// Gera muitos puzzles em paralelo para o treino.
// Uso: node src/gerar_puzzles.js <n> <quantidade> <seed> <ficheiro>
// Formato: por puzzle, n*n bytes de regiões seguidos de n bytes de solução.
const { Worker, isMainThread, parentPort, workerData } = require("worker_threads");
const fs = require("fs");
const { criarRng, gerarPuzzle } = require("../pagina/jogo.js");

if (isMainThread) {
  const [n, total, seed] = process.argv.slice(2, 5).map(Number);
  const ficheiro = process.argv[5];
  const W = 12, partes = [];
  const t0 = Date.now();
  let prontos = 0;
  for (let w = 0; w < W; w++) {
    const quantos = Math.floor(total / W) + (w < total % W ? 1 : 0);
    new Worker(__filename, { workerData: { n, quantos, seed: seed * 1000 + w } }).on("message", (b) => {
      partes[w] = Buffer.from(b);
      if (++prontos === W) {
        fs.writeFileSync(ficheiro, Buffer.concat(partes));
        console.log(`${n}x${n}: ${total} puzzles em ${((Date.now() - t0) / 1000).toFixed(1)}s -> ${ficheiro}`);
      }
    });
  }
} else {
  const { n, quantos, seed } = workerData;
  const rng = criarRng(seed), tam = n * n + n;
  const out = new Uint8Array(quantos * tam);
  for (let k = 0; k < quantos; k++) {
    const p = gerarPuzzle(n, rng);
    out.set(p.reg, k * tam);
    out.set(p.sol, k * tam + n * n);
  }
  parentPort.postMessage(out);
}
