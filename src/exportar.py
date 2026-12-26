"""Passa os cérebros treinados e o histórico para pagina/pesos.js.

Uso: .venv/bin/python src/exportar.py modelos/final
"""
import base64, glob, json, os, re, sys
import numpy as np
import mlx.core as mx

pasta = sys.argv[1]
cfg = json.load(open(f"{pasta}/config.json"))
hist = json.load(open(f"{pasta}/historico.json"))


def achatar(ficheiro):
    w = {k: np.array(v) for k, v in mx.load(ficheiro).items()}
    ordem = ["entrada.weight", "entrada.bias"]
    for l in range(cfg["camadas"]):
        ordem += [f"blocos.{l}.{p}" for p in ("a.weight", "a.bias", "b.weight", "b.bias")]
    ordem += ["saida.weight", "saida.bias"]
    assert sorted(ordem) == sorted(w), "a arquitetura mudou"
    return np.concatenate([w[k].reshape(-1) for k in ordem])


fotos = sorted(int(re.search(r"foto_(\d+)", f)[1]) for f in glob.glob(f"{pasta}/foto_*.safetensors"))
cerebros = []
for nome, alvo in [(f"foto_{f}", f) for f in fotos] + [("final", cfg["jogos"])]:
    h = next(h for h in hist if h["jogos"] >= alvo)     # avaliado no mesmo momento da foto
    p = achatar(f"{pasta}/{nome}.safetensors").astype(np.float16)
    cerebros.append(dict(jogos=h["jogos"], pesos=base64.b64encode(p.tobytes()).decode()))

curto = [dict(jogos=h["jogos"], res={n: [round(v[k], 4) for k in ("vitorias", "perfeitos", "ilegais")] for n, v in h["res"].items()}) for h in hist]
with open("pagina/pesos.js", "w") as f:
    f.write("// Gerado por src/exportar.py. Pesos em float16/base64.\n")
    f.write("const CEREBROS = " + json.dumps(dict(h=cfg["h"], camadas=cfg["camadas"], lista=cerebros)) + ";\n")
    f.write("// por tamanho: [ganha com menos de 3 erros, sem erros, jogadas que quebram regras visíveis]\n")
    f.write("const HISTORICO = " + json.dumps(curto) + ";\n")
    f.write('if (typeof module !== "undefined") module.exports = { CEREBROS, HISTORICO };\n')
print([c["jogos"] for c in cerebros], os.path.getsize("pagina/pesos.js") // 1024, "KB")

# só o cérebro final, para as apps que jogam (mais leve)
p = achatar(f"{pasta}/final.safetensors").astype(np.float16)
with open(os.environ.get("CEREBRO", os.devnull), "w") as f:
    f.write("// Gerado por src/exportar.py.\nconst CEREBRO = " + json.dumps(dict(h=cfg["h"], camadas=cfg["camadas"], jogos=hist[-1]["jogos"], pesos=base64.b64encode(p.tobytes()).decode())) + ";\n")
    f.write('if (typeof module !== "undefined") module.exports = { CEREBRO };\n')
