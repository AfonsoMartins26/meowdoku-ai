# Meowdoku IA

Uma rede neuronal feita e treinada do zero que aprende sozinha a jogar **Meowdoku**, o puzzle em que cada linha, cada coluna e cada cor leva exatamente um gato, e os gatos nunca se tocam.

Ninguém lhe disse as regras. Ela tenta, o jogo responde certo ou errado, e ela ajusta-se. Ao fim de 1 milhão de jogos resolve praticamente todos os puzzles até 10×10, e há uma app para Mac que a põe a jogar no jogo verdadeiro.

![O Meowdoku à esquerda e a app à direita, a meio de um nível 10×10](docs/jogo-a-meio.png)

*O jogo verdadeiro à esquerda, a app à direita. Os gatos esbatidos são os que ela ainda vai pôr.*

**O que faz**

- **Vê** a janela do jogo e lê o tabuleiro.
- **Pensa:** a rede dá a cada casa a probabilidade de ter um gato.
- **Joga:** põe os gatos e passa sozinha ao nível seguinte.
- **Aprende** com cada nível que joga e com os próprios erros.
- **Aprende contigo:** se não conhecer um ecrã, carregas tu uma vez e ela decora.

**Sem IA já feita.** Não usa Claude, OpenAI nem nenhum modelo pronto, nem precisa de internet. São duas redes pequenas, treinadas aqui, que correm no teu computador. O resto é código normal.

[Descarregar a app para Mac](https://github.com/AfonsoMartins26/meowdoku-ia/releases/latest)

## Como é a rede por dentro

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/rede-escuro.svg">
  <img src="docs/rede-claro.svg" alt="O tabuleiro entra como números, passa por 6 blocos de neurónios e sai uma nota por casa">
</picture>

O desenho mostra só alguns neurónios, mas as linhas são pesos verdadeiros da rede treinada.

1. **Entrada.** Cada casa vira 23 números: se está livre, se tem gato ou se já falhou ali, e em que linha e coluna está.
2. **Seis blocos.** Em cada bloco, cada casa junta seis vistas: ela própria, a linha, a coluna, a cor, as vizinhas e o tabuleiro todo. É repetindo isto seis vezes que encadeia raciocínios do género "se o gato azul está aqui, então o verde só pode estar ali".
3. **Saída.** Uma nota por casa, que se transforma na probabilidade de ter lá um gato.

A mesma rede serve para todos os tamanhos, de 5×5 a 10×10.

> **Uma ajuda que lhe demos:** a rede vê que casas partilham linha, coluna, cor ou vizinhança. Que só pode haver um gato em cada grupo, e que os gatos não se tocam, descobriu ela a jogar.

### O que são os pesos

A rede é uma conta enorme com **174 401 números ajustáveis, os pesos**. Cada ligação entre dois neurónios tem um: positivo puxa a favor, negativo puxa contra, e quanto maior, mais conta. No início são aleatórios e ela joga à sorte. **Aprender é mudar os pesos.**

Em cada ronda de treino:

1. Joga 512 puzzles até ao fim. A cada tentativa, o jogo só responde certo ou errado.
2. Quando resolve um puzzle, sabe onde estavam os gatos, porque os encontrou.
3. Compara o que achava com o que aconteceu e calcula para que lado cada peso devia ter estado (a isto chama-se *backpropagation*).
4. Mexe cada peso um bocadinho nessa direção, e volta a jogar.

## O que aprendeu, e por que ordem

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/aprender-escuro.svg">
  <img src="docs/aprender-claro.svg" alt="Aos 5 mil jogos já quase não quebra regras, mas só depois começa a ganhar tabuleiros grandes">
</picture>

Aos 5 mil jogos já quase não quebra regras, mas ainda só ganha 0,2% dos 10×10. Primeiro aprende as regras, só depois o raciocínio. Medido em 1000 puzzles por tamanho que nunca viu no treino.

O mesmo puzzle, visto por ela em três alturas (ponto maior = mais certeza):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/olhar-escuro.svg">
  <img src="docs/olhar-claro.svg" alt="Sem treino vê tudo igual, aos 6 mil jogos hesita, com 1 milhão sabe onde estão os 8 gatos">
</picture>

### Resultado final

Puzzles resolvidos **sem um único erro**, num teste à parte com cerca de 4000 puzzles por tamanho (2568 no 5×5):

| Tamanho | 400 mil jogos | 1 milhão de jogos |
|---|---:|---:|
| 5×5 | 99,8% | **100%** |
| 6×6 | 99,6% | **99,8%** |
| 7×7 | 99,3% | **99,6%** |
| 8×8 | 98,5% | **99,2%** |
| 9×9 | 97,4% | **98,7%** |
| 10×10 | 96,4% | **98,7%** |

Com as 3 vidas do jogo, ganha pelo menos 99,9% em todos os tamanhos. Dos 13 primeiros níveis do jogo verdadeiro que esta versão viu, acertou em 12 à primeira. No outro, repensou antes de jogar e também o resolveu.

![O mesmo nível já resolvido, com os 10 gatos no sítio e a app a dizer "Nível resolvido!"](docs/jogo-resolvido.png)

*O mesmo nível 22, um 10×10, resolvido em 10 jogadas e sem erros. A app já está a estudá-lo.*

### Continua a aprender enquanto joga

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/erros-escuro.svg">
  <img src="docs/erros-claro.svg" alt="Depois de estudar 14 erros seus resolve 58 de 113 puzzles difíceis, contra 31 com puzzles normais e 2 antes">
</picture>

Depois de cada nível, a app estuda-o e procura puzzles em que ainda falha, porque é com os erros que mais aprende. Antes de guardar pesos novos, faz um exame: se piorou, deita-os fora.

**Um caso real:** o nível 23, um 10×10, foi o único em que não acertou à primeira. A rede original só o resolve em 2 de 9 sorteios, com até 60 tentativas em cada um. Depois de o estudar, passou a acertar logo à primeira.

### A segunda rede: os botões

Entre níveis aparecem prendas, prémios e classificações. Uma segunda rede (136 050 pesos) olha para cada botão e decide se faz avançar ("Continuar", "Recolher", "Nível 12") ou se é de evitar ("Ver anúncio", "Comprar", "Instalar"). Foi treinada com 152 mil botões desenhados por código. Nos testes, com pelo menos 90% de certeza, reconheceu 97,9% dos bons e confundiu 0,15% dos maus.

## Usar

### App para Mac

Precisas de um Mac com Apple Silicon, macOS 14 ou mais recente, e do Meowdoku instalado pela App Store.

1. Descarrega o zip nas [Releases](https://github.com/AfonsoMartins26/meowdoku-ia/releases/latest) e arrasta a app para Aplicações.
2. A app não está assinada pela Apple, por isso o macOS bloqueia-a na primeira vez. Se confias no código, vai a Definições do Sistema → Privacidade e Segurança e escolhe **Abrir na mesma**. Se preferires, constrói-a tu:
   ```bash
   app/construir.sh
   ```
3. Dá as duas permissões que ela pede: **Gravação do Ecrã** (para ver o tabuleiro) e **Acessibilidade** (para clicar). Só olha para a janela do Meowdoku e só clica nela. Quando as deres, ela percebe sozinha. Depois de instalares uma versão nova, carrega outra vez em **Permitir**: o macOS prende a autorização à versão exata da app.
4. Abre um nível e carrega em **Jogar este nível** ou **Jogar sempre**.

O que ela aprende fica em `~/Library/Application Support/Meowdoku IA`.

### Ver no browser

Abre `pagina/index.html`. Podes arrastar uma barra para ver a mesma rede com 0, 6 mil ou 1 milhão de jogos, e treinar uma mais pequena do zero, ao vivo. Num computador recente, em 5×5 aprende em cerca de 10 segundos.

<img src="docs/pagina.jpg" alt="A página onde se vê a rede a jogar em várias fases do treino">

### Treinar do zero

Precisas de Node, Python 3 e um Mac com Apple Silicon (usa a GPU através do MLX). Um milhão de jogos demorou 18 minutos num M5 Pro.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
src/preparar_dados.sh
.venv/bin/python src/treinar.py --jogos 1000000 --fotos 0 3000 6000 10000 20000 60000 400000 --saida modelos/novo
CEREBRO=pagina/cerebro.js .venv/bin/python src/exportar.py modelos/novo
.venv/bin/python src/treinar_botoes.py
```

## Onde está o quê

| Pasta | O que tem |
|---|---|
| `src/` | Treino das duas redes (Python e MLX) e gerador de puzzles |
| `pagina/` | O jogo, a rede escrita à mão em JavaScript e a página interativa |
| `pagina/rede.js` | A rede completa: jogar e aprender, sem bibliotecas |
| `pagina/ler.js` | Lê o tabuleiro a partir dos píxeis, com código normal |
| `app/` | A app para Mac (Swift) e a parte que aprende e navega |
| `modelos/` | Os pesos treinados |
| `docs/` | Gráficos deste README, gerados por `docs/graficos.py` |

## Limites e avisos

- Tabuleiros maiores do que 10×10 ainda não consegue: não treinou para eles.
- As prendas foram testadas num simulador, ainda não no jogo verdadeiro. Se parar numa, carrega tu uma vez.
- O jogo tem classificações contra outras pessoas. Joga limpo, e vê se os termos do jogo permitem jogar com ajuda automática.
- Projeto pessoal, para aprender. Não é oficial nem tem ligação à Oakever Games, dona do Meowdoku.
