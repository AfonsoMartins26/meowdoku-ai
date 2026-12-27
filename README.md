# Meowdoku AI

A neural network, built and trained from scratch, that taught itself to play **Meowdoku**: the puzzle where every row, every column and every colour gets exactly one cat, and cats never touch. It comes with a Mac app that lets it play the real game.

**[Install the app](#install-the-app)** · **[How it works](#how-the-network-works)** · **[How it keeps learning](#how-it-studies-the-levels-it-plays)** · **[Train it yourself](#train-it-yourself)**

![The real game on the left and the app on the right, halfway through a level](docs/playing.png)

*The real game on the left, the app on the right. The faded cats are the ones it is about to place.*

Nobody told it the rules. It tried a cell, the game answered right or wrong, and it adjusted. After 300,000 games it solves practically every puzzle, **on boards of any size**.

## What it does

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/pieces-dark.svg">
  <img src="docs/pieces-light.svg" alt="The app takes pictures of the game, asks the three networks what to do, checks the answer and taps">
</picture>

- **It plays whole levels**, and the app checks that the answer follows the rules before it taps.
- **It goes from level to level by itself**, past gifts, rankings and ads.
- **It keeps learning** from every level it plays, and above all from its own mistakes.
- **It learns from you:** if it does not know a screen, tap once where it's needed and it remembers.

**There is no ready-made AI in here.** No pre-trained models, no APIs, no internet. Just three small networks, trained in this repository and running on your own computer:

| Network | The question it answers | It learned from | Weights | How good it is |
|---|---|---|---:|---|
| [Board](neural_network/network.py) | Where are the cats? | 300,000 games it played | 222,273 | wins 100% of the 10×10 boards and 96% of the 20×20, a size it had never seen |
| [Buttons](neural_network/button_network.py) | Which button moves the game on? | 192,000 drawn buttons | 136,050 | finds 98.4% of the good ones, falls for 0.4% of the bad ones |
| [Ads](neural_network/close_network.py) | Where is the X of this ad? | 160,000 drawn symbols | 88,551 | finds all of them, and in 0.2% of the empty corners sees one that is not there |

## Install the app

You need a Mac with Apple silicon, macOS 14 or later, and Meowdoku from the App Store. You don't need Python or anything else: it all comes inside the app.

<img align="right" width="250" src="docs/allow.png" alt="The app asking for its two permissions, each with an Allow button">

1. **Download** `Meowdoku-AI-mac.zip` from the [latest release](https://github.com/AfonsoMartins26/meowdoku-ai/releases/latest), open it, and drag **Meowdoku AI** to Applications.
2. **Open it.** The app is not signed by Apple, so macOS blocks it the first time. If you trust the code, go to System Settings → Privacy & Security and choose **Open Anyway**.
3. **Press Allow twice**, and turn on Meowdoku AI in the list that opens each time:
   - **Screen Recording**, to see the board. It only looks at the Meowdoku window.
   - **Accessibility**, to tap on it. It only taps on that window.
4. **Open a level** in Meowdoku and press **Play this level**, or **Keep playing** to let it go on by itself.

Keep the game in front while it plays. If you go to another window, it waits for you to come back.

<br clear="right">

| If this happens | Do this |
|---|---|
| Allow is already on, but the app still asks for it | Press **Allow** in the app again. macOS ties each permission to the exact version of an app, so every update needs it once more. |
| It says "Paused" | Bring Meowdoku to the front, with nothing covering it. |
| It says "I don't know this screen" | Tap where it's needed. It watches, and does it by itself next time. |
| An ad takes a while | It is waiting for the X. That is better than pressing a button that would open a store. |
| You want it gone | Delete the app, and the folder `~/Library/Application Support/Meowdoku AI`, where it keeps what it learned. |

## How the network works

The whole network fits in one short Python file: [`neural_network/network.py`](neural_network/network.py).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/network-dark.svg">
  <img src="docs/network-light.svg" alt="The board goes in, passes through identical blocks of neurons, and every cell gets a score">
</picture>

*Only a few neurons are drawn, but the lines are real weights of the trained network.*

1. **Input.** Each cell starts out knowing just one thing: whether it is free, holds a cat, or was a wrong guess.
2. **Blocks.** In every block, each cell gathers the eight views of the board at the bottom of the drawing. Repeating this is what lets it chain ideas such as "the blue cat has to be in this row, so the green one can't be here".
3. **Output.** One score per cell, which becomes the probability of a cat being there.

> **What we did tell it:** which cells share a row, a column, a colour or an edge. That each of those groups holds only one cat, and that cats never touch, it found out by playing.

### Why any size works

The network never knows *where* a cell is, only *what it shares* a row, a column, a colour or an edge with. Those relations are the same on a 5×5 and on a 20×20. It also never adds things up over a row or a colour, which would grow with the board. It looks at the average ("what is this row like?") and at the biggest value ("is there any cell like this here?").

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/sizes-dark.svg">
  <img src="docs/sizes-light.svg" alt="Puzzles solved without mistakes by board size, including sizes the network never trained on">
</picture>

It trained on boards from 5×5 to 14×14 and nothing bigger. Tested on sizes it had **never seen**, and with the same 3 lives as in the real game, it won 99.8% of the 15×15 boards, 99% of the 16×16, 98% of the 18×18 and 96% of the 20×20. The chart is stricter: it only counts puzzles solved without a single mistake. The [full table](models/README.md) has both.

## How it was trained

The network is one big sum with **222,273 adjustable numbers, the weights**. Every connection between two neurons has one: positive pulls in favour, negative pulls against, and the bigger it is, the more it counts. They start out random, and the network plays by luck. **Learning means changing the weights.** Each round goes like this:

1. It plays 512 puzzles to the end. To every try, the game only answers right or wrong.
2. Once a puzzle is solved it knows where the cats were, because it found them.
3. It compares what it thought with what happened, and works out which way each weight should have been. This is called *backpropagation*.
4. It nudges every weight a little in that direction, and plays again.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/learning-dark.svg">
  <img src="docs/learning-light.svg" alt="The network stops breaking the rules long before it starts winning big boards">
</picture>

Here is one puzzle it had never seen, as the network saw it at three moments. The bigger the dot, the more certain it is:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/seeing-dark.svg">
  <img src="docs/seeing-light.svg" alt="The same puzzle seen by the network before training, after a few games and at the end">
</picture>

## How it studies the levels it plays

Winning a level is only half of the work. While you watch the next one, the network is studying the last one in the background:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/studying-dark.svg">
  <img src="docs/studying-light.svg" alt="Six steps in a circle: a solved level, seen from every side, mixed with practice, a student learns from it, an exam decides, and it looks for its own mistakes">
</picture>

1. **It starts from a level it has just solved.** Now it knows where every cat goes, so it can compare that with what it thought at first. Levels you solve by hand count too.
2. **It looks at it from every side.** The level is turned and mirrored in 8 ways, with some of the cats already placed. That way it learns the reasoning, not the picture.
3. **It mixes it with practice.** Only 15% of each step comes from the new level. Another 15% comes from levels it studied before, and 70% from brand-new puzzles, so that it does not forget the rest.
4. **A student learns, and the network that plays follows it.** The student is a copy that changes its weights 12 times per level, or 24 if the level was hard. After each change, the network that plays moves 1% closer to it. It is slower, but much steadier.
5. **It takes an exam.** Always the same 450 puzzles, to be solved without a single mistake. If it gets over 5 fewer right than the original network, everything it learned from that level is thrown away.
6. **It looks for its own mistakes.** It plays batches of 96 new puzzles, and the ones it gets wrong go back to step 1. This goes on for about 20 seconds after each level.

Why bother with the mistakes? Because they are what it learns the most from:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/mistakes-dark.svg">
  <img src="docs/mistakes-light.svg" alt="After studying its own mistakes the network solves more hard puzzles than after studying ordinary ones">
</picture>

Don't expect a jump after every level. It already solves nearly everything, so what is left to learn comes little by little. What it learns stays on your Mac, and the network in this repository does not change. The code is in [`learner.py`](neural_network/learner.py).

## The two helper networks

Between levels the game shows gifts, prizes, rankings and ads. Two smaller networks find the way through:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/others-dark.svg">
  <img src="docs/others-light.svg" alt="The second network tells the buttons that move the game on from the others, and the third finds the X of an ad and leaves everything else alone">
</picture>

- **Buttons.** It looks at the whole button, in Portuguese or English, and the app only presses it when the network is at least 90% certain.
- **Ads.** Ads all look different, but they are closed the same way: with a small X, or a skip symbol, in a top corner. The network goes over those corners with a little window, and the app only taps after seeing the X twice in the same place. When an ad has a small "Close" button instead, it is the button network that reads it. If the skip symbol has text beside it ("Open store"), it waits for the X instead, because that button does both things.

On 411 real screenshots, the ad network found the way out in all 32 that had one, and nothing in the others. In the real game it has closed four different kinds of ad by itself so far. A new one may still surprise it: then tap once where it's needed, and it learns.

## Train it yourself

You need a Mac with Apple silicon, Xcode (the puzzle maker is written in Swift) and Python 3.10 or later.

```bash
git clone https://github.com/AfonsoMartins26/meowdoku-ai.git
cd meowdoku-ai
python3 -m venv .venv
.venv/bin/pip install -r neural_network/requirements.txt
```

### A quick try, in two minutes

This trains a new network from zero, on small boards only:

```bash
neural_network/make_puzzles.sh quick
.venv/bin/python neural_network/train.py --data data/quick --output runs/quick \
    --sizes 5 6 7 8 --test-sizes 9 10 --games 20000
.venv/bin/python neural_network/evaluate.py runs/quick/final.safetensors --data data/quick
```

You can watch it learn. In each line, `5:100/98` means that it won 100% of the 5×5 puzzles, and 98% without a single mistake. On an M5 Pro, 95 seconds were enough to win 97% of the 10×10 boards, a size it had not trained on.

### The full training

```bash
# 1. The puzzles: about 15 minutes
neural_network/make_puzzles.sh

# 2. The network that plays: 22 minutes
.venv/bin/python neural_network/train.py --games 300000
.venv/bin/python neural_network/evaluate.py runs/latest/final.safetensors

# 3. The two helper networks: a few minutes each
.venv/bin/python neural_network/button_network.py
.venv/bin/python neural_network/close_network.py
```

The times are from an M5 Pro. The helper networks are written straight to `models/`. These are the options of `train.py` most worth playing with:

| Option | What it changes | Normally |
|---|---|---|
| `--games` | how many games it plays | 300,000 |
| `--sizes` | the boards it trains on | 5 to 14 |
| `--hidden` and `--blocks` | how wide and how deep the network is | 64 and 6 |
| `--curiosity` | how much it tries things other than its favourite cell | 0.5 |
| `--output` | where the network is written | `runs/latest` |

### Use a network from Python

```python
import sys
sys.path.insert(0, "neural_network")
import numpy as np
from game import read_puzzles, scorer
from network import load
from player import solve

size = 10
network, games = load("models/board_network.safetensors")
regions, cats = read_puzzles("data/quick/test_10.bin", size)

# one puzzle is a list with the colour of each cell, as a number: you can write your own
answer = solve(scorer(network), regions[0], size, np.random.default_rng())
for row in range(size):
    cells = range(row * size, (row + 1) * size)
    print(" ".join("🐱" if cell in answer["cells"] else "··" for cell in cells))
```

### Put your network in the app

```bash
cp runs/latest/final.safetensors models/board_network.safetensors
rm -f ~/Library/Application\ Support/Meowdoku\ AI/board_network.safetensors
app/build.sh
```

The second line forgets what the old network had learned on your Mac, or the app would keep using it. The last one writes `app/Meowdoku AI.app`, and also needs [uv](https://docs.astral.sh/uv), to put a small Python inside the app.

### Check that everything works

```bash
.venv/bin/python -m unittest discover neural_network/tests
swift test --package-path app
```

## Project layout

```text
neural_network/             The neural networks, all in Python
├── network.py              ★ The network that plays: start here
├── train.py                Learning by playing against the game
├── game.py                 The game as the network sees it: try, right or wrong
├── player.py               How the network plays a whole board in its head
├── learner.py              How it keeps learning from real levels and from its mistakes
├── button_network.py       The second network, for the buttons between levels
├── close_network.py        The third network, which finds the X of an ad
├── brain.py                The three networks at work inside the app, answering its questions
├── evaluate.py             Tests a network on every board size
├── make_puzzles.sh         Writes the training and test puzzles
└── tests/

models/                     The trained networks, ready to use

app/                        The Mac app, in Swift: eyes and hands, it asks brain.py what to do
├── Sources/MeowdokuCore/   Reading the screen, and making puzzles with a single solution
├── Sources/MeowdokuAI/     The window, the permissions, the taps and the panel
├── Sources/PuzzleGenerator/    The command line tool behind make_puzzles.sh
├── Tests/
└── build.sh                Builds Meowdoku AI.app

docs/                       The pictures on this page, drawn by docs/charts.py
```

## Good to know

- "Any size" means the network accepts any board. The bigger the board, the harder it gets, and beyond 20×20 it has not been tested. The app can read boards of up to 32×32.
- Gift screens were tested in a simulator, not yet in the real game. If it gets stuck on one, tap once and it learns.
- The game has rankings with other people. Play fair, and check whether its terms allow automatic help.
- This is a personal project to learn from. It is not official and has nothing to do with Oakever Games, the makers of Meowdoku.
