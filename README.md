# Meowdoku AI

A neural network, built and trained from scratch, that teaches itself to play **Meowdoku**: the puzzle where every row, every column and every colour gets exactly one cat, and cats never touch.

Nobody told it the rules. It tries a cell, the game answers right or wrong, and it adjusts. After 300,000 games it solves practically every puzzle, **on boards of any size**, and there is a Mac app that lets it play the real game.

![The real game on the left and the app on the right, halfway through a level](docs/playing.png)

*The real game on the left, the app on the right. The faded cats are the ones it is about to place.*

- **It sees** the game window and reads the board, whatever its size.
- **It thinks:** the network gives every cell the probability of holding a cat.
- **It plays:** it places the cats and finds its own way to the next level, past gifts, rankings and ads.
- **It keeps learning** from every level it plays, and from its own mistakes.
- **It learns from you:** if it does not know a screen, tap once where it's needed and it remembers.

**No ready-made AI.** No pre-trained models, no APIs, no internet. Just three small neural networks written in Python, trained in this repository and running on your own computer.

[**Download the Mac app**](https://github.com/AfonsoMartins26/meowdoku-ai/releases/latest)

## The neural network

The whole network fits in one short Python file: [`neural_network/network.py`](neural_network/network.py). How it learns is in [`train.py`](neural_network/train.py), and how it plays a board is in [`player.py`](neural_network/player.py).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/network-dark.svg">
  <img src="docs/network-light.svg" alt="The board goes in, passes through identical blocks of neurons, and every cell gets a score">
</picture>

Only a few neurons are drawn, but the lines are real weights of the trained network.

1. **Input.** Each cell starts out knowing just one thing: whether it is free, holds a cat, or was a wrong guess.
2. **Blocks.** In every block, each cell gathers eight views of the board: itself, its row, its column, its colour, its neighbours, the whole board, and the part of its colour that lies in its own row and in its own column. Repeating this is what lets it chain ideas such as "the blue cat has to be in this row, so the green one can't be here".
3. **Output.** One score per cell, which becomes the probability of a cat being there.

### Why any size works

The network never knows *where* a cell is, only *what it shares* a row, a column, a colour or an edge with. Those relations are the same on a 5×5 and on a 20×20. On top of that, it never adds things up over a row or a colour, which would grow with the board: it looks at the average ("what is this row like?") and at the biggest value ("is there any cell like this here?").

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/sizes-dark.svg">
  <img src="docs/sizes-light.svg" alt="Puzzles solved without mistakes by board size, including sizes the network never trained on">
</picture>

It trained on boards from 5×5 to 14×14 and nothing bigger. Tested on sizes it had **never seen**, and with the same 3 lives as in the real game, it won 99.8% of the 15×15 boards, 99% of the 16×16, 98% of the 18×18 and 96% of the 20×20. The chart is stricter: it only counts puzzles solved without a single mistake. The [full table](models/README.md) has both.

> **What we did tell it:** which cells share a row, a column, a colour or an edge. That each of those groups holds only one cat, and that cats never touch, it found out by playing.

### What the weights are

The network is one big sum with **222,273 adjustable numbers, the weights**. Every connection between two neurons has one: positive pulls in favour, negative pulls against, and the bigger it is, the more it counts. They start out random, and the network plays by luck. **Learning means changing the weights.**

Each round of training goes like this:

1. It plays 512 puzzles to the end. To every try, the game only answers right or wrong.
2. Once a puzzle is solved it knows where the cats were, because it found them.
3. It compares what it thought with what happened, and works out which way each weight should have been (this is *backpropagation*).
4. It nudges every weight a little in that direction, and plays again.

## What it learned, and in what order

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/learning-dark.svg">
  <img src="docs/learning-light.svg" alt="The network stops breaking the rules long before it starts winning big boards">
</picture>

Measured on puzzles it had never seen. Here is one of them, as the network saw it at three moments (bigger dot = more certain):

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
2. **It looks at it from every side.** The level is turned and mirrored in 8 ways, with some of the cats already placed, as in the middle of a game. That way it learns the reasoning, not the picture.
3. **It mixes it with practice.** Only 15% of what it learns in each step comes from the new level. Another 15% comes from levels it studied before, and 70% from brand-new puzzles. Without them it would get good at the last level and forget the rest.
4. **A student learns, and the network that plays follows it.** The student is a copy that changes its weights 12 times per level, or 24 if the level was hard. After each change, the network that plays moves 1% closer to it. It is slower, but much steadier.
5. **It takes an exam.** Always the same 450 puzzles, and it has to solve them without a single mistake. If it gets over 5 fewer right than the original network, everything it learned from that level is thrown away.
6. **It looks for its own mistakes.** It plays batches of 96 new puzzles, and the ones it gets wrong go back to step 1. This goes on for about 20 seconds after each level.

Why bother with the mistakes? Because they are what it learns the most from:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/mistakes-dark.svg">
  <img src="docs/mistakes-light.svg" alt="After studying its own mistakes the network solves more hard puzzles than after studying ordinary ones">
</picture>

Don't expect a jump after every level: it already solves nearly everything, so what is left to learn comes little by little. What it learns stays on your Mac, in `~/Library/Application Support/Meowdoku AI`, and the network in this repository does not change. All of this is in [`learner.py`](neural_network/learner.py).

## The other two networks

### The second network: buttons

Between levels the game shows gifts, prizes and rankings. A second network looks at each button and decides whether it moves the game on ("Continue", "Collect", "Level 12") or is best left alone ("Watch ad", "Buy", "Install"). It was trained on 192,000 buttons drawn by a program, in Portuguese and English. In tests, when it is at least 90% certain, it finds 98.2% of the good buttons and falls for 0.2% of the bad ones.

### The third network: closing ads

Ads all look different, but they are closed the same way: with a small **X**, or a **skip** symbol, in a top corner. A third network goes over those two corners with a little window and says what is in each spot. The hard part is what it must *not* touch: the sound button (which has a tiny x of its own), arrows, countdowns, "Open website"... It was trained on 160,000 symbols drawn by a program, never on real ads. It waits for the X to appear and taps it only after seeing it twice in the same place.

On drawn corners it had never seen, it finds every way out (750 of 750), and in about 0.2% of the empty ones (6 of 2,500) it sees one that is not there. On 411 real screenshots it found the way out in all 32 that had one, and nothing in the others. Those came from only three different ads, so a new one may still surprise it. If the skip symbol has text beside it ("Open store"), it waits for the X instead, because that button does both things.

## Using the app

You need a Mac with Apple silicon, macOS 14 or later, and Meowdoku from the App Store.

1. Download the zip from [Releases](https://github.com/AfonsoMartins26/meowdoku-ai/releases/latest) and drag the app to Applications.
2. The app is not signed by Apple, so macOS blocks it the first time. If you trust the code, go to System Settings → Privacy & Security and choose **Open Anyway**. Or build it yourself with `app/build.sh`.
3. Press **Allow** on the two permissions it asks for: **Screen Recording**, to see the board, and **Accessibility**, to tap on it. It only looks at the Meowdoku window and only taps there. After installing a new version, press Allow again: macOS ties each permission to the exact version of an app.
4. Open a level and press **Play this level** or **Keep playing**.

What it learns is kept in `~/Library/Application Support/Meowdoku AI`.

## Training it yourself

You need a Mac with Apple silicon, Xcode and Python 3. 300,000 games took 22 minutes on an M5 Pro, plus about 10 minutes to make the puzzles.

```bash
python3 -m venv .venv && .venv/bin/pip install -r neural_network/requirements.txt
neural_network/make_puzzles.sh                                     # writes the puzzles to data/
.venv/bin/python neural_network/train.py --games 300000          # writes the network to runs/latest/
.venv/bin/python neural_network/evaluate.py runs/latest/final.safetensors
.venv/bin/python neural_network/button_network.py                  # the second network
.venv/bin/python neural_network/close_network.py                   # the third network
.venv/bin/python -m unittest discover neural_network/tests         # checks everything
```

To use your own network in the app, copy it to `models/board_network.safetensors` and run `app/build.sh` (it also needs [uv](https://docs.astral.sh/uv), to put a small Python inside the app).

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

app/                        The Mac app, in Swift: only eyes and hands, it asks brain.py everything
├── Sources/MeowdokuCore/   Reading the screen, and making puzzles with a single solution
├── Sources/MeowdokuAI/     The window, the permissions, the taps and the panel
├── Sources/PuzzleGenerator/    The command line tool behind make_puzzles.sh
├── Tests/                  swift test --package-path app
└── build.sh                Builds Meowdoku AI.app

docs/                       The pictures on this page, drawn by docs/charts.py
```

## Good to know

- "Any size" means the network accepts any board. The bigger the board, the harder it gets, and beyond 20×20 it has not been tested. The app can read boards of up to 32×32.
- Gift screens were tested in a simulator, not yet in the real game. If it gets stuck on one, tap once and it learns.
- The game has rankings with other people. Play fair, and check whether its terms allow automatic help.
- This is a personal project to learn from. It is not official and has nothing to do with Oakever Games, the makers of Meowdoku.
