# Trained networks

The `.safetensors` files use the [safetensors](https://github.com/huggingface/safetensors) format: a short text header that says what is inside, followed by the numbers. Load them with [MLX](https://github.com/ml-explore/mlx), as below.

| File | What it is | Weights |
|---|---|---:|
| `board_network.safetensors` | The network that plays Meowdoku, after 300,000 games | 222,273 |
| `button_network.safetensors` | The network that recognises the buttons between levels | 136,050 |
| `close_network.safetensors` | The network that finds the X, or the skip symbol, of an ad | 88,551 |
| `training_history.json` | How the first one improved: results at every board size as it played more games | |

## How good is `board_network`?

Puzzles it had never seen, always choosing its best cell. "Won" allows up to 2 mistakes, like the 3 lives of the real game.

| Board | Trained on it? | Won | Not a single mistake |
|---|---|---:|---:|
| 5×5 | yes | 100% | 99.7% |
| 6×6 | yes | 100% | 99.6% |
| 7×7 | yes | 100% | 99.2% |
| 8×8 | yes | 100% | 98.6% |
| 9×9 | yes | 100% | 98.3% |
| 10×10 | yes | 100% | 97.1% |
| 11×11 | yes | 100% | 97.5% |
| 12×12 | yes | 100% | 96.1% |
| 13×13 | yes | 99.9% | 93.7% |
| 14×14 | yes | 99.9% | 92.5% |
| 15×15 | **never** | 99.8% | 90% |
| 16×16 | **never** | 99% | 84.8% |
| 18×18 | **never** | 98% | 78.7% |
| 20×20 | **never** | 96% | 67% |

## Looking inside

```python
import mlx.core as mx

weights, info = mx.load("models/board_network.safetensors", return_metadata=True)
print(info)                                    # {'games': ..., 'hidden': '64', 'blocks': '6'}
for name, value in weights.items():
    print(name, value.shape)                   # embed.weight (64, 3), blocks.0.mix.weight (64, 512), ...
```

Each `blocks.N` is one step of reasoning: `mix` combines the eight views of a cell and `revise` updates what the cell knows. The code is in [`neural_network/network.py`](../neural_network/network.py).
