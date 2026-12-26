# PyTorch Learning Lab

A small PyTorch project for learning the full workflow end to end: data, model, training loop and evaluation.

It trains a tiny multi-layer perceptron (354 parameters) to decide whether a 2-D point falls inside or outside a circle. A straight line can't separate the two classes, so the problem shows why hidden layers and activations matter.

The code is written to be read. Comments track tensor shapes and explain why each step is there, and common beginner mistakes are tagged `# PITFALL:` where they tend to happen.

## Setup

You need Python 3.9 or later and PyTorch. The data is generated in code, so there is nothing to download, and a GPU is used only if one is available.

```bash
git clone https://github.com/perpetualxbeta-ai/pytorch-learning-lab.git
cd pytorch-learning-lab
pip install torch
```

## Usage

Train the model, then evaluate it:

```bash
python train.py
python evaluate.py
```

`train.py` prints the loss and accuracy for each epoch and saves a checkpoint to `checkpoints/tiny_mlp.pt`. `evaluate.py` loads that checkpoint and reports accuracy, a confusion matrix and five sample predictions on fresh test data.

### Training options

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | `20` | Passes over the training data |
| `--lr` | `1e-2` | Learning rate for Adam |
| `--batch-size` | `64` | Samples per training step |
| `--hidden` | `16` | Units in each hidden layer |
| `--noise` | `0.0` | Fraction of training and validation labels to flip |
| `--seed` | `0` | Seed for the data, shuffling and initial weights |
| `--out` | `checkpoints/tiny_mlp.pt` | Where to save the checkpoint |

### Evaluation options

| Option | Default | Meaning |
|---|---|---|
| `--checkpoint` | `checkpoints/tiny_mlp.pt` | Checkpoint to load |
| `--n-test` | `1000` | Number of test points |
| `--seed` | `123` | Seed for the test data; keep it different from the training and validation seeds |

The validation set uses the training seed plus one. Test labels are never noisy, even if the model was trained with `--noise`.

## Where to start reading

Read the files in this order:

1. `dataset.py` generates the points and labels, and wraps them in a `Dataset` and `DataLoader`s.
2. `model.py` defines `TinyMLP`, with two hidden layers and ReLU.
3. `train.py` runs the training loop, with each step lettered and explained.
4. `evaluate.py` rebuilds the model from a checkpoint and measures it.

The first two also run on their own as quick checks. `python dataset.py` prints shapes and class balance, and `python model.py` prints the layers and parameter count.

To list every flagged beginner mistake:

```bash
grep -n "PITFALL" *.py
```

`SPEC.md` covers the design decisions in more depth.

## Experiments to try

- **Remove both `ReLU`s in `model.py`.** The layers collapse into a single linear map, which can't draw a circle.
- **Comment out `optimizer.zero_grad()` in `train.py`.** Gradients accumulate across steps; watch what happens to the loss.
- **Swap Adam for SGD.** Compare how quickly each one converges.
- **Look for overfitting.** Run `python train.py --noise 0.2 --hidden 128 --epochs 200` and compare training accuracy with validation accuracy.
- **Plot the decision boundary.** Install matplotlib and see what the network learned.
