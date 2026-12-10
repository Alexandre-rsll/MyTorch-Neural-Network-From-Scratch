# MyTorch

A neural network library written from scratch in C++20, with no machine learning framework. It is trained to read chess positions in FEN notation and detect check and checkmate, and reaches **96.1% accuracy** on 50,000 positions it has never seen.

![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C)
![No ML framework](https://img.shields.io/badge/ML%20framework-none-lightgrey)
![Accuracy](https://img.shields.io/badge/test%20accuracy-96.1%25-brightgreen)

## The problem

Deep learning frameworks hide the parts that matter: how gradients flow, why a network overfits, what an optimizer really does. The goal of this project was to build all of it by hand (layers, backpropagation, loss, optimizers, training loop, model file format) and to prove it works on a real classification task.

The task: given a chess position, predict its state among 6 classes.

| Label | Meaning |
|---|---|
| `Nothing` | no check |
| `Check White` / `Check Black` | White / Black gives check |
| `Checkmate White` / `Checkmate Black` | White / Black wins by checkmate |
| `Stalemate` | draw by stalemate |

No chess rule is coded. The network learns everything from 723,000 labeled positions.

## Features

- **Full neural network stack in C++**: dense layers, ReLU / Leaky ReLU / tanh / sigmoid, softmax + cross-entropy, backpropagation checked numerically (gradient check error around 1e-10).
- **Three optimizers**: SGD, Momentum and Adam, with decoupled weight decay (AdamW).
- **Regularization**: dropout, L2, weight decay, early stopping that restores the best epoch, data augmentation by board symmetries.
- **Two input encodings**: one-hot (781 inputs) and a king-relative encoding (6,181 inputs) that makes check patterns position-independent.
- **Sparse first layer**: only non-zero inputs are multiplied, since a position activates about 100 of 6,181 inputs.
- **Reproducible training**: the same config and seed give a bit-identical network.
- **Config-driven**: every hyperparameter lives in a `.conf` file, validated with clear error messages.
- **Custom `.nn` format**: text header with the full config, followed by binary weights, with integrity checks on load.
- **Benchmarks**: 28 runs compared in a Jupyter notebook, plus a genetic hyperparameter search and a multithreaded build (bonus).

## Architecture

```mermaid
flowchart LR
    F[FEN file] --> P[Parser + validation]
    P --> E[Encoder: one-hot or king-relative]
    E --> A[Augmentation: color flip, mirror]
    A --> B[Mini-batches]
    B --> N[Network: Dense, activations, dropout]
    N --> L[Softmax + cross-entropy]
    L -->|gradients| O[Optimizer: SGD, Momentum, Adam]
    O --> N
    N --> S[.nn file]
```

The code has three modules:

- `parsing/`: command-line arguments, FEN, dataset, labels and config files. Every error is reported with its line number, and the program exits with code 84.
- `nn/`: the generic neural network library (`Tensor`, `Dense`, `Activations`, `Dropout`, `SoftmaxCrossEntropy`, optimizers, `Network`, `Trainer`, `EarlyStopping`, `NetworkIO`). It knows nothing about chess.
- `analyzer/`: the `--train` and `--predict` modes that connect chess data to the network.

**Technical choices**

- **Eigen for matrix products only.** The single dependency (headers only, in `lib/eigen/`) is used for matrix multiplication inside `Tensor`. Everything else is written in the project.
- **King-relative encoding.** A check is a piece at a given offset from the king. With one-hot input, the network has to learn this pattern for each of the 64 king squares. With king-relative input, "rook 3 squares above the king" is a single input neuron wherever the king is. This change alone added 14 points of accuracy.
- **On-the-fly encoding.** 2.4 million augmented positions in king-relative encoding would take about 60 GB. Positions are kept parsed and each batch is encoded when used.
- **Compiler-level optimization.** `-fno-math-errno` lets GCC vectorize the Adam update loop, which went from 9.6 ms to 2.7 ms per batch.

## Tech stack

| Component | Technology | Role |
|---|---|---|
| Language | C++20, g++ | Library and binaries |
| Linear algebra | Eigen (headers only) | Matrix products |
| Build | Make | `my_torch_analyzer` and `my_torch_generator` |
| Concurrency (bonus) | `std::thread` pool | Parallel matrix products and Adam updates |
| Analysis | Jupyter, pandas, matplotlib | Benchmarks, figures, genetic search |

## Installation

Requirements: `g++` with C++20 support and `make`.

```bash
git clone <repo-url> mytorch && cd mytorch
make                       # builds my_torch_analyzer and my_torch_generator
```

Other targets: `make re` (rebuild), `make clean` (remove objects), `make fclean` (remove objects and binaries). To train faster on your own CPU, build with `make re ARCH=-march=native`. The `.nn` files it produces stay portable.

## Usage

### Quick start with the pretrained network

The repository ships a trained network, `my_torch_network.nn`. Write one FEN per line in a file and run:

```bash
./my_torch_analyzer --predict my_torch_network.nn boards.txt
```

```
$ cat boards.txt
rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 2
rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3
$ ./my_torch_analyzer --predict my_torch_network.nn boards.txt
Nothing
Checkmate Black
```

### Commands

| Command | Description |
|---|---|
| `./my_torch_generator CONFIG N [CONFIG N ...]` | Create N untrained networks per config, named `<config>_<i>.nn` |
| `./my_torch_analyzer --train LOADFILE CHESSFILE` | Train the network on a labeled file (FEN + label per line) and overwrite it |
| `./my_torch_analyzer --train --save OUT.nn LOADFILE CHESSFILE` | Train and save to another file |
| `./my_torch_analyzer --predict LOADFILE CHESSFILE` | Print one prediction per position, in order |

Train a network from scratch:

```bash
./my_torch_generator configs/basic_network.conf 1
./my_torch_analyzer --train --save trained.nn basic_network_1.nn train.txt
./my_torch_analyzer --predict trained.nn boards.txt
```

Each epoch is logged during training:

```
training on 480000 positions (120000 from the file), validating on 30000
epoch 1/10 - lr 0.001000 - loss 0.8342 - val_loss 0.7548 - val_acc 0.6675 - 9.1s
...
network saved in 'trained.nn'
```

## Configuration

A network is described by a `key = value` file. Only `layers` is required. Main keys:

| Key | Default | Values |
|---|---|---|
| `layers` | required | e.g. `781,256,128,6` (one-hot) or `6181,1024,128,6` (king-relative) |
| `encoding` | `onehot` | `onehot`, `king_relative` |
| `hidden_activation` | `relu` | `relu`, `leaky_relu`, `tanh`, `sigmoid` |
| `weight_init` | `he` | `he`, `xavier`, `lecun` |
| `optimizer` | `sgd` | `sgd`, `momentum`, `adam` |
| `learning_rate`, `lr_decay` | `0.01`, `1` | learning rate and its decay per epoch |
| `batch_size`, `epochs`, `patience` | `64`, `20`, `5` | mini-batch size, max epochs, early stopping |
| `dropout`, `l2`, `weight_decay` | `0` | regularization |
| `augment` | `none` | `color_flip`, `mirror_files` |
| `seed` | random | makes training fully reproducible |

Examples: [`configs/basic_network.conf`](configs/basic_network.conf) and the final network, [`configs/final_network.conf`](configs/final_network.conf). Every key is documented in the [full report](docs/report-fr.md#fichier-de-configuration).

## Results

The data (723,019 positions) was deduplicated, shuffled with a fixed seed and split into a 50,000-position test set never used for training, a 150,000-position benchmark set and a final training set.

**Hyperparameter search.** 28 runs, changing one parameter at a time from a baseline, then combining the best settings:

| Run | Test accuracy | Macro-F1 |
|---|---|---|
| Baseline (one-hot, 781-256-128-6, Adam) | 70.7% | 0.683 |
| Best single hyperparameter (tanh) | 72.7% | 0.705 |
| + board symmetries | 81.4% | 0.794 |
| King-relative encoding | 84.6% | 0.817 |
| King-relative + symmetries | 88.1% | 0.854 |

Tuning hyperparameters gained 2 points. Changing how the data is represented gained 17.

**Final network** (6181-1024-128-6, ReLU, Adam with weight decay, dropout 0.3, trained on 2.4 million augmented positions in 36 minutes on one CPU thread):

| Test set (50,000 positions) | Value |
|---|---|
| Accuracy | **96.1%** |
| Macro-F1 | 0.948 |

![Final network training curves](benchmarks/figures/final_network.png)

88% of the remaining errors confuse check and checkmate for the same side. There is no confusion between sides.

**Bonus.** A thread pool parallelizes matrix products and the Adam update while producing bit-identical networks (same SHA-256 as the single-threaded build), with a speedup of about 1.4x on 4 threads. A genetic algorithm (tournament selection, uniform crossover, mutation, elitism) also searched the hyperparameter space over 60 trainings.

## Reproduce the training

```bash
make ARCH=-march=native
python -m venv .venv && .venv/bin/pip install -r benchmarks/requirements.txt
# unzip the dataset into dataset/
.venv/bin/jupyter nbconvert --to notebook --execute --inplace benchmarks/benchmarks.ipynb
```

The notebook rebuilds the data splits, runs every benchmark that has no log yet, and trains `my_torch_network.nn` from `configs/final_network.conf`. The dataset is not included in the repository.

## Project structure

```
includes/, src/
├── parsing/          # arguments, FEN, dataset, labels, config
├── nn/               # neural network library (no chess logic)
├── analyzer/         # --train and --predict modes
└── generator/        # my_torch_generator
lib/eigen/            # matrix products (headers only)
configs/              # network configurations
benchmarks/           # notebook, tested configs, logs, figures
bonus/                # multithreaded build and genetic search
my_torch_network.nn   # pretrained network (52 MB)
docs/report-fr.md     # full report in French
```

## Known limitations

- Telling check from checkmate is the hardest part: it depends on whether the king can escape, block or capture, which a feed-forward network has to infer from the whole board.
- `Stalemate` is never predicted, because the training dataset contains none.
- Benchmarks use a single seed per run, so differences under about 0.5 point are not significant.
- Training runs on CPU only.

## Documentation

The [full report](docs/report-fr.md) (in French) covers every design decision, the `.nn` format, all 28 benchmark runs with their learning curves, and the analysis of the final network.

## My role

Built in 3 weeks at Epitech (module G-CNA-501). I worked across the entire codebase and master every technical part of the project:

- **Neural network internals**: forward and backward passes, softmax + cross-entropy gradient, weight initialization, numerical gradient checking.
- **Optimization**: SGD, Momentum, Adam and AdamW, learning rate decay, mini-batch training, early stopping.
- **Generalization**: dropout, L2, weight decay, data augmentation, train / validation / test methodology.
- **Feature engineering**: one-hot and king-relative encodings of chess positions, sparse first layer.
- **Performance**: vectorization, sparse computation, a deterministic thread pool.
- **Experimentation**: 28-run benchmark, genetic hyperparameter search, result analysis in Jupyter.
- **Software design**: modular C++20 code, strict parsing and error handling, a custom binary model format.

### Team

| [<img src="https://github.com/Manmohit509.png?size=85" width=85><br><sub>Manmohit Singh Lal</sub>](https://github.com/Manmohit509) | [<img src="https://github.com/AlexandreRsll.png?size=85" width=85><br><sub>Alexandre Rousselle</sub>](https://github.com/AlexandreRsll) |
| :---: | :---: |
