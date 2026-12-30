# Chess-RL: AI Chess Engine Using Reinforcement Learning

<div align="center">
  <img src="chess_rl.gif" alt="Chess-RL Demo" />
</div>

Chess-RL is a learning project that implements a C++ chess engine and a PyTorch policy/value network with a self-play training loop, in the spirit of AlphaZero. It is not a demonstrated strong chess player: no trained checkpoint, training log, game result or evaluation benchmark is committed, so the project makes no claim about playing strength. The engine, model and training pipeline are implemented and unit-tested.

---

## Project Overview

This project integrates a C++ chess engine with a PyTorch neural network and a self-play training loop. The training code is here; whether it improves over an untrained network has not been measured in this repository.

---

## Key Components

### 1. C++ Chess Engine

The foundational engine providing fast move generation and comprehensive game state management:

* `board.cpp/h`: Bitboard-based board representation, handling piece positions, castling rights, en passant squares, and move counters.
* `movegen.cpp/h`: Fast generation of legal chess moves using efficient bitwise operations.
* `attack_tables.cpp/h`: Precomputed attack patterns stored in lookup tables, enhancing engine performance.
* `bindings.cpp`: Python bindings via pybind11 for seamless integration between the C++ engine and Python scripts.

### 2. Neural Network

A PyTorch-based network that assesses board states and selects moves:

* `model.py`: Defines the neural network with:
  * Convolutional layers for evaluating board states.
  * Policy head for generating move probabilities.
  * Value head for assessing position strength.
  * Comprehensive 18-channel board encoding for detailed position analysis.

### 3. Training Pipeline

A reinforcement learning setup that enables continuous improvement:

* `selfplay.py`: Automatically generates training data through AI self-play games.
* `train.py`: Updates neural network parameters based on self-play game outcomes.
* `python_chess.py`: Pure Python implementation for debugging and validating move generation and game logic.

### 4. Visualization and Interface

Interactive tools for understanding and observing AI decision-making:

The image below shows debug logging from the C++ engine, demonstrating how illegal king moves are identified and filtered out during move generation. It shows the engine rejecting moves that would place the king in check, ensuring only legal moves are passed to the neural network.

<div align="center">
  <img src="Terminal.png" alt="Chess-RL Terminal Debug" width="420"/>
</div>

* `pygame_gui.py`: Visual interface built with PyGame displaying the chessboard, piece moves, and highlighting the neural network's move probabilities in real-time.

---

## Technical Implementation Details

### Board Representation

The board state is encoded into 18 distinct channels:

* **12 channels**: Piece positions (6 types × 2 colors)
* **1 channel**: Side to move
* **4 channels**: Castling rights
* **1 channel**: En passant opportunities

### Training Methodology

* **Self-Play**: AI plays games against itself, generating comprehensive training datasets.
* **Training**: Neural network parameters updated using results of self-play games.
* **Evaluation**: Not automated yet; there is no script that plays new models against previous versions.
* **Iteration**: Continuous process iteratively enhancing the AI's playing strength.

### Move Generation

Highly optimized move generation utilizing bitboard techniques, providing comprehensive legality checks including:

* Checks and evasions
* Pin detection
* Special moves: castling, en passant captures, and promotions

---

## Getting Started

### Prerequisites

* C++17 compiler (GCC, Clang, or MSVC)
* CMake 3.14+
* Python 3.8+

### Installation

```bash
git clone https://github.com/imjbassi/chess-reinforcement-learning.git
cd chess-reinforcement-learning
pip install -r requirements.txt
```

### Building the C++ Engine

Compile the C++ chess engine with Python bindings (works on Linux, macOS, and Windows):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
cmake --build build --parallel
```

The compiled `chessengine` module lands in `build/`. Add it to `PYTHONPATH` (or run
from the `build/` directory) so the Python code can import it. The C++ engine is
used by the PyGame visualization and the tests; self-play training (`selfplay.py`)
always uses the pure-Python chess implementation in `python/train/python_chess.py`,
whether or not the C++ engine is built.

### Usage

Generate self-play games:

```bash
python python/train/selfplay.py
```

Train the neural network on the generated data:

```bash
python python/train/train.py
```

Run the PyGame visualization:

```bash
python python/gui/pygame_gui.py
```

Render a self-play game as a video (glowing policy arrows, value-head
evaluation gauge, and candidate-move probabilities for every position):

```bash
pip install pillow imageio-ffmpeg
python python/viz/render_video.py --out selfplay.mp4 --model model_latest.pt
```

### Running the Tests

Move generation for both engines is validated against standard
[perft](https://www.chessprogramming.org/Perft_Results) node counts (including the
Kiwipete stress position) and cross-checked against the `python-chess` library:

```bash
pip install pytest chess
python -m pytest tests/ -v
```

---

## Development Status

The C++ engine (perft-tested), Python engine, model, self-play data writers and training loop are implemented. **Reinforcement-learning effectiveness is not established:** there is no trained model, no loss/game log and no evaluation script committed, and the README's earlier wording claiming otherwise has been removed. Known limitations in the current code:

- The 4096-action policy does not distinguish underpromotions; promotion moves are represented as queen promotions.
- When the policy has no legal move among sampled candidates, self-play falls back to a uniform random move but stores it as a one-hot policy target.
- Exceptions inside a self-play game are caught and the run continues, so a nominal game count can include failed games.
- Loading `model_latest.pt` from the old pickled format with `weights_only=True` is intentionally rejected; retrain or re-save checkpoints in the safe tensor format.
- `python/train/train.py --resume` warm-starts model weights but starts a fresh epoch/best-loss schedule.

The hybrid C++/Python structure is useful for learning and visualization; treat it as a working prototype, not evidence of learned chess skill.

---

## Contributions

Contributions, feature requests, and bug reports are welcome. Please open an issue or submit a pull request.

---

## License

The code is licensed under the MIT License - see the [LICENSE](LICENSE) file. Documentation, diagrams and images (including the GIF and terminal screenshot) are licensed under Creative Commons Attribution 4.0 International, see [LICENSE-CC-BY-4.0](LICENSE-CC-BY-4.0). Copyright (c) 2026 Jaiveer Bassi.

---

## Acknowledgments

This project was inspired by DeepMind's AlphaZero and the broader research in game-playing AI through reinforcement learning.

---

## Contact

For questions or feedback, please open an issue on the [GitHub repository](https://github.com/imjbassi/chess-reinforcement-learning).