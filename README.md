[Gomoku-ai_README.md](https://github.com/user-attachments/files/37013915/Gomoku-ai_README.md)
# Gomoku AI

A Python-based Gomoku AI engine that combines **Minimax search, Alpha-Beta pruning, iterative deepening, and heuristic board evaluation** to select moves under a limited search budget.

The project uses classical adversarial search rather than deep learning or training data. It communicates with an external game controller through standard input and output.

## Features

- Automatically evaluates the board and selects a move.
- Prioritizes immediate winning moves and blocks immediate threats.
- Evaluates contiguous stone patterns in horizontal, vertical, and both diagonal directions.
- Reduces unnecessary search branches through Alpha-Beta pruning.
- Uses iterative deepening and retains a previously selected move if the search times out.
- Reduces repeated computation through Zobrist hashing, a transposition table, and an evaluation cache.
- Provides configurable search depth, candidate move count, neighborhood radius, and time budget.

## Core Algorithms

### 1. Minimax and Alpha-Beta Pruning

Gomoku is modeled as a two-player adversarial game. The AI maximizes its evaluation score on its own turn and simulates the opponent minimizing that score on the opposing turn.

Alpha-Beta pruning skips branches that cannot improve the current search result, reducing the number of positions evaluated.

### 2. Iterative Deepening

The engine starts at depth 1 and progressively increases the search depth up to the configured limit (4 by default). After each completed search, it retains the best move found so far. If the time budget expires, it returns the retained move.

### 3. Heuristic Board Evaluation

The evaluation function analyzes contiguous stones and the number of open ends in four directions. The following table shows selected pattern weights used by the implementation.

| Pattern | Score |
| --- | ---: |
| Five or more consecutive stones | 10,000,000 |
| Open four (two open ends) | 1,000,000 |
| Half-open four (one open end) | 100,000 |
| Open three (two open ends) | 10,000 |
| Half-open three (one open end) | 1,000 |
| Open two (two open ends) | 300 |
| Half-open two (one open end) | 50 |

The board evaluation subtracts 1.4 times the opponent's pattern score from the AI's own pattern score, placing additional emphasis on defensive threats. Confirmed winning and losing moves receive separate terminal scores during the search.

### 4. Candidate Generation and Move Ordering

- Selects the center square on an empty board.
- Generates candidate moves near existing stones and filters out illegal moves.
- Ranks moves using immediate wins, defensive threats, local patterns, nearby stones, and distance from the center.
- Reduces the candidate count and neighborhood radius at deeper search levels to control the size of the search tree.
- Prioritizes promising moves stored in the transposition table and retains selected urgent tactical moves beyond the nominal candidate limit.

### 5. Zobrist Hashing and Caching

- **Zobrist Hashing:** Represents board positions using 64-bit hash values, updated incrementally with XOR operations as moves are simulated.
- **Transposition Table:** Stores search depth, evaluation score, score bounds, and the best move to reuse previously searched positions.
- **Evaluation Cache:** Stores evaluation results for a board position and player, reducing repeated pattern analysis.

## System Workflow

```mermaid
flowchart TD
    A[Receive board state and AI color] --> B{Immediate winning move?}
    B -->|Yes| C[Select winning move]
    B -->|No| D{Immediate opponent threat?}
    D -->|Block available| E[Block the threat]
    D -->|Otherwise| F[Generate and order candidate moves]
    F --> G[Iterative deepening and Alpha-Beta search]
    G --> H[Pattern evaluation and caching]
    H --> I{Time or depth limit reached?}
    I -->|No| G
    I -->|Yes| J[Return retained best move]
    C --> K[Output move coordinates]
    E --> K
    J --> K
```

On an empty board, the engine directly selects the center square.

## Requirements

- Python 3
- Python standard library: `sys`, `time`, `argparse`, `pathlib`
- Shared board module: `common.py`

## Getting Started

```bash
git clone https://github.com/WayneKu78945/Gomoku-ai.git
cd Gomoku-ai
```

> **Note:** The current repository contains the AI engine but does not include the required `common.py` module. Before running the engine, place the compatible module from the original game environment in the same directory. It provides shared board constants, move legality checks, win detection, and related utilities.

Once the required module is available, launch the engine using:

```bash
python hw1_11220312.py --depth 4 --max-candidates 14 --neighbor-radius 2 --time-limit 4.85
```

### Configuration

| Argument | Default | Description |
| --- | ---: | --- |
| `--depth` | 4 | Maximum iterative search depth |
| `--max-candidates` | 14 | Nominal root candidate move cap |
| `--neighbor-radius` | 2 | Candidate generation radius around existing stones |
| `--time-limit` | 4.85 | Search-stage time budget in seconds |

### Game Controller Interface

This project is an AI engine rather than a standalone graphical game. It receives commands through standard input and outputs move coordinates through standard output.

| Command | Description |
| --- | --- |
| `START <size> BLACK` or `START <size> WHITE` | Initialize the board size and AI color |
| `TURN` | Receive the following board state and calculate the next move |
| `BOARD` / `END_BOARD` | Delimit the board state, consisting of a size-by-size integer matrix |
| `MOVE <x> <y>` | Move coordinates produced by the engine |
| `END` | Terminate the engine |

Cell values and move legality rules depend on the `common.py` module.

## Project Structure

```text
Gomoku-ai/
└── hw1_11220312.py    # AI search, evaluation, and game controller interface
```

## Limitations

- Heuristic evaluation, candidate filtering, and limited-depth search do not guarantee globally optimal play.
- The time budget primarily applies to the search stage; initial tactical analysis and candidate generation introduce additional overhead.
- The shared board module is missing from the current public repository and must be supplied before the engine can be run independently.

## Technical Focus

This project explores classical artificial intelligence, adversarial search, data structures, heuristic evaluation, and performance optimization. It demonstrates the implementation of a decision-making engine that balances tactical offense, defense, and computational efficiency.
