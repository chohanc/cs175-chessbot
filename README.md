# cs175-chessbot
Run   
  
**pip install -r .\requirement.txt**  

**homebrew install stockfish** 
and  
**python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu**  
  
to install libraries

## KQ vs K mate-in-one experiment

Run from this directory on macOS with Python 3.12. The experiment uses one CPU
thread. The reference run used Python 3.12.0 on Apple silicon.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install chess==1.11.2 torch==2.8.0 numpy==2.2.5
.venv/bin/python mate_experiment.py --checkpoint mate_dqn.pt > rerun.json
diff -u mate_results.json rerun.json
.venv/bin/python mate_experiment.py --practice-positions 64 --checkpoint mate_dqn_64.pt > rerun_64.json
diff -u mate_results_64.json rerun_64.json
```

The script samples legal, White-to-move king-and-queen vs. king positions and
retains boards with at least one immediate mate. Split seed 175 fixes the first
eight distinct positions for practice and the next 32 for evaluation. The
64-position run adds the next 56 positions to the original eight. The model
and training seed controls the initial weights, exploration, replay sampling
and practice order. It defaults to 24.

Each run makes 2,400 training attempts in shuffled rounds. The eight-position
run visits each board 300 times. The 64-position run visits each board 37 times,
then samples 32 boards for one final attempt each. The existing DQN chooses a
legal move and receives the environment reward, +1 for checkmate and 0 for a
miss. Every attempt ends after that move. Training uses
the `alex` replay and optimizer defaults with epsilon decay set to 0.999 per
attempt. Evaluation calls `select_move(..., training=False)` once per board
before the first update and after the final update. Any legal checkmate counts.
The JSON records both selected moves in UCI notation for every FEN.

| Practice boards | Split | Before training | After 2,145 updates |
| ---: | --- | ---: | ---: |
| 8 | Practice | 1/8 (12.5%) | 8/8 (100%) |
| 8 | Held out | 3/32 (9.375%) | 2/32 (6.25%) |
| 64 | Practice | 3/64 (4.69%) | 51/64 (79.69%) |
| 64 | Held out | 3/32 (9.375%) | 4/32 (12.5%) |

The 64-position run solved two more held-out boards than the eight-position run
and one more than their shared starting model. Both runs used the same held-out
boards and a single initialization seed. See the per-position results for
[8 practice boards](mate_results.json) and [64 practice boards](mate_results_64.json).

### Five-seed follow-up

Each run starts from fresh weights and uses the same 64 practice boards,
2,400 attempts, 2,145 updates and 32 held-out boards. Seeds 0 through 4
vary the initial weights and training randomness. Evaluation is greedy both
before and after training.

```sh
results_dir=$(mktemp -d)
for seed in 0 1 2 3 4; do
    .venv/bin/python mate_experiment.py --practice-positions 64 --seed "$seed" > "$results_dir/seed-$seed.json"
done
```

| Seed | Practice before → after | Held out before → after | Held-out gain |
| ---: | ---: | ---: | ---: |
| 0 | 2/64 → 51/64 | 0/32 → 4/32 | +4 |
| 1 | 6/64 → 49/64 | 1/32 → 7/32 | +6 |
| 2 | 4/64 → 56/64 | 4/32 → 8/32 | +4 |
| 3 | 2/64 → 56/64 | 1/32 → 8/32 | +7 |
| 4 | 3/64 → 50/64 | 0/32 → 9/32 | +9 |

All five seeds improved on the held-out set. The mean solve rate rose from
3.75% to 22.5%, or from 1.2 to 7.2 solves per run. These runs measure
consistency across training seeds on one fixed set of mate-in-one boards.

### Loading a checkpoint

Run `python train.py` and enter the existing `.pt` filename when prompted.

Use the same model type and architecture that created the checkpoint.
For a CNN, `CNN_CHANNELS` and `CNN_BLOCKS` must match.
For example, a checkpoint created with 32 channels and 3 residual blocks
requires those same settings.

To continue the same experiment, also keep `LEARNING_RATE` and `BATCH_SIZE`
the same. The script uses the values currently set in `train.py`.

Training progress is saved back to the selected checkpoint file.

### Material-aware search pilot

Use the same CNN checkpoint for both variants. The material-aware version
adds 0.1 Q-value units per pawn of material advantage at each nonterminal
search leaf. The DQN-only version uses the network score alone. Both use
alpha-beta search with exploration off.

```sh
python material_search_experiment.py /path/to/cnn_c32_b3.pt \
    --depth 2 --max-plies 120 --material-weight 0.1 > material_search_rerun.json
```

Each version plays both colors from four fixed openings against an opponent
that picks the best immediate material balance, chooses immediate checkmates,
and breaks ties with a seed fixed for each opening and color. The experiment
reports capped games separately, records queen captures through ply 12, and
saves the move list for every game. A queen capture can be part of a trade.

The shared CNN checkpoint recorded 1,035 training games and 151,958 weight
updates. Both variants used those weights throughout evaluation.

| Depth | Leaf score | Wins | Draws | Losses | Capped | Early queen captures |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | DQN | 1 | 0 | 2 | 5 | 1 |
| 2 | DQN + material | 8 | 0 | 0 | 0 | 0 |
| 3 | DQN | 1 | 2 | 2 | 3 | 6 |
| 3 | DQN + material | 8 | 0 | 0 | 0 | 0 |

The material-aware batches took about 13 seconds at depth 2 and 129 seconds
at depth 3 on an M2 CPU. This pilot measured eight games per variant at each
depth against one weak opponent. The [depth-2 logs](material_search_depth2.json)
and [depth-3 logs](material_search_depth3.json) contain each game.

To evaluate the same variant against Stockfish using the regular evaluator:

```sh
python eval.py --checkpoint /path/to/cnn_c32_b3.pt --search-depth 3 \
    --material-weight 0.1 --games 5
```

### Paired depth-2 benchmarks

The head-to-head benchmark compares the trained CNN with three fresh CNNs
initialized with seeds 24, 25, and 26. The players share the architecture and
material weight of 0.1. Each seed plays ten openings twice, once with each
color. The Stockfish benchmark compares the trained CNN at material weights
0 and 0.1 over four openings with both colors. Stockfish uses one thread,
32 MB of hash, an Elo setting of 1320, and 0.1 seconds per move.

All games use depth 2 for the CNN players, automatic draw rules including
fivefold repetition, and a 120-ply cap. The reports include each game's moves,
outcome, final material balance, and any capture of the trained player's queen
through ply 12.

```sh
python search_benchmark.py /path/to/cnn_c32_b3.pt --workers 3 > trained_vs_fresh.json
python search_benchmark.py /path/to/cnn_c32_b3.pt --material-only \
    --workers 3 > trained_vs_material.json
python search_benchmark.py /path/to/cnn_c32_b3.pt --stockfish /path/to/stockfish \
    --workers 2 > search_vs_stockfish18.json
```

Against the three fresh CNNs, the trained CNN scored four wins, four losses,
and 46 draws. Six games reached the move cap. All four wins came against
seed 24. [Game logs](trained_vs_fresh.json)

Against Stockfish 18, the CNN alone lost all eight games. The version with
material scoring lost seven, and one game reached the move cap. Both versions
kept their queens through ply 12 in all eight games. [Game logs](search_vs_stockfish18.json)

The material-only matchup uses the same ten openings and both colors for
20 games. Both players use alpha-beta at depth 2 and the same material
weight of 0.1. The trained version adds the checkpoint's Q-value at each
search leaf. All 20 games ended in fivefold repetition. The trained bot
finished ahead on material in four games, even in nine, and behind in seven.
[Game logs](trained_vs_material.json)

### Quiescence search

At the end of the depth-2 search, this variant looks ahead up to two extra
plies for captures and promotions. When the side to move is in check, it
considers every legal escape. Both versions use the same CNN and material
weight of 0.1.

```sh
python quiescence_probe.py /path/to/cnn_c32_b3.pt /path/to/stockfish > quiescence_probe.json
python search_benchmark.py /path/to/cnn_c32_b3.pt --stockfish /path/to/stockfish \
    --quiescence 2 --workers 2 > quiescence_vs_stockfish18.json
```

The replay takes the position before the bot's first drop to at least three
material points behind, from each material-aware game that reached that
threshold. Stockfish 18 scores each candidate move with a budget of 25,000
nodes. Out of six replayed positions, quiescence found two higher-scoring
moves and one lower-scoring move, with three moves unchanged. The average
move score rose by 22 centipawns. [Replay results](quiescence_probe.json)

Both versions finished with zero wins and zero draws in eight games against
Stockfish 18 at its 1320 Elo setting. The two-ply extension reached the 120-ply cap
in two games and fell three material points behind in five. The baseline
reached the cap in one game and fell three points behind in all eight.

| Extra tactical plies | Losses | Capped | Average plies | Total game time |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 7 | 1 | 59.6 | 41 s |
| 2 | 6 | 2 | 94.2 | 149 s |

[Full-game results](quiescence_vs_stockfish18.json)
