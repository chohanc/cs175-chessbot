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

### Tactical fine-tuning

The training set uses positions where at least one legal move allows a loss
of three or more material points on the next opponent reply and Stockfish
can find a move that avoids it. The collection uses Stockfish 18 at 15,000
nodes per position. It removes duplicate positions and assigns entire opening
groups to validation and test. Every training run starts from the same
checkpoint. One objective imitates Stockfish's chosen move. The other also
rewards assigning probability to all moves that pass the material test.

```sh
python tactical_training.py collect tactical_positions.json /path/to/stockfish
python tactical_training.py collect tactical_positions_expanded.json /path/to/stockfish \
    --train-positions 720
python tactical_training.py train tactical_positions.json /path/to/cnn_c32_b3.pt . \
    > tactical_training_results.json
python tactical_training.py train tactical_positions.json /path/to/cnn_c32_b3.pt \
    tactical_mirror --mirror > tactical_mirror_results.json
python tactical_training.py train tactical_positions_expanded.json /path/to/cnn_c32_b3.pt \
    tactical_expanded > tactical_expanded_results.json
```

The same 60 validation positions and 100 test positions were used throughout.
The table shows the best observed depth-0 result for each training set.
The depth-2 candidate for each Stockfish match was selected using validation.

| Training set | Depth-0 unsafe moves out of 100 |
| --- | ---: |
| Original checkpoint | 45 |
| 240 positions | 35 |
| 240 positions plus 240 color-mirrored boards | 37 |
| 720 positions | 32 |

At depth 2, the original allowed one unsafe move, and each fine-tuned model
allowed zero. Material-only search also allowed zero. [240-position results](tactical_training_results.json) · [Mirroring results](tactical_mirror_results.json) · [720-position results](tactical_expanded_results.json)

The full-game tests used four openings outside the training sources, both
colors, and the same material-aware depth-2 search. Stockfish 18 played at its
1320 Elo setting with 0.1 seconds per move. In the first batch, the original
lost seven and reached the move cap once. The fine-tuned challenger lost all
eight. [First game batch](tactical_vs_stockfish18.json)

In the 720-position run, validation selected the safety objective. The
selected checkpoint and the original each lost all eight games against
Stockfish. On the 100-position depth-2 audit, Stockfish rated 28 of the
selected checkpoint's moves higher, 50 equally, and 22 lower. One move
allowed a forced mate in two. [Second game batch](tactical_expanded_vs_stockfish18.json) · [Move audit](tactical_audit.json)

```sh
python search_benchmark.py /path/to/cnn_c32_b3.pt \
    --challenger tactical_expanded/tactical_safety.pt --stockfish /path/to/stockfish \
    --workers 2 > tactical_expanded_vs_stockfish18.json
python tactical_training.py audit tactical_positions_expanded.json \
    /path/to/cnn_c32_b3.pt tactical_expanded/tactical_safety.pt /path/to/stockfish \
    > tactical_audit.json
```

### Stockfish-trained position evaluator

The CNN predicts one score for the side to move. It learns a correction to a
material-based score and uses the same depth-2 alpha-beta search as the DQN.
Stockfish 18 supplies the target at 25,000 nodes per position. The first run
uses 1,770 positions from saved games. The second adds 737 positions from
Stockfish self-play. Both use the same 240 validation and 300 test positions
from separate opening groups. For each dataset, validation error selects
between a fresh CNN and a CNN initialized from Kevin's feature layers.

```sh
python position_training.py collect position_labels.json /path/to/stockfish
python position_training.py augment position_labels.json position_labels_augmented.json /path/to/stockfish
python position_training.py train position_labels.json /path/to/cnn_c32_b3.pt \
    position_checkpoints > position_training_results.json
python position_training.py train position_labels_augmented.json /path/to/cnn_c32_b3.pt \
    position_augmented_checkpoints > position_augmented_training_results.json
python position_benchmark.py /path/to/cnn_c32_b3.pt position_checkpoints/position_fresh.pt \
    /path/to/stockfish --workers 3 > position_benchmark_initial.json
python position_benchmark.py /path/to/cnn_c32_b3.pt position_augmented_checkpoints/position_fresh.pt \
    /path/to/stockfish --mode head-to-head --workers 2 > position_benchmark_augmented.json
python position_benchmark.py /path/to/cnn_c32_b3.pt position_checkpoints/position_fresh.pt \
    /path/to/stockfish --confirmation --mode head-to-head --workers 2 \
    > position_benchmark_confirmation.json
```

| Training set | Selected CNN test error | Calibrated material test error |
| --- | ---: | ---: |
| Saved games | 0.252 | 0.235 |
| Saved games + Stockfish self-play | 0.238 | 0.243 |

Errors are mean absolute errors on the bounded score from −1 to +1. The
material calibration fits a scale and a side-to-move offset on the training
positions. [Initial training results](position_training_results.json) · [Augmented training results](position_augmented_training_results.json)

Both head-to-head opponents use the same depth-2 search, and each plays both
colors from six unseen openings. All head-to-head draws were by repetition.

| Learned model | Against DQN + material | Against material-only search |
| --- | --- | --- |
| Saved games | 3 wins, 9 draws | 3 wins, 9 draws |
| Saved games + Stockfish self-play | 1 win, 10 draws, 1 loss | 2 wins, 10 draws |
| Saved games, second set of openings | 3 wins, 9 draws | 3 wins, 8 draws, 1 loss |

Across both opening sets, the first evaluator finished 6 wins, 18 draws,
and 0 losses against DQN + material and 6 wins, 17 draws, and 1 loss
against material-only search. [Second set of openings](position_benchmark_confirmation.json)

In the first match against Stockfish 18 at its 1320 Elo setting, the learned
evaluator lost ten games and hit the 120-ply cap twice. Material-only search
had the same counts, and the DQN lost nine and hit the cap three times.
[First game batch](position_benchmark_initial.json) · [Augmented game batch](position_benchmark_augmented.json)

The continuation-ranking run started from the first evaluator. Stockfish
provided two continuations per root, each taken through the opponent's first
reply. Fine-tuning preserved the held-out result of 56 correct rankings out of
91 and reduced validation accuracy from 40 to 38 out of 58.
[Ranking results](position_ranking_results.json)

```sh
python position_ranking.py collect position_labels.json position_pairs.json /path/to/stockfish
python position_ranking.py train position_pairs.json position_labels.json \
    position_checkpoints/position_fresh.pt position_checkpoints/position_ranked.pt \
    > position_ranking_results.json
```

### Repetition-aware search

The position evaluator can search from a board with its played move stack.
That lets it recognize automatic fivefold repetition along a line it searches.
The comparison tests the same evaluator from board snapshots and boards with
history. Both variants apply automatic draw rules within search. The DQN and
material-only opponents use their original search settings.

```sh
python position_benchmark.py /path/to/cnn_c32_b3.pt position_checkpoints/position_fresh.pt \
    /path/to/stockfish --mode head-to-head --repetition-comparison --workers 4 \
    > position_repetition_results.json
```

Each version plays both colors from the same 12 openings against each
opponent. The logs include search time for the learned evaluator and the
material balance when each game ended.

| Search input | Wins | Draws | Losses | Capped |
| --- | ---: | ---: | ---: | ---: |
| Board snapshot | 12 | 35 | 1 | 0 |
| Board with move history | 26 | 16 | 1 | 5 |

With move history, the evaluator won 14 of 24 against material-only search and
12 of 24 against DQN + material. It won 11 of the 15 games that the snapshot
version drew while ahead on material. The other four ended in two draws and
two caps. Mean search time per move rose from 103 to 106 ms in this run.
[Game logs](position_repetition_results.json)

### Fast trained evaluator

To play the strongest tested bot in the terminal, install the project
dependencies and run `python play.py` from the repo.

Run `python play.py --gui` for a clickable board. Select a piece and then
its destination. Dots mark legal moves and the green highlight marks the
most recent move. Use either color button to start a new game. The board
saves a PGN in `played_games/` after each move, including unfinished games.
The same color and time options apply.

You play White by default. Use `--color black` to play Black or
`--seconds 0.5` to give the bot half a second per move. Enter moves such as
`Nf3` or `g1f3` and type `quit` to end the session.

This engine learns piece-square and pawn-structure weights from 2,507
Stockfish-labeled training positions. It blends middlegame and endgame
weights according to the material on the board. A time-bounded alpha-beta
search uses those scores with iterative deepening, capture extensions, and
the played move history.

The benchmark gives each engine 100 ms per move, plays both colors from six
openings, and stops at 200 plies. A win is one point and a rule-based draw
is half a point. A game that reaches the cap contributes zero points toward
the benchmark target.

```sh
python fast_chess_experiment.py train position_labels_augmented.json fast_evaluator.json
python fast_chess_experiment.py benchmark /path/to/stockfish \
    --checkpoint fast_evaluator.json --workers 4 > fast_initial.json
python fast_chess_experiment.py benchmark /path/to/stockfish \
    --checkpoint fast_evaluator.json --confirmation --workers 3 > fast_confirmation.json
python fast_chess_experiment.py benchmark /path/to/stockfish \
    --checkpoint fast_evaluator.json --confirmation --elo 1600 --workers 2 > fast_1600.json
python fast_chess_experiment.py benchmark /path/to/stockfish --workers 2 > fast_prior.json
```

The fully trained weights reduced held-out scoring error from 0.204 to
0.159 on the bounded Stockfish targets. In games at the 1600 setting, the
hand-set weights performed better than the full adjustment. A second fit
emphasized closer positions and kept 25% of the learned adjustment.

| Stockfish Elo setting | Evaluator | Wins | Draws | Losses | Capped |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1320 | Fully trained | 15 | 0 | 6 | 3 |
| 1600 | Fully trained | 5 | 0 | 16 | 3 |
| 1600 | Hand-set weights | 12 | 0 | 10 | 2 |
| 1600 | 25% learned adjustment | 14 | 0 | 9 | 1 |

Each row pools two sets of six openings with both colors. The blended
evaluator won 6 of 12 and 8 of 12 at 1600. It is the strongest of these
three variants in this match sample.

```sh
python fast_chess_experiment.py train position_labels_augmented.json \
    fast_blended_evaluator.json --close-positions --blend 0.25
python fast_chess_experiment.py benchmark /path/to/stockfish \
    --checkpoint fast_blended_evaluator.json --elo 1600 --confirmation --workers 3 > fast_blend_1600.json
python fast_chess_experiment.py benchmark /path/to/stockfish \
    --checkpoint fast_blended_evaluator.json --elo 1600 --workers 3 > fast_blend_1600_second.json
```
