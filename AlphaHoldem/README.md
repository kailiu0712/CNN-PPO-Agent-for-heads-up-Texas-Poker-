# Small AlphaHoldem on CPU

This is a local research reproduction of Zhao et al., AAAI 2022, pp. 4691–4695, in the adjacent `20394-13-24407-1-2-20220628.pdf`. It reproduces the main training ideas. **Playing-strength parity remains unverified.** Table 3 reports +111.56 ± 16.06 mbb/hand against Slumbot and +16.91 ± 22.34 against OpenStack (the authors' DeepStack reimplementation), each over 100,000 hands. Neither opponent was run here. Historical Slumbot actions cannot respond to counterfactual bets. An imitation checkpoint is a much weaker proxy. Local Elo is only meaningful inside its own pool.

## Run from this directory

Tested with CPU PyTorch 2.9.0, NumPy 2.0.2 and Numba 0.60.0. Use a fresh output folder to keep existing weights. Only the optional imitation stage needs the adjacent logs.

```powershell
python -m pip install -r requirements.txt
python test_holdem.py
python evaluate.py extended/last.pt tight robust/last.pt hybrid/best.pt call random --pairs 20000 --seed 85236
python evaluate.py extended/last.pt pure/best.pt --pairs 50000 --seed 72491

# Paper-style self-play from scratch
python train.py --out repeat_pure

# Accelerated variant. First stage also saves the imitation model as initial.pt.
python train.py --matches 16 --epochs 7 --lr 0.00005 --out repeat_hybrid
python train.py --init repeat_hybrid/best.pt --lr 0.00005 --pressure 3 --steps 45 --out repeat_robust
python train.py --init repeat_robust/last.pt --lr 0.00005 --pressure 2 --steps 60 --seed 123 --out repeat_extended
```

For the saved run, warm.pt was trained in a separate process with seed 42, 3 threads and 7 epochs. To repeat the same RNG reset, use `python train.py --init warm.pt --lr 0.00005 --out repeat_hybrid` for the first RL stage. Each --init loads weights and starts a new optimizer and pool. best.pt is the current highest rated survivor. last.pt is the final network. Small Elo differences are noisy. Each run uses one training seed.

## What is preserved

* Full 52-card heads-up play through the river with 20,000 chips each and 50/100 blinds. Fold, check, call, 0.5, 0.75, 1, 1.5 and 2 times the pot after calling, plus all-in. Legal masks exclude under-raises and duplicate jams. Card ids are suit × 13 + rank, ordered cdhs and 2 through ace. Deal rows hold two SB cards, two BB cards and five board cards.
* Figure 3 inputs are 6 × 4 × 13 visible cards and 24 × 4 × 9 betting history with player, sum and legality rows. Six slots per street, rolling on overflow. The current mask occupies the last legal row on overflow. Separate convolutional streams fuse into policy and value heads. Symmetric suit pooling reduces parameters to 47,614 from 8.6 million. No search or equity oracle.
* Equations 1–4 use ordinary PPO upper clipping for positive advantages and ratios bounded to [0.8, 3] for negative advantages per the text. Discounted critic targets are clipped between minus own and plus opponent contributions before acting. Rewards use units of 20 BB. GAE uses gamma 0.999 and lambda 0.95 between learner decisions. Two synchronous passes over each rollout replace distributed asynchronous replay. Adam, minibatches of 512, gradient clipping, entropy regularization and advantage scaling are local choices.
* One learner plays uniformly sampled frozen snapshots. Four survive by Elo, updated against the learner using 32-pair block results. A snapshot inherits its training interval's rating every five batches. No separate round robin. The PDF does not specify all pool details.
* Optional speedup beyond the paper uses 140,982 Slumbot decisions from 48,000 local 2017 ACPC hands. expert.py replays exact chip amounts, maps actions to nearest legal sizes and verifies recorded payouts. Only visible cards reach the model. No opponent labels are used in self-play. Later pressure stages replace every third then every second rollout with a randomized shove strategy, excluded from Elo.

## Measurements

Scores are milli-big-blinds per hand. Every deal is played twice with seats reversed. Approximate 95% intervals use the standard error of independent pair means. They measure deal and action noise for fixed checkpoints, excluding training-seed and model-selection uncertainty. Batch-one latency includes policy forward and sampling on one CPU thread, excluding state construction. Training times exclude interpreter startup. See the .log files for raw outputs.

| Run | Training hands | Seconds | Local evaluation |
|---|---:|---:|---|
| pure/best.pt | 61,440 | 47.2 | +15,336 ± 1,028 vs its initialization |
| warm.pt | 48,000 logged | 44.7 | Supervised initialization |
| hybrid/best.pt | 61,440 | 51.4 | +1,877 ± 288 vs warm, +11,969 ± 873 vs pure |
| robust/last.pt | 46,080 more | 23.7 | +1,656 ± 374 vs hybrid |
| extended/last.pt | 61,440 more | 18.5 | +5,700 ± 396 vs pure over 100,000 fresh hands |

The recommended local checkpoint is extended/last.pt. Its full training path took about 138 seconds, including warm start and excluding the separate pure baseline. Median inference was 0.456 ms with p95 of 0.595 ms in final_eval.log. In 40,000 hands per opponent it earned +320 ± 168 against robust, +1,333 ± 304 against hybrid and −53 ± 231 against tight. Its margins against call and random fell to +1,879 ± 112 and +5,347 ± 554 from hybrid's +3,508 ± 133 and +10,754 ± 806. Opponent choice matters.

The hybrid opened with a minimum raise about 97% of the time on a 5,000-deal probe. It lost 2,174 ± 253 mbb/hand over 100,000 hands against a simple opponent that shoves 77+ or any two cards J or higher and otherwise checks or folds. This motivated pressure training. The first retest was −785 ± 361 over 30,000 hands. Treat all further tests against this opponent as development results. Random samples uniformly from legal actions. Call always checks or calls. These deliberately weak opponents can produce very large margins at 200 BB depth.

To establish paper-level strength, freeze a checkpoint and test independently against the actual benchmark opponents under matching rules, including support for arbitrary incoming raise amounts. The local simulator evaluates the discrete action set. The log reader alone accepts arbitrary recorded sizes. A parity study would also need a prespecified equivalence margin and sufficient precision across seeds and hands.


## Optional crossplay tests

Install with python -m pip install pettingzoo[classic] rlcard and run python test_crossplay.py from this directory. The two comparison policies and network definition are in ../Texas/2-stage_ppo_v3/.
