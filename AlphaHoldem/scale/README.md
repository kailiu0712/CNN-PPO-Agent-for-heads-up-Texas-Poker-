# Network size and training loss in local AlphaHoldem

**Widening the existing policy lowered its training loss without a clear head-to-head gain.** In an independent 100,000-hand test the wider network earned +11.9 ± 101.2 milli-big-blinds per hand against the original Extended model. The confidence interval includes both a meaningful loss and a meaningful win. The original checkpoint remains unchanged.

| Final stage | Parameters | Average total loss | Profit vs original in 100,000 fresh hands (mbb/hand) |
|---|---:|---:|---:|
| Original, alternating pressure | 47,614 | 0.960 | Reference |
| Wider, alternating pressure | 384,430 | 0.865 | +11.9 ± 101.2 |
| Original width, self-play only | 47,614 | 0.251 | +10.0 ± 116.1 |

The smaller self-play-only loss is mostly a consequence of removing the hardest batches. On the original mixed run, self-play averaged 0.233 and pressure averaged 1.686. Widening changed those to 0.236 and 1.494. The change in loss came from pressure batches, whose mean squared target also fell from 3.505 to 3.147. Comparing these moving targets is insufficient to infer better poker decisions.

![Matched training controls](controls.png)

During Hybrid, the critic MSE rose from 0.430 to 2.052 between the first and last ten iterations. Over the same window the zero-prediction error grew from 0.434 to 2.168. The fraction of clipped targets worth at least 100 BB increased from 0.38% to 2.43%. Even a predictor that never changes would have a rising loss in these data. The trained critic reduced error relative to zero by 0.9% early and 5.3% late. This is a modest improvement on the training rollouts. It does not establish convergence.

![Width sweep](width.png)

See [width results](results.md) for the three-seed comparison and held-out diagnostics. The direct final-stage comparison was first explored over 30,000 hands (+140 ± 189 mbb/hand) and checked separately on 100,000 new hands. The confirmation figures above exclude the exploratory hands. These measurements are against local agents, not the paper's benchmark opponents.

The experiment asks whether increasing neural network capacity makes the local loss curve resemble Figure 5 in Zhao et al. (2022) and whether the resulting policy earns more chips. It uses the existing simulator and preserves the original checkpoints.

## Experiments

1. **Width from scratch.** Run the same separate card and history convolutions with fully connected layers at 1×, 2× and 4× width, including the projections into the shared layers. The models have 47,614, 126,094 and 384,430 parameters. Seeds 42, 137 and 817 each get 120 iterations of 512 hands, K = 4 self-play only, Adam at 0.0003 and two PPO passes over each rollout. This holds hands fixed. The number of decisions, optimizer steps and compute can vary with the policy. Each run uses its own evolving historical pool. The number of parameters changes the initialization and subsequent random stream. Training seeds are paired by label, not identical trajectories.
2. **Starting weights.** Compare the original Hybrid stage with a random initialization using the same 60 iterations of 1,024 hands, seed 42, Adam at 0.00005 and no pressure batches. Hybrid starts from the historical imitation policy. Its last weights must match the saved checkpoint exactly.
3. **Opponent mix.** Starting from the same pre-Extended weights, repeat the 60-iteration final stage with and without the randomized shove opponent every second batch. Both use seed 123 and Adam at 0.00005. The mixed stage must reproduce the saved Extended weights exactly. Removing pressure also changes the number of Elo updates. This tests the schedule as a whole.
4. **Widened fine-tuning.** Duplicate the fully connected hidden units of the pre-Extended model fourfold, splitting each outgoing weight into uneven shares that sum to its starting value. This preserves the initial policy and critic up to floating-point tolerances while allowing the copies to learn differently. Check the predictions on states from 1,024 simulated deals. Repeat the same Extended schedule. Adam starts fresh for both. Widening changes the effective optimization dynamics even at the same learning rate. This is one matched seed, not a sweep of learning rates.

## How to interpret the metrics

The trained critic predicts a discounted terminal return in units of 20 BB clipped at each decision to the chips already committed by each side. For a target Y, zero_mse is mean(Y²), the error of predicting zero. It tracks how expensive the current batch is to predict before fitting a model. It is not an estimate of irreducible variance. The tail fraction counts decision targets of at least 100 BB in absolute value after clipping. It is not the all-in frequency.

The relative score in the summary CSV is one minus the ratio of summed per-iteration critic MSE to summed per-iteration zero MSE. Positive values mean an improvement over predicting zero on those rollouts. The model sees these same rollouts during optimization, so the score is an in-training diagnostic. The separate fixed-state check uses identical previously unseen state and target pairs for every network. One set comes from Extended playing Warm and the other from two untrained policies. Neither is a direct estimate of the expected return of a different policy. They test transfer across distributions.

The full loss is negative clipped surrogate plus 0.5 times critic MSE minus 0.005 times policy entropy. Figure 5 in the supplied paper plots three PPO variants over 50,000 iterations with 131,072 samples per iteration. The local objective weights, chip normalization, synchronous rollout collection, optimizer schedule and plotting aggregation cannot be assumed identical. The small network has a much shorter training horizon. A loss difference across these setups is not by itself evidence of numerical divergence.

## Evaluation

A duplicate deal is played twice with seats reversed, and the result is mean net profit in big blinds per hand. No rake. Use final checkpoints for every width, never the best test result. The frozen reference is the original extended/last.pt. Each comparison from scratch uses 5,000 duplicate pairs per training seed. Comparisons of the widened final stage use 15,000 pairs. The same deal blocks are reused across widths within a seed. Sampling of actions may diverge after different decisions.

Reported 95% intervals use 1.96 times the standard error of the duplicate-pair scores. Across seeds the means are equally weighted and variance is calculated conditional on the trained agents. The intervals capture deal and action uncertainty, not the uncertainty of retraining on a new seed. Head-to-head profit can be non-transitive. The tight reference here is the simple fixed shove stress test from play.py, distinct from the probabilistic tight model in scenarios.py.

## Reproduce

From the AlphaHoldem folder in a fresh copy, run the following in order. The original warm.pt, hybrid, extended and pure files are inputs. Use an empty output directory named scale for a new run. Training scripts skip jobs with a done marker, and match arrays are cached. Use a fresh directory for results after code changes. These are local CPU experiments. Parallel work affected elapsed times.

~~~powershell
python scale_runs.py
python scale_controls.py
python scale_transfer.py
python scale_eval.py
python scale_holdout.py
python scale_confirm.py
python scale_summary.py
~~~

The raw iteration records are in each run's metrics.csv. See matches.csv for the paired comparisons, transfer.csv for the widened checkpoint and validation.csv for the fixed-state diagnostics. The NumPy arrays contain individual duplicate-pair scores. Only the fully connected layers are scaled. No result here tests the complete original architecture or establishes parity against Slumbot.

The additional holdout.csv contains 8,192 fresh self-play hands per final policy. Predictions are evaluated before any training on those hands. Each policy plays its own clone, so the target distributions differ. confirmation.csv reports the two independent 100,000-hand comparisons.
