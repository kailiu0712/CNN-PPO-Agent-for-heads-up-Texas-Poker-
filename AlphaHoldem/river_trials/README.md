# Reproducing River Avg

[Results](results.md) · [Original opening probabilities](opening.csv) · [Averaged model](River256_avg.pt) · [Offline game](../RiverRoom.html)

## Design

Eight independent continuations start from the identical 384,430-parameter River 256 checkpoint in study/main/256.pt. These are replications of fine-tuning conditional on the existing checkpoint. They do not repeat expert imitation or earlier training from scratch. The architecture and legal action set are unchanged.

* Seeds are 1103, 1297, 1481, 1669, 1873, 2063, 2251 and 2447. Each plays 128 iterations of 384 duplicate pairs (98,304 hands) and takes one Adam update of 2,048 decisions per iteration at 0.00005. Networks, optimizers and historical pools are separate.
* The existing Trinal-Clip PPO implementation keeps GAE, the pre-action value bounds, discounted terminal rewards in units of 20 BB and the eight-rollout replay window. The first batch is fresh. Later batches use 1,024 fresh and 1,024 historical decisions. A frozen actor overlaps with the learning step.
* The opponent schedule uses 50% historical K-best, 25% frozen River 256, 12.5% randomized shoves and 12.5% always check/call. Only historical matchups update training Elo. No evaluation wins or losses select snapshots.
* A fixed 0.08 times KL(current policy || original River 256) on the sampled legal-action distributions penalizes drift. The policy that generated a replay record and the original frozen anchor have different roles. The PPO ratio uses the former. The KL penalty uses the latter. The total objective also includes 0.5 times critic MSE and subtracts 0.005 times policy entropy.
* Each run averages all network weights, including the critic, at additional steps 64, 80, 96, 112 and 128. The eight resulting networks are averaged with equal weight. This is parameter averaging, not a runtime vote. A common initialization and the drift penalty help keep units aligned but do not guarantee improvement. All averaged weights are checked against the direct arithmetic mean of 40 checkpoints. All 40 were specified before evaluation.

## What the intervals mean

Win rate is the fraction of all hands with strictly positive net winnings. A tied hand has zero profit and is not a win. A milli-big-blind is 0.001 BB. All matches play the same board and hole cards twice, swapping the agent's seat. Pair means are the sampling units for deal-level uncertainty.

* **Fixed curves.** All runs at steps 0, 32, 64, 96 and 128 and the per-run trailing averages face 1,536 common paired deals per opponent. The step-zero policy is identical and is evaluated once. Its repeated point has no training variation. Its finite-deal uncertainty is not zero. At other points the shaded half-width is t(0.975,7) × sample SD / √8 over eight independent training runs. These are pointwise intervals for a mean conditional on a common deal and sampling stream. Curves for different opponents use separate deal sets. Repeated evaluations are correlated. They are not eight times as many independent boards.
* **Independent transfer.** Each per-run average and the original play 1,536 new paired deals per probabilistic style on a separate stream per seed. Run-level differences are paired to the baseline before computing a t interval across seeds. The mixed field gives equal weight to the three styles within each run. Each seed also has 4,096 direct duplicate pairs comparing the trailing average with that seed's own endpoint.
* **Final holdout.** The exported model uses fresh independent deal streams, including 50,000 pairs against River 256. Approximate 95% half-widths use 1.96 times the standard error across paired deals. To compare with the original against other bots, the two models play the same deals and the interval is computed on per-pair differences. The equal-weight field aggregates the three independent variance estimates. These intervals condition on the exported model. They do not represent the variation from rerunning the entire eight-seed experiment.
* The probabilistic bots are held out of this continuation, but the styles are familiar from earlier development. All results are exploratory with no multiple-comparison adjustment. The protocol changes the opponent mix and adds a drift penalty simultaneously, so any gains cannot be assigned to one intervention.

## Commands

Use the AlphaHoldem directory and its requirements. Run the following in order in a fresh copy with the pretrained inputs present. Use a fresh river_trials output directory for a new experiment. Finished seed folders and stored score arrays are cached. Evaluation audit files are append-only. The full-model checkpoint also works with evaluate.py.

~~~powershell
python river_trials.py
python river_eval.py
python river_compare.py
python river_panel.py
python river_plots.py
python river_report.py
python build_table.py
python browser_check.py
~~~

The browser smoke test additionally requires Playwright with Chromium. The offline HTML itself has no external requirements.
