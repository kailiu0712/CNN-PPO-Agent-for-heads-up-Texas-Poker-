# AlphaHoldem replay and ablation study

[Empirical results](results.md) · [Profit and percentage won](performance.png) · [Loss](loss.png) · [State and clipping curves](ablations.png) · [Round robin](tournament.png)

All games are simulated heads-up at 200 BB per player with no rake. One mbb/hand is 0.001 big blinds per hand. The model uses only its own hole cards and public information. The poker engine deals the same cards twice with policies in opposite seats. Both bots sample actions from their policies.

## Reading performance

**Profit** is the mean signed chip return over all hands, including folds and ties. **Win rate** is the number with strictly positive net chips divided by all hands. Ties count as neither a win nor a loss. A 1 BB win and a 200 BB win count equally for win rate. The raw CSVs also retain tie rates.

Every 32 main iterations, the frozen learner plays 4,096 hands per opponent on the same test deal blocks. The starting policy is scale/wide_extended/last.pt, Hybrid is hybrid/best.pt, and tight shove is the simple fixed 77+ or two J-or-higher shove stress test from play.py. The other hands check or fold. Different colors denote different rivals. All checkpoints use the same deal blocks and seeds, but diverging legal actions can change random draws. The bands use mean ± 1.96 standard errors across duplicate-pair averages. Points along a curve are correlated. The separate final checks use new deal blocks. No evaluation scores enter the historical pool.

The ablation curves use the same starting-policy benchmark at 40-iteration intervals. The final round robin tests each of 21 pairs on 8,192 hands with independent deal blocks. Row profit is the equally weighted mean against the other six agents. Errors of the independent matchup means are combined in quadrature. Intervals condition on fixed checkpoints, without training-seed uncertainty or correction for multiple comparisons. A noisy tournament rank does not establish general superiority.

## What changed from the earlier implementation

* The main run starts from the largest existing local checkpoint (384,430 parameters), retaining its inherited imitation and pressure training. Only Elo-selected historical neural networks appear in the new training league. It runs 512 iterations of 640 duplicate pairs, for 655,360 new hands. Each iteration applies two optimizer updates of 2,048 decisions each. This is 4× the previous minibatch and 25% more hands per iteration than the earlier 1,024-hand Extended stage. Learning rate is 0.00005 for continuation.
* The actor and learner overlap on CPU. The actor receives a read-only policy snapshot and a frozen historical rival. It starts collecting the next rollout before the current optimizer updates. After the pipeline fills, fresh decisions therefore come from a policy one rollout behind. The replay buffer retains the new rollout plus eight previous complete rollouts, with FIFO eviction. After the first iteration, each optimizer batch samples 1,024 fresh and 1,024 previous decisions. Old samples are uniform over decisions, not uniform over batches. Sampling is without replacement within each stratum when possible. The same decision may appear in multiple updates.
* Each record stores observations, legal actions, sampled action, behavior log probability, GAE and discounted return target. The probability ratio uses the actual behavior policy. Advantages and targets are frozen at collection. This uses per-decision PPO importance ratios and limited replay age. It does not correct the full off-policy trajectory distribution. See train.csv in each run for replay count per update, mean age of old samples in rollout units, approximate KL, ratio excursions and negative-advantage upper-cap frequency.
* One learner plays a uniformly sampled rival from the four surviving snapshots. Elo games use the sign of net winnings over 32 duplicate pairs. Snapshots join every eight iterations, inheriting the running estimate. This is an approximate selection rule. The moving learner and one-rollout actor lag introduce error into Elo attribution. The best survivor is saved separately as elo_best.pt. All headline comparisons use predetermined iteration numbers to avoid choosing winners on the test deals.

## Paper audit

The source is the supplied Zhao et al. AAAI 2022 PDF, especially Figure 3 and equations 1–4 on p. 4692, K-Best Self-Play and experimental settings on p. 4693, and Table 2 and Figure 5 on p. 4694.

| Component | Implementation and remaining uncertainty |
|---|---|
| Cards | Six 4 × 13 planes for hole cards, flop, turn, river, public cards and all visible cards. No equity features. |
| Bet history | 24 × 4 × 9 for player actions, sum and legality. Up to six slots per street, rolling on overflow. On overflow the current legal mask shares the last slot. |
| Action space | Fold, check, call, five pot fractions and all-in. Raises use the pot after matching. The paper does not fully specify all rounding or out-of-tree handling. |
| Separate CNNs | Present in the full model. Local rank/suit pooling and the limited receptive field can lose long-range suitedness. The paper gives parameter totals but insufficient topology detail for exact reconstruction. |
| Advantage | GAE with gamma 0.999 and lambda 0.95 across learner decisions. Advantages are scaled without subtracting their mean. |
| Policy clipping | Ordinary PPO uses the minimum surrogate with epsilon 0.2. Dual and Trinal additionally bound the negative-advantage ratio at 3, following the surrounding text of Eq. 3. |
| Value clipping | Only Trinal clips the discounted return to [−own, opponent] contributions before acting. The other objectives use the raw discounted terminal profit. Rewards use 20 BB units. The precise timing of chip bounds and loss weights is a local choice. |
| Optimization | Adam, value weight 0.5, entropy coefficient 0.005 and gradient norm limit 0.5. The paper does not establish these local coefficients. |
| Replay | Asynchronous collection and bounded reuse are implemented. The paper does not specify its buffer capacity, replay proportions, lag correction or exact rollout synchronization. |
| Scale | Paper reports 8.6M parameters, 16,384 global minibatch, 131,072 samples per iteration and 50,000 iterations. These CPU runs remain substantially smaller. |

## Matched ablations

Each variant starts from scratch with seed 731, 160 iterations of 640 hands (102,400 hands), Adam at 0.0003 and one 2,048-decision update each iteration. This fixes training hands and update budget, not the number of distinct decisions reached. State variants change the encoder and may also change parameter count and optimization dynamics. The representation comparisons are local analogues of Table 2.

| Name | Change from full |
|---|---|
| Full / Trinal | Two-stream CNN, full history, Trinal-Clip and eight prior rollouts |
| PPO | Standard PPO with unbounded value targets |
| Dual | Extra negative-advantage cap, unbounded value targets |
| No history | Retain the current slot and legal mask, remove prior actions and masks |
| Vector | Two 52-card vectors and 24 action-present/size pairs into an MLP. All-in has a distinct code. |
| Joint CNN | One CNN over six card planes and 24 action planes padded to a common width |
| No replay | Sample only the most recent rollout, retaining actor lag and optimizer budget |

Clipping changes the scale of the regression targets, so raw training losses are incomparable across value objectives. Fresh-only may reuse decisions within its update when there are fewer than 2,048 available, but never uses earlier batches. lag.csv probes older snapshots on new deals to diagnose cap activation. Those long lags are not the ages used by the training buffer.

## Reproduce

Run from AlphaHoldem with the local dependencies, existing scale/wide_extended/last.pt and hybrid/best.pt. Use a fresh output folder in a separate copy for reruns. The scripts retain completed run folders and refuse to overwrite partial training runs. The metrics scripts assume the study directory structure and append audit data.

~~~powershell
python -m unittest test_holdem test_league
python league.py study/main
python ablations.py
python league_eval.py
python league_checks.py
python league_reference.py
python league_selection.py
python league_actions.py
python league_delta.py
python study_plots.py
~~~

Use league.load_model(folder, step) for any state variant. Full-model snapshots also work with evaluate.py. The original train.py remains available for historical reproduction. league.py is the replay-enabled entry point. Fixed seeds make deal generation reproducible, although library and threading differences can change floating-point updates.
