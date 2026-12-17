# Replay training improved one matchup and weakened another

**Iteration 256 is the most promising local checkpoint for further testing.** Iteration 512 beat its starting policy by 432 ± 130 mbb/hand in a separate 100,000-hand test and won 62.99% of hands. But it gave up its earlier advantage against Hybrid. The midpoint retained that advantage and also beat the final policy in an exploratory comparison. I kept all three policies available.

[Iteration 256](main/256.pt) · [Iteration 512](main/512.pt) · [Elo selection](main/elo_best.pt) · [Protocol and paper audit](README.md)

## Profit and wins tell different stories

![Chip profit and hand win rate by iteration](performance.png)

The training run continued the 384,430-parameter network for 512 iterations. It played 655,360 hands, collected 1,860,976 learner decisions and processed 2,097,152 decision samples in 1,024 optimizer updates. Replay sampling can reuse some decisions and omit others. The actor and learner overlapped. Each 2,048-decision update after the first rollout used 50% fresh data and 50% from the previous eight rollouts. The optimizer saw no scripted pressure opponents during this stage.

The figure uses repeated test deal blocks for comparability. The table below uses separate simulations. Values are profit in mbb/hand with approximate 95% intervals from duplicate-deal pairs, followed by percentage of hands won. Ties are included in the denominator. The starting model and both checkpoints faced the same 30,000 hands per external opponent.

| Policy | Against Hybrid | Against tight shove |
|---|---:|---:|
| Starting policy | +1,555 ± 364 · 44.72% | −62 ± 254 · 88.27% |
| Iteration 256 | +1,652 ± 317 · 39.65% | +77 ± 215 · 86.55% |
| Iteration 512 | −293 ± 379 · 50.02% | +139 ± 210 · 88.90% |

The paired change from start to finish was **−1,848 ± 471 mbb/hand against Hybrid** and **+201 ± 179 against tight shove**. Against Hybrid, the final model won more often while earning less. Its stand-alone estimate against Hybrid includes zero. The drop relative to the start is clearer. The stronger tight-shove result also warrants caution because this was a development opponent.

| Direct comparison | Hands | First policy profit (mbb/hand) | Hands won |
|---|---:|---:|---:|
| 512 vs starting policy | 100,000 | +432 ± 130 | 62.99% |
| 256 vs starting policy | 30,000 | +679 ± 184 | 42.75% |
| 256 vs 512 | 30,000 | +253 ± 203 | 32.94% |
| Elo winner 496 vs 512 | 20,000 | −468 ± 295 | 48.20% |

The midpoint was checked after inspecting the curves. Its advantage over the final model is exploratory and sensitive to multiple comparisons. The moving league's highest Elo did not predict the winner of the direct final matchup.

Averaging over all 1,326 hole-card combinations, the big blind reraised a minimum open 13.3% of the time at the start, 9.4% at the midpoint and 31.0% at the end. The late policy also folded to that open just 6.5% of the time. This shift toward aggression is consistent with the late change in hand win rate. It does not prove which decisions caused the loss against Hybrid.

[Fixed curves](curves.csv) · [100k check](confirmation.csv) · [Midpoint](midpoint.csv) · [Opponent tests](transfer.csv) · [Paired changes](change.csv) · [Opening actions](actions.csv) · [Pool winner](selection.csv)

## Loss and policy drift

![Replay loss and policy drift](loss.png)

Mean total loss was 0.187 over the first 32 iterations and 0.151 over the last 32. The minimum came earlier. The late rise in critic error tracks higher squared clipped returns, visible in the zero-predictor trace. The mean approximate KL was 0.00141. Only 1.50% of sampled ratios left the standard clipping interval, and none triggered the negative-advantage cap of 3 in this continuation. A diagnostic comparing the final policy against independent hands from the initial actor found 1.88% cap activation at a lag of 512. Such stale samples were never used in training.

[Iteration metrics](main/train.csv) · [Policy-lag check](lag.csv)

## Does the paper's preferred configuration win locally?

**No clear winner emerged across benchmarks.** Each controlled run started randomly, used one common seed and ran 160 iterations. All seven performed poorly against the pretrained starting policy. Their round robin asks which short-run strategies exploit one another. The separate frozen opponent asks whether they transfer to a much stronger local policy.

![State and loss ablations](ablations.png)

Ordinary and Dual-Clip PPO produced exactly the same weights at steps 0, 40, 80, 120 and 160. The extra cap never fired in those updates. The comparison therefore cannot establish the incremental benefit of Dual-Clip. The main effective difference between their loss and Trinal was clipping the critic target. The final 20 iterations averaged 43.84 total loss without value clipping versus 5.51 with it, but these objectives use different targets.

![Full seven-entry tournament](tournament.png)

The plot retains the seven experimental labels. Separate deals account for score differences between the two identical policies. The table pools their games and gives equal weight to each of the five distinct opposing policies. The fixed test column uses another 20,000 hands per model. All profit figures are mbb/hand.

| Configuration | Distinct-opponent league | Frozen starting policy | Win rate vs frozen |
|---|---:|---:|---:|
| Joint CNN | +1,277 ± 696 | −7,538 ± 905 | 83.00% |
| PPO / Dual | +799 ± 469 | −8,212 ± 964 | 87.20% |
| Vector | +786 ± 717 | −6,790 ± 894 | 80.89% |
| No history | −611 ± 783 | −6,034 ± 854 | 78.64% |
| No replay | −987 ± 776 | −6,766 ± 874 | 79.49% |
| Full / Trinal | −1,264 ± 771 | −6,989 ± 893 | 80.05% |

Joint CNN had the best observed league mean. No history had the least negative point estimate against the frozen reference. Intervals overlap and the order changes by opponent. The full model lost directly to Joint CNN by 2,235 ± 1,745 mbb/hand. Against the no-replay control it scored −601 ± 1,921, which is inconclusive. Replay was implemented, but these experiments cannot attribute the continuation's gain to replay alone.

The paper used 650 million samples per Table 2 ablation. Each local run used 327,680 sampled decisions including reuse. Other major gaps include encoder details, policy lag, reward and loss normalization and the historical rating process. The local results give no basis to claim the paper's ranking has been reproduced or refuted at its original scale. The most useful follow-up would be to compare full and joint encoders over multiple seeds with comparable imitation starts and a broader validation league.

[Distinct rankings](unique.csv) · [All pairings](tournament.csv) · [Frozen evaluation](reference.csv) · [Checkpoint identity](identity.csv) · [Loss and clipping summary](summary.csv)
