# River 256 and River Avg

River Avg scored **+92 ± 70 mbb/hand** against the original over 100,000 fresh hands. The direct result is positive at the 95% level. Against the three probabilistic styles its equal-weight change was **+8 ± 175 mbb/hand**. Both of these checks compare fixed policies. See the separate seed-level analysis below.

[Original opening grid](opening.png) · [Averaged opening grid](opening_avg.png) · [Weights](River256_avg.pt) · [Play both](../RiverRoom.html)

## Opening decisions

The original continues on 92.53% of button deals. The weight average continues on 92.59%. Each grid enumerates all 1,326 two-card combinations, with six combinations per pair, four per suited class and twelve per offsuit class. Cell values are masked policy probabilities without sampling. No confidence interval is needed for the fixed policies' exact opening probabilities.

![River 256 opening](opening.png)

## How the eight continuations performed

All runs start from the same verified checkpoint. They collectively played 786,432 new hands and collected 2,276,033 learner decisions. The seeds vary deals, action sampling, replay sampling and opponent selection. An iteration on these plots is an additional update after the original checkpoint. The reference policy at step zero is common to all runs.

![Fixed opponent results](performance.png)

The table gives mean profit with pointwise 95% Student t intervals across eight continuations. Each run played 3,072 hands against each rival at each evaluation. Using common evaluation deals keeps the test set fixed. The intervals describe training variation conditional on those deals. They do not cover new deal samples. The final column averages performance across separately smoothed models, each built from five late checkpoints.

| Rival | Step 64 | Step 128 | Within-run average |
|---|---:|---:|---:|
| River 256 | -118 ± 192 | -120 ± 127 | +59 ± 175 |
| Hybrid | +1,439 ± 606 | +1,132 ± 405 | +1,295 ± 332 |
| Tight shove | +36 ± 136 | +108 ± 117 | +85 ± 127 |

## Do trailing averages help?

Each seed's averaged policy played its own final checkpoint on 8,192 fresh hands. The eight-run mean was **+4 ± 74 mbb/hand**. The interval uses eight paired run-level estimates. 4 of eight point estimates favored smoothing. This compares smoothing within runs and does not isolate the effect of combining different seeds.

The following independent panel uses fresh deals for each seed. The same deals and seats are used for each run's policy and its River 256 reference. Each confidence interval therefore includes both continuation variability and finite-deal noise. The equal mix first averages the three changes within each run and then computes a t interval across the eight runs.

![Fresh paired tests](transfer.png)

## One combined model on independent deals

This checkpoint averages parameters across all forty prespecified snapshots. A nonlinear policy's predictions can differ from the mean of the individual policies' predictions. These intervals measure deal and action variation for the exported model only.

| Opponent | Hands | Profit in mbb/hand | Won | Tied |
|---|---:|---:|---:|---:|
| River 256 | 100,000 | +92 ± 70 | 48.42% | 1.23% |
| Hybrid | 24,000 | +1,748 ± 356 | 38.25% | 1.28% |
| Tight shove | 24,000 | +184 ± 211 | 86.65% | 0.06% |
| Imitation | 24,000 | +680 ± 187 | 47.31% | 1.02% |

### Same-deal changes from the original

| Opponent | Hands per model | River 256 | River Avg | Paired change in mbb/hand |
|---|---:|---:|---:|---:|
| Hybrid | 24,000 | +1,894 | +1,748 | -146 ± 410 |
| Tight shove | 24,000 | +202 | +184 | -18 ± 83 |
| Imitation | 24,000 | +884 | +680 | -204 ± 261 |
| Tight | 12,000 | +181 | +212 | +31 ± 225 |
| Loose | 12,000 | -110 | -133 | -23 ± 359 |
| Bluff | 12,000 | -85 | -68 | +17 ± 312 |
| Equal mix of Tight, Loose and Bluff | 36,000 | -5 | +4 | +8 ± 175 |

Tight shove is a fixed preflop strength rule. Tight, Loose and Bluff use probabilistic equity and pot-odds rules, including postflop decisions. No benchmark bot other than River 256 was used as a frozen training rival. Simulations are local and results do not establish professional strength.

## Training behavior

![Training and policy drift](diagnostics.png)

[Training protocol and reproducibility](README.md) · [Per-seed scores](scores.csv) · [Seed intervals](seed_intervals.csv) · [Per-run comparisons](vs_endpoint.csv) · [Paired panel](panel.csv) · [Independent checks](holdout.csv)
