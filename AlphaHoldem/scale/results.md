# Width sweep at a fixed hand budget

Three seeds per width, 61,440 training hands per seed. Each match column combines 30,000 evaluation hands. All profits are BB per hand with approximate 95% intervals conditional on the trained policies. A positive number favors the row model.

| Width | Parameters | vs Extended at 60 | vs Extended at 120 | vs small at 120 | vs own step 60 |
|---|---:|---:|---:|---:|---:|
| 1× | 47,614 | -6.503 ± 0.724 | -5.980 ± 0.729 | Reference | +0.567 ± 0.837 |
| 2× | 126,094 | -6.307 ± 0.730 | -5.746 ± 0.718 | +0.179 ± 0.759 | +0.972 ± 0.777 |
| 4× | 384,430 | -5.793 ± 0.711 | -5.081 ± 0.703 | +0.538 ± 0.850 | +0.773 ± 0.910 |

## Critic performance

| Width | First 20 total loss | Last 20 total loss | Own-policy MSE | Own-policy error reduction vs zero | Fixed reference MSE | Fixed random MSE |
|---|---:|---:|---:|---:|---:|---:|
| 1× | 4.429 | 5.276 | 10.234 | 22.8% | 0.686 | 9.287 |
| 2× | 4.289 | 5.355 | 10.274 | 23.3% | 0.887 | 9.537 |
| 4× | 4.559 | 5.003 | 9.698 | 23.9% | 0.561 | 9.098 |

The two fixed sets have zero-predictor errors of 0.305 and 8.929 respectively. Their labels come from other policies. They measure transfer of the value predictions, not a ground truth for the expected return of a different strategy. The own-policy score averages the three relative error reductions on fresh hands, separately from the training loss.

## Variation across seeds

| Width | Seed | Final vs Extended | Final vs small | Final vs halfway |
|---|---:|---:|---:|---:|
| 1× | 42 | -5.334 ± 1.212 | Reference | -0.050 ± 1.381 |
| 1× | 137 | -7.450 ± 1.320 | Reference | +0.397 ± 1.521 |
| 1× | 817 | -5.158 ± 1.253 | Reference | +1.353 ± 1.444 |
| 2× | 42 | -5.841 ± 1.225 | +0.134 ± 1.340 | +0.985 ± 1.441 |
| 2× | 137 | -5.457 ± 1.249 | +0.254 ± 1.437 | +1.154 ± 1.330 |
| 2× | 817 | -5.939 ± 1.256 | +0.149 ± 1.150 | +0.778 ± 1.260 |
| 4× | 42 | -4.212 ± 1.189 | +1.032 ± 1.503 | +1.662 ± 1.687 |
| 4× | 137 | -5.568 ± 1.212 | +0.859 ± 1.582 | +0.544 ± 1.668 |
| 4× | 817 | -5.462 ± 1.251 | -0.277 ± 1.320 | +0.113 ± 1.349 |

[Experiment design and interpretation](README.md) · [Raw matches](matches.csv) · [Fresh self-play](holdout.csv) · [Fixed sets](validation.csv)
