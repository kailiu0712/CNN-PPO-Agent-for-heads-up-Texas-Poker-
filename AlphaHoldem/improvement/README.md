# Can self-play improve on imitation?

**Yes, but the strongest direct counter to the teacher did worse against other opponents.** River 256, the longer-trained checkpoint from the previous study, was the only model in the confirmation panel to show a clear gain on both tests. It remains the default in [River Room](../RiverRoom.html). Its longer training history prevents attributing that gain to any single technique.

![Direct and paired comparisons](comparison.png)

## Matched runs

All ten new training runs used the same 384,430-parameter network, 128 iterations, 640 hands per iteration, Adam at 0.0001, one 2,048-decision update per iteration, GAE, asynchronous collection, eight past rollouts and a four-entry historical pool. Two training seeds (481, 902) gave 81,920 hands per run, 819,200 total. We used step 128 throughout. Each seed pair has equal reinforcement learning budgets. The cost of expert demonstrations is additional.

The teacher is the Slumbot action imitation policy trained on 48,000 local ACPC hands. Replicating hidden units preserves its action probabilities while widening it to match the other networks. Its original critic head is exactly zero, so a separate experiment resetting the head would duplicate the existing warm start. Shared feature weights still carry information learned during imitation.

| Experiment | Initialization | Training opponent | Critic target |
|---|---|---|---|
| From scratch | Random | Historical pool | Pre-action limits |
| Teacher as rival | Random | 25% frozen imitation, 75% historical | Pre-action limits |
| Self-play | Imitation | Historical pool | Pre-action limits |
| Mixed league | Imitation | 25% frozen imitation, 25% randomized shove, 50% historical | Pre-action limits |
| Post-action clip | Imitation | Historical pool | Contributions immediately after the learner acts |

In the matched comparisons, the imitation-initialized self-play model earned **+11,239 ± 1,315 mbb/hand** against its random-start counterpart over 16,384 hands. Giving the random-start learner the frozen expert as an opponent earned **−1,001 ± 1,308** against the random-start control, an inconclusive result. Initializing with expert behavior was substantially more useful at this training budget. The expert-rival result does not rule out other opponent schedules.

## Independent confirmation

All values below are milli-big-blinds per hand with approximate 95% intervals. Positive change means outperforming imitation against the same field. Each direct matchup used 50,000 fresh hands. Each field result uses 36,000 hands divided equally among the probabilistic tight, loose and bluffing bots. They estimate equity against a random hand with 64 simulations and vary continuation and betting thresholds. They did not participate in these runs. Their rules were developed earlier in the project, so this is a local transfer check. The mixed league's training-time shove bot is different from these three.

| Policy | Against imitation | Average profit in field | Change from imitation in field |
|---|---:|---:|---:|
| Imitation | — | −386 ± 130 | — |
| Self-play | +1,699 ± 251 | −1,263 ± 255 | −876 ± 278 |
| Mixed league | +2,152 ± 292 | −1,879 ± 307 | −1,493 ± 327 |
| Post-action clip | +1,123 ± 202 | −530 ± 198 | −144 ± 225 |
| River 256 | +838 ± 133 | +100 ± 134 | **+486 ± 181** |

River 256 improved over imitation against tight (+236), loose (+730) and bluffing (+492). Its absolute field profit remains compatible with zero. The largest direct gain, from the mixed league, coincided with its largest regression against the loose opponent. Beating a teacher can reward exploiting its particular tendencies. Post-action clipping reduced the observed regression relative to ordinary self-play but did not demonstrate a positive transfer gain.

### How to interpret the evidence

We replayed each deal with seats reversed. Intervals use the standard error across duplicate-deal means within each replication and opponent, combined with equal weights. Field changes subtract the imitation outcome on the same deal pair. Confidence intervals cover deal and action noise for these frozen policies. They do not include the full uncertainty of choosing training seeds, model selection, or multiple comparisons. River 256 is one existing checkpoint evaluated on two fresh deal sets. It inherited several stages of imitation, pressure training, widening and replay. The other rows average two independently fine-tuned checkpoints from one shared imitation start. Results cannot establish professional or live Slumbot strength.

**Model-building implication.** Evaluate frozen checkpoints against the teacher and a separate, varied field. Use the latter for early stopping, reserving fresh opponents and deals for confirmation. Post-action clipping is worth retaining as a candidate. The next fair comparison with River 256 would repeat its full training budget across several seeds.

[Detailed estimates](summary.csv) · [Matched results](scores.csv) · [Confirmation seeds](confirm.csv) · [Training](../improve.py) · [Evaluation](../improve_eval.py) · [Transfer check](../improve_confirm.py) · [Chart](../improve_plot.py)

Run those four scripts in order from AlphaHoldem. Previously completed training folders and score arrays are reused. For independent reruns use a clean output directory. The report and chart describe this specific completed experiment.
