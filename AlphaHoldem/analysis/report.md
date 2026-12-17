# AlphaHoldem at the table

**The model made a sound river fold even though it held the winning hand.** Facing a 50 BB bet into 25 BB, its ace-high hand needed 40% equity. Against an opponent who bets independently of the cards, it had only 21.7%. The more concerning decision came a street earlier, when the model usually wanted to fold a strong draw.

This review uses the frozen [extended checkpoint](../extended/last.pt) at 200 big blinds (BB) per player, with blinds of 0.5 and 1 BB and no rake. All examples are simulated. The model sees its cards, public cards, legal actions and betting history within the hand. It has no opponent label or memory of earlier hands.

## Results over 80,000 hands

![Paired profit and approximate 95% confidence intervals](performance.png)

| Opponent | Model profit in BB/hand | Approx. 95% interval | Interpretation |
|---|---:|---:|---|
| Random | +4.680 | +3.903 to +5.457 | Large edge against arbitrary sizing and folds |
| Tight | +0.371 | +0.232 to +0.511 | Positive result against this particular selective strategy |
| Loose | +0.138 | −0.080 to +0.356 | Inconclusive |
| Bluff | +0.058 | −0.139 to +0.256 | Inconclusive |

Each opponent played the same 10,000 deals twice, swapping seats. Intervals use the sample standard deviation of the 10,000 paired mean profits divided by 100 and multiplied by 1.96. They describe sampling uncertainty for these fixed strategies. They do not establish a win rate against people or the paper's opponents.

### How the opponents play

Random chooses uniformly among legal actions. The other three estimate equity with 64 simulated runouts against a random hand at each decision. Each compares that estimate to the price of calling, with a larger safety margin for bigger bets. A smooth probability curve allows occasional unexpected calls and folds. When betting, the usual sizes are half, three-quarters or one pot.

| Style | Minimum equity threshold facing a small preflop raise | Value aggression midpoint | Base weak-hand bluff probability when checked to or first to act |
|---|---:|---:|---:|
| Tight | 52% | 68% | 3.5% |
| Loose | 33% | 59% | 9% |
| Bluff | 41% | 63% | 48% |

The first column gives a floor on the 50% continuation threshold. The last column applies below 43% estimated equity postflop. Value betting can add to those probabilities. Facing a bet reduces bluffing. These are designed tendencies, not measured human frequencies. The tight player here is different from the earlier all-in stress test.

## One deal, four betting histories

**Hero holds A♠ 8♦ on the button.** The big blind has Q♠ 9♠, hidden from Hero throughout. The complete runout is **4♦ 7♦ 5♥ / 3♦ / T♣**. Only cards dealt before each decision were visible. Deal 30 was selected from the first 300 button hands because it includes a bluff, a showdown and a river overbet. It illustrates decisions, not their typical frequency.

Amounts are BB. “To” means the total committed on that street. Parentheses give the model's probability of the exact action it sampled. Each pot is measured at the start of the street. Hero raises to 2 BB with greater than 99.9% probability in all four replays.

### Random · Hero loses 12.5 BB

| Street | Pot | Actions in order |
|---|---:|---|
| Preflop | 1.5 | Hero raises to 2. Random raises to 5. Hero calls 3 (85.2%). |
| Flop · 4♦ 7♦ 5♥ | 10 | Random checks. Hero checks (71.0%). |
| Turn · 3♦ | 10 | Random bets 7.5. Hero calls 7.5 (28.1%). |
| River · T♣ | 25 | Random bets 50. Hero folds (98.6%). |

**Player review.** The preflop call keeps a playable ace in position. Checking the flop realizes equity cheaply. On the turn a two or six completes a straight and another diamond makes a flush, though some outs can lose to higher flushes. Hero also beats some unpaired hands already. The call costs 7.5 to contest 25, a 30% immediate threshold. The model preferred folding 69.2% of the time. That looks cautious against a player whose bets provide no evidence of strength.

Across all 45,540 possible opponent-hand and river combinations, Hero has **46.5% turn equity** if both players reach showdown. Future bets can keep Hero from realizing all of it. The comparison with 30% supports taking the draw seriously without proving that calling is optimal.

The river misses. Calling 50 to contest 125 requires 40%. Of 990 possible unseen hands, Hero beats 210 and ties nine, giving (210 + 4.5) / 990 = 21.7%. A call loses about 22.9 BB on average compared with folding. The actual opponent happened to have queen-high. Judging the fold solely by the revealed cards would penalize a profitable decision.

### Tight · Hero wins 2 BB

| Street | Pot | Actions in order |
|---|---:|---|
| Preflop | 1.5 | Hero raises to 2. Tight calls 1. |
| Flop · 4♦ 7♦ 5♥ | 4 | Tight checks. Hero checks (34.2%). |
| Turn · 3♦ | 4 | Tight checks. Hero checks (38.8%). |
| River · T♣ | 4 | Tight checks. Hero checks (38.2%). Ace-high beats queen-high. |

**Player review.** Checking back the river is sensible. Few worse hands can call, and a check wins against missed overcards. The policy actually favors a 2 BB river bet about 61.8% of the time. That bet could fold out a better ace or small pair, but would need enough such folds to justify turning showdown value into a bluff. The winning check alone does not validate the usual line.

### Loose · Hero wins 4 BB

| Street | Pot | Actions in order |
|---|---:|---|
| Preflop | 1.5 | Hero raises to 2. Loose calls 1. |
| Flop · 4♦ 7♦ 5♥ | 4 | Loose checks. Hero bets 2 (65.8%). Loose calls 2. |
| Turn · 3♦ | 8 | Loose checks. Hero bets 4 (18.5%). Loose folds. |

**Player review.** The flop bet can deny equity to two overcards. The turn is a credible semi-bluff with straight and flush possibilities. Checking behind was also attractive and had 65.8% probability. The opponent folded a worse hand, so the payoff came from taking the pot immediately. A player who calls often makes bluffing less attractive.

**Why the flop differed.** The tight and loose histories were identical up to the first flop check. Both produced the same 65.8% half-pot bet probability and 34.2% check probability. The sampled actions differed by chance. There is no evidence of opponent recognition here.

### Bluff · Hero loses 2 BB

| Street | Pot | Actions in order |
|---|---:|---|
| Preflop | 1.5 | Hero raises to 2. Bluff calls 1. |
| Flop · 4♦ 7♦ 5♥ | 4 | Bluff leads for 3. Hero folds (33.9%). |

**Player review.** The opponent held queen-high with no diamond and estimated its own equity at 33.6% against a random hand. A low-equity lead succeeded. Hero needed 30% immediate equity to call, with two streets of potential bets remaining. Ace-high, a six for a straight and backdoor diamonds make a call appealing against frequent bluffs. The policy favored calling (56.3%) and raised about 9.8%. The fold is defensible against a stronger range, but gives up the best hand here. The aggregate bluff matchup remains inconclusive.

## Opening range

![Probability of continuing as the first player to act](opening.png)

The chart follows Figure 6 of the supplied AlphaHoldem paper. Each cell averages one minus the masked fold probability across all legal suit combinations. The overall **91.74%** continuation rate weights all 1,326 combinations equally. The button raises to 2 BB on 91.736% of deals and almost never limps. This makes the opening size highly predictable.

The model continues with 3-2 offsuit only 3.94% of the time versus 33.72% suited. It treats 7-2 suited and offsuit almost identically at 9.87%. The network pools suit features after a short convolution across adjacent ranks. Widely separated ranks can lose information about sharing a suit, which helps explain the repeated values. [Full probabilities for all 169 classes](opening.csv)

## Loss over training

![Imitation, total PPO, actor and critic losses](loss.png)

Imitation cross-entropy fell from 0.916 to 0.537 over seven epochs. The original PPO logs lacked losses. Replaying each stage from its saved initialization with the original seed and settings reproduced all six best and final checkpoint tensors exactly. The chart uses the measured replay losses, averaged over both optimization passes by minibatch size.

The first 60 iterations used historical self-play. Iterations 61–105 added randomized shove opponents every third batch. Iterations 106–165 used them every second batch. Each iteration covers 1,024 hands. The total objective is policy loss plus half the clipped-target value loss minus 0.005 times entropy. The orange spikes line up with the pressure batches and are largely driven by value loss. The changing mix of opponents makes a single downward trend a poor measure of playing strength.

## Audit trail

Run the following from the AlphaHoldem directory with the project dependencies and Matplotlib installed.

~~~powershell
python replay_losses.py
python scenarios.py
python figures.py
python render_report.py
~~~

[Simulation code](../scenarios.py) · [Paired profits in BB](pairs.csv) · [Training replay log](../replay.log) · [Hybrid metrics](replay/hybrid/metrics.csv) · [Robust metrics](replay/robust/metrics.csv) · [Extended metrics](replay/extended/metrics.csv)

The first 300 button deals per style include hidden cards for review, pre-action pots, legal-action probabilities and sampled choices. Open record 30 in [Random](Random.json), [Tight](Tight.json), [Loose](Loose.json) or [Bluff](Bluff.json). The probability vector follows fold, check, call, half pot, three-quarter pot, pot, 1.5 pots, two pots and all-in. Suit codes c, d, h and s denote clubs, diamonds, hearts and spades.
