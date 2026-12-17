"""Read reverse-blind ACPC matches. The second listed player is SB."""
import re
from pathlib import Path
import numpy as np
from game import Table, STACK

CARDS = {r+s: 13*i+j for i,s in enumerate("cdhs") for j,r in enumerate("23456789TJQKA")}


def examples(path):
    deals, seats, lines, payouts = [], [], [], []
    for line in path.read_text().splitlines():
        if not line.startswith("STATE:"):
            continue
        _, _, moves, cards, result, names = line.split(":")
        ids = [CARDS[c] for c in re.findall(r"[2-9TJQKA][cdhs]", cards)]
        deals.append(ids[2:4]+ids[:2]+ids[4:]+[-1]*(9-len(ids)))
        seats.append(int(names.startswith("Slumbot")))
        payouts.append(int(result.split("|")[1]))
        lines.append([int(a[1:]) if a.startswith("r") else -int(a=="f")
                      for a in re.findall(r"r\d+|c|f", moves)])
    actions = np.zeros((len(lines), max(map(len, lines))), int)
    for j, line in enumerate(lines):
        actions[j, :len(line)] = line
    t = Table(np.array(deals))
    seats = np.array(seats)
    k = 0
    while len(t.live):
        i = t.live
        raw = actions[i, k]
        m, sizes = t.options()
        distance = abs(np.column_stack((sizes, np.full(len(i), STACK))) - raw[:, None])
        distance[~m[:, 3:]] = 100000
        a = np.where(raw < 0, 0, np.where(raw == 0, 1+m[:, 2].astype(int),
                                          3+distance.argmin(1)))
        use = seats[i] == t.actor[i]
        if use.any():
            yield tuple(x[use] for x in (*t.observe(m), a))
        t.step(a, m, sizes, raw)
        k += 1
    assert np.array_equal(t.pay, payouts), path


def dataset(count, root=Path("../logs_2pn_2017/logs_2pn_2017")):
    # Distinct match numbers avoid duplicate deals across opponents.
    files = sorted(root.glob("*Slumbot*.0.log"))
    pool = {}
    for path in files:
        pool.setdefault(path.name.split(".")[-3], []).append(path)
    rng = np.random.default_rng(192)
    if len(pool) < count:
        raise ValueError(f"Need {count} unique Slumbot matches in {root}")
    chunks = []
    for matches in list(pool.values())[:count]:
        path = matches[rng.integers(len(matches))]
        chunks.extend(examples(path))
    return tuple(np.concatenate(x) for x in zip(*chunks))


if __name__ == "__main__":
    print([x.shape for x in dataset(3)])
