"""Batched 50/100 HUNL. Seat 0 is the button. Card id = suit * 13 + rank."""
import numpy as np
from numba import njit

STACK = 20000
SIZES = np.array([.5, .75, 1., 1.5, 2.])
PUBLIC = np.array([0, 3, 4, 5])


@njit(cache=True)
def rank7(cards):
    # Category followed by five base-15 tie breakers, highest first.
    counts = np.zeros(15, np.int32)
    suits = np.zeros((4, 15), np.int32)
    for c in cards:
        r = c % 13 + 2
        counts[r] += 1
        suits[c // 13, r] = 1
    straight = flush = 0
    for i in range(5):
        row = counts if i == 4 else suits[i]
        row[1] = row[14]
        run = n = code = 0
        for r in range(14, 0, -1):
            if row[r]:
                run += 1
                if r >= 2 and n < 5:
                    code = code * 15 + r
                    n += 1
                if run == 5:
                    if i < 4:
                        return 8 * 15**5 + r + 4
                    straight = r + 4
                    break
            else:
                run = 0
        if i < 4 and n == 5:
            flush = code
    quad = trips = pair = second = 0
    for r in range(14, 1, -1):
        if counts[r] == 4:
            quad = r
        elif counts[r] == 3 and not trips:
            trips = r
        elif counts[r] >= 2:
            if not pair:
                pair = r
            elif not second:
                second = r
    if quad:
        cat, code, need = 7, quad, 1
    elif trips and pair:
        return 6 * 15**5 + trips * 15 + pair
    elif flush:
        return 5 * 15**5 + flush
    elif straight:
        return 4 * 15**5 + straight
    elif trips:
        cat, code, need = 3, trips, 2
    elif second:
        cat, code, need = 2, pair * 15 + second, 1
    elif pair:
        cat, code, need = 1, pair, 3
    else:
        cat, code, need = 0, 0, 5
    for r in range(14, 1, -1):
        if counts[r] and r != quad and (quad or (r != trips and r != pair and r != second)):
            code = code * 15 + r
            need -= 1
            if not need:
                break
    return cat * 15**5 + code


@njit(cache=True)
def winners(deals):
    out = np.empty(len(deals), np.int32)
    for i, d in enumerate(deals):
        a = rank7(np.concatenate((d[:2], d[4:])))
        b = rank7(d[2:])
        out[i] = (a > b) - (a < b)
    return out


def deal(rng, n):
    return rng.random((n, 52)).argsort(axis=1)[:, :9]


class Table:
    def __init__(self, deals):
        self.deals = deals
        n = len(deals)
        self.put = np.tile([50, 100], (n, 1))
        self.street, self.pos, self.actor, self.pay = np.zeros((4, n), dtype=int)
        self.minimum = np.full(n, 100)
        self.hist = np.zeros((n, 24, 4, 9), np.uint8)
        self.live = np.arange(n)

    def options(self):
        i = self.live
        p = self.actor[i]
        own, opp = self.put[i, p], self.put[i, 1-p]
        facing = own < opp
        # Raise increment is a fraction of the pot after matching.
        sizes = opp[:, None] + np.rint(2 * opp[:, None] * SIZES).astype(int)
        raises = (sizes < STACK) & (sizes >= (opp + self.minimum[i])[:, None])
        mask = np.column_stack((facing, ~facing, facing, raises, opp < STACK))
        return mask, sizes

    def observe(self, mask):
        i = self.live
        p = self.actor[i]
        st = self.street[i]
        cards = np.zeros((len(i), 6, 52), np.uint8)
        rows = np.arange(len(i))
        for k in range(7):
            if k < 2:
                c = self.deals[i, 2*p+k]
                cards[rows, 0, c] = cards[rows, 5, c] = 1
            else:
                ok = PUBLIC[st] > k-2
                r = rows[ok]
                c = self.deals[i[ok], k+2]
                cards[r, max(1, k-3), c] = cards[r, 4, c] = cards[r, 5, c] = 1
        h = self.hist[i]
        h[rows, st*6 + np.minimum(self.pos[i], 5), 3] = mask
        return cards.reshape(-1, 6, 4, 13), h, mask

    def step(self, action, mask, sizes, exact=None):
        i = self.live
        p = self.actor[i]
        rows = np.arange(len(i))
        assert mask[rows, action].all()
        # Keep the most recent six decisions on unusually long streets.
        overflow = i[self.pos[i] >= 6]
        for j in overflow:
            start = self.street[j]*6
            self.hist[j, start:start+5] = self.hist[j, start+1:start+6].copy()
            self.hist[j, start+5] = 0
        slot = self.street[i]*6 + np.minimum(self.pos[i], 5)
        self.hist[i, slot, 3] = mask
        self.hist[i, slot, p, action] = self.hist[i, slot, 2, action] = 1
        opp = self.put[i, 1-p]
        target = np.where(action == 8, STACK, sizes[rows, np.clip(action-3, 0, 4)])
        if exact is not None:
            target = exact
        raise_ = action >= 3
        fold = action == 0
        self.pay[i[fold]] = ((2*p-1)*self.put[i, p])[fold]
        self.put[i, p] = np.where(fold, self.put[i, p], np.where(raise_, target, opp))
        self.minimum[i[raise_]] = (target-opp)[raise_]
        close = ~fold & ~raise_ & (self.pos[i] > 0)
        show = close & ((opp == STACK) | (self.street[i] == 3))
        j = i[show]
        if len(j):
            self.pay[j] = winners(self.deals[j]) * opp[show]
        self.actor[i] = 1-p
        self.pos[i] += 1
        j = i[close & ~show]
        self.street[j] += 1
        self.pos[j] = 0
        self.actor[j] = 1
        self.minimum[j] = 100
        self.live = i[~(fold | show)]
