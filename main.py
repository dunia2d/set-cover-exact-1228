"""Exact minimum set cover, solved fast.

Method per instance:
  * bitmask subsets (Python ints), dedupe, drop dominated subsets,
    take essential subsets (an element in exactly one subset) repeatedly;
  * relabel elements by increasing degree so the lowest set bit of the
    uncovered mask is a minimum-degree element (cheap branching/packing);
  * dual weights from a primal-dual pass (raise weights of uncovered
    elements at rate 1/degree until a subset is tight): the weights are
    dual feasible, so ceil(sum of weights of uncovered elements) is a
    lower bound, evaluated with 10-bit chunk tables;
  * upper bound from greedy variants (plain, weight-guided, and a few
    deterministic randomized restarts);
  * decision DFS for k = lower bound, lower bound + 1, ... with bounds
    from the dual weights, a greedy element packing, the best single
    gain and the sum of the k largest gains, plus a transposition table
    of uncovered masks already proven impossible for a given k.
The first k that admits a cover is the exact minimum.
"""
import os
import sys

sys.setrecursionlimit(10000)


def pd_weights(U, subs, elem, deg, power=1.0):
    """Dual-feasible weights via the primal-dual raising process."""
    y = [0.0] * U
    covered = [False] * U
    load = [0.0] * len(subs)
    left = U
    r = [1.0 / (deg[e] ** power) if deg[e] else 1.0 for e in range(U)]
    while left:
        best = -1
        bestdt = 1e18
        rate_sum = [0.0] * len(subs)
        for i, s in enumerate(subs):
            rs = 0.0
            for e in s:
                if not covered[e]:
                    rs += r[e]
            rate_sum[i] = rs
            if rs > 0:
                dt = (1.0 - load[i]) / rs
                if dt < bestdt:
                    bestdt = dt
                    best = i
        if best < 0:
            break
        if bestdt > 0:
            for e in range(U):
                if not covered[e]:
                    y[e] += r[e] * bestdt
            for i in range(len(subs)):
                if rate_sum[i]:
                    load[i] += bestdt * rate_sum[i]
        for e in subs[best]:
            if not covered[e]:
                covered[e] = True
                left -= 1
    return y


def solve_inst(U, masks):
    full = (1 << U) - 1
    masks = list({m for m in masks if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    # Drop dominated subsets (subset of another subset).
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        for k in kept:
            if m & k == m:
                break
        else:
            kept.append(m)
    masks = kept
    # Essential subsets.
    taken = 0
    unc0 = full
    while True:
        cnt = {}
        who = {}
        for i, m in enumerate(masks):
            mm = m & unc0
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                cnt[e] = cnt.get(e, 0) + 1
                who[e] = i
                mm ^= b
        ess = {who[e] for e, c in cnt.items() if c == 1}
        if not ess:
            break
        for i in ess:
            taken += 1
            unc0 &= ~masks[i]
        if not unc0:
            return taken
        masks = [m for i, m in enumerate(masks) if i not in ess]
    masks = list({m & unc0 for m in masks if m & unc0})
    # Relabel elements by increasing degree.
    deg = [0] * U
    for m in masks:
        mm = m
        while mm:
            b = mm & -mm
            deg[b.bit_length() - 1] += 1
            mm ^= b
    order = sorted(range(U), key=lambda e: deg[e])
    newpos = [0] * U
    for np_, e in enumerate(order):
        newpos[e] = np_

    def relabel(m):
        r = 0
        while m:
            b = m & -m
            r |= 1 << newpos[b.bit_length() - 1]
            m ^= b
        return r

    masks = [relabel(m) for m in masks]
    unc0 = relabel(unc0)
    masks.sort(key=lambda m: -m.bit_count())
    subs = []
    elem = [[] for _ in range(U)]
    co = [0] * U
    for i, m in enumerate(masks):
        s = []
        mm = m
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            s.append(e)
            elem[e].append(i)
            co[e] |= m
            mm ^= b
        subs.append(s)
    deg = [len(elem[e]) for e in range(U)]
    # Dual weights, scaled to integers (floor keeps every subset load <= Q).
    y = pd_weights(U, subs, elem, deg)
    y2 = pd_weights(U, subs, elem, deg, 0.5)
    if sum(y2) > sum(y):
        y = y2
    Q = 4096
    w = [int(y[e] * Q) for e in range(U)]
    tables = []
    for c in range(0, U, 10):
        tab = [0] * 1024
        for x in range(1, 1024):
            b = x & -x
            e = c + b.bit_length() - 1
            tab[x] = tab[x ^ b] + (w[e] if e < U else 0)
        tables.append(tab)
    while len(tables) < 4:
        tables.append([0] * 1024)
    t0, t1, t2, t3 = tables[:4]

    def wsum(x):
        return (t0[x & 1023] + t1[(x >> 10) & 1023]
                + t2[(x >> 20) & 1023] + t3[(x >> 30) & 1023])

    # Upper bounds: greedy variants.
    unc = unc0
    ub = 0
    while unc:
        best = max(masks, key=lambda m: (m & unc).bit_count())
        unc &= ~best
        ub += 1
    unc = unc0
    c = 0
    while unc:
        best = max(masks, key=lambda m: wsum(m & unc))
        unc &= ~best
        c += 1
    if c < ub:
        ub = c
    seed = 1234567
    for _ in range(6):
        unc = unc0
        c = 0
        while unc:
            gains = [(m & unc).bit_count() for m in masks]
            top = sorted(range(len(masks)), key=lambda i: -gains[i])[:3]
            seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
            pick = masks[top[seed % len(top)]]
            if not (pick & unc):
                pick = masks[top[0]]
            unc &= ~pick
            c += 1
        if c < ub:
            ub = c

    fail = {}

    def dfs(unc, k):
        if not unc:
            return True
        if k == 1:
            for m in masks:
                if m & unc == unc:
                    return True
            return False
        f = fail.get(unc)
        if f is not None and f >= k:
            return False
        if wsum(unc) > k * Q:
            if f is None or k > f:
                fail[unc] = k
            return False
        pu = unc
        c = 0
        while pu:
            c += 1
            if c > k:
                break
            pu &= ~co[(pu & -pu).bit_length() - 1]
        if c > k:
            if f is None or k > f:
                fail[unc] = k
            return False
        pc = unc.bit_count()
        need = -(-pc // k)
        ok = False
        for m in masks:
            if (m & unc).bit_count() >= need:
                ok = True
                break
        if not ok:
            if f is None or k > f:
                fail[unc] = k
            return False
        gains = sorted(((m & unc).bit_count() for m in masks), reverse=True) if pc > 6 * k else []
        if gains and sum(gains[:k]) < pc:
            if f is None or k > f:
                fail[unc] = k
            return False
        e = (unc & -unc).bit_length() - 1
        cands = [masks[i] for i in elem[e]]
        cands.sort(key=lambda m: -(m & unc).bit_count())
        for m in cands:
            if dfs(unc & ~m, k - 1):
                return True
        if f is None or k > f:
            fail[unc] = k
        return False

    # Root lower bound: dual weights and packing.
    pu = unc0
    pack = 0
    while pu:
        pack += 1
        pu &= ~co[(pu & -pu).bit_length() - 1]
    lo = max(-(-wsum(unc0) // Q), pack)
    ans = ub
    for k in range(lo, ub):
        if dfs(unc0, k):
            ans = k
            break
    return taken + ans


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return b""
    idx = 1
    out = []
    for _ in range(nums[0]):
        U, M = nums[idx], nums[idx + 1]
        idx += 2
        masks = []
        for _ in range(M):
            k = nums[idx]
            idx += 1
            m = 0
            for e in nums[idx:idx + k]:
                m |= 1 << e
            idx += k
            masks.append(m)
        out.append(str(solve_inst(U, masks)))
    return ("\n".join(out) + "\n").encode()


def main():
    in_dir = "/input"
    name = None
    try:
        for fn in os.listdir(in_dir):
            if fn.endswith(".in"):
                name = fn
                break
    except OSError:
        name = None
    if name is not None:
        with open(os.path.join(in_dir, name), "rb") as fh:
            data = fh.read()
        result = solve(data)
        os.makedirs("/output", exist_ok=True)
        with open(os.path.join("/output", name[:-3] + ".out"), "wb") as fh:
            fh.write(result)
    else:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
