"""Exact minimum set cover for a batch of instances, least CPU.

Per instance: drop empty/duplicate/dominated subsets, renumber elements
so the rarest (smallest neighbourhood) come first, take a greedy cover
as an upper bound and subset-size / packing bounds as a lower bound,
then iterative-deepening DFS for a cover of lb, lb+1, ... subsets.
The DFS branches on the first uncovered element (a rarest one) over
the subsets covering it, disjointly: branch i takes subset i and
excludes the earlier ones, so no cover is searched twice.  Nodes are
pruned by a packing bound (uncovered elements no two of which share a
subset each need their own subset) and by the sum of the d largest
subset gains on the uncovered elements.
"""

import os
from heapq import nlargest


def solve_one(u, masks):
    full = (1 << u) - 1
    union = 0
    uniq = set()
    for m in masks:
        if m:
            uniq.add(m)
            union |= m
    if union != full:
        return -1

    # A subset of another subset is never needed in a minimum cover.
    cand = sorted(uniq, key=int.bit_count, reverse=True)
    sets = []
    for m in cand:
        for s in sets:
            if m & ~s == 0:
                break
        else:
            sets.append(m)
    if sets[0].bit_count() == u:
        return 1

    # Renumber elements by neighbourhood size (union of the subsets
    # containing the element), rarest first: the first uncovered bit is
    # then a good branch element and first-bit packing is strong.
    deg = [0] * u
    neigh0 = [0] * u
    for s in sets:
        m = s
        while m:
            b = m & -m
            e = b.bit_length() - 1
            deg[e] += 1
            neigh0[e] |= s
            m ^= b
    order = sorted(range(u), key=lambda e: (neigh0[e].bit_count(), deg[e]))
    pos = [0] * u
    for i, e in enumerate(order):
        pos[e] = i
    renumbered = []
    for s in sets:
        ns = 0
        m = s
        while m:
            b = m & -m
            ns |= 1 << pos[b.bit_length() - 1]
            m ^= b
        renumbered.append(ns)
    sets = renumbered

    elem_sets = [[] for _ in range(u)]  # element -> indices of subsets
    neigh = [0] * u
    for i, s in enumerate(sets):
        m = s
        while m:
            b = m & -m
            e = b.bit_length() - 1
            elem_sets[e].append(i)
            neigh[e] |= s
            m ^= b

    sizes = [s.bit_count() for s in sets]  # descending
    max_size = sizes[0]

    # Lower bound: largest subset sizes must add up to u; packing bound.
    total = 0
    lb = 0
    for sz in sizes:
        total += sz
        lb += 1
        if total >= u:
            break
    x = full
    pack = 0
    while x:
        pack += 1
        x &= ~neigh[(x & -x).bit_length() - 1]
    if pack > lb:
        lb = pack

    # Upper bound: greedy cover, plus a few tie-jittered greedy runs
    # (they sometimes reach the lower bound and skip the search).
    unc = full
    ub = 0
    while unc:
        gains = [(s & unc).bit_count() for s in sets]
        unc &= ~sets[gains.index(max(gains))]
        ub += 1
    if lb >= ub:
        return ub
    if u >= 24:
        for trial in range(4):
            jitter = [(((i + 1) * (trial + 3) * 2654435761) >> 8 & 1023)
                      / 1024 * 0.9 for i in range(len(sets))]
            unc = full
            c = 0
            while unc and c < ub:
                gains = [(s & unc).bit_count() + j
                         for s, j in zip(sets, jitter)]
                unc &= ~sets[gains.index(max(gains))]
                c += 1
            if not unc and c < ub:
                ub = c
                if lb >= ub:
                    return ub

    gain_delta = 3 * max_size

    def dfs(unc, d, pc, excl):
        # excl: bitmask of subset indices excluded by disjoint branching.
        while True:
            if not unc:
                return True
            if d == 0 or pc > d * max_size:
                return False
            e = (unc & -unc).bit_length() - 1
            branches = [i for i in elem_sets[e] if not (excl >> i) & 1]
            if not branches:
                return False
            if len(branches) == 1:  # forced subset
                s = sets[branches[0]]
                pc -= (s & unc).bit_count()
                unc &= ~s
                d -= 1
                continue
            break
        # Packing bound on the uncovered elements.
        x = unc
        pk = 0
        while x:
            pk += 1
            if pk > d:
                return False
            x &= ~neigh[(x & -x).bit_length() - 1]
        # The d largest gains (over all subsets: a relaxation, since
        # excluded subsets only make the true bound larger) must
        # reach the uncovered count.
        if pc > d * max_size - gain_delta:
            if sum(nlargest(d, [(s & unc).bit_count() for s in sets])) < pc:
                return False
        bl = [((sets[i] & unc).bit_count(), i) for i in branches]
        bl.sort(reverse=True)
        excl2 = excl
        for g, i in bl:
            if dfs(unc & ~sets[i], d - 1, pc - g, excl2):
                return True
            excl2 |= 1 << i
        return False

    for d in range(lb, ub):
        if dfs(full, d, u, 0):
            return d
    return ub


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    name = next(f for f in os.listdir(in_dir) if f.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    pos = 0
    t = nums[pos]
    pos += 1
    out = []
    for _ in range(t):
        u = nums[pos]
        m = nums[pos + 1]
        pos += 2
        masks = []
        for _ in range(m):
            k = nums[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << nums[pos]
                pos += 1
            masks.append(mask)
        out.append(str(solve_one(u, masks)))
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(out) + "\n")


main()
