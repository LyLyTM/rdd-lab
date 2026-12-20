"""Exact small-scale simulation of relaxed decision diagram (RDD)
compilation and ranking-policy learning, after Ben Mhamed et al.,
"Learning to compile relaxed decision diagrams by optimizing the
bound" (arXiv:2612.28741, submitted 2026-12-17).

The paper studies the traveling salesman problem with a drone
(TSP-D).  This lab deliberately simplifies to the plain TSP so that
every quantity the paper can only estimate at scale -- the optimum,
the exact cost-to-go of every state, the backward value of every
relaxed node -- is computable exactly here (Held-Karp DP, integer
distances).  The mechanism under study is preserved faithfully:

* states are (served set, last city), layered by |served|;
* states may merge only inside a bucket (same last city, the plain
  TSP analogue of the paper's (i_c, i_t) bucket);
* merging intersects the served sets (the most permissive value of
  the state component), so the shortest root-to-terminal path of the
  compiled diagram is a valid lower bound for *every* ranking rule
  (the paper's Proposition 1);
* width allocation follows the paper's Algorithm 1: one node is
  reserved per non-empty bucket, candidates are scanned in
  increasing score, the last not-yet-kept member of a bucket costs
  nothing (it takes the reserved node), each bucket's remainder
  collapses into its reserved node, layer size is max(W, #buckets);
* the score is f + h with h a table over (layer, bucket) -- constant
  inside a bucket, so h acts only through the allocation of spare
  width across buckets -- or, in the per-state variant, a function
  of the full state;
* h_0 is the coarse cost-to-go from a width-one (per bucket)
  backward pass that ignores the served set;
* imitation targets are exact cost-to-go values or backward values
  of a wider relaxed diagram, aggregated per bucket by minimum or
  mean, fitted by ridge regression on bucket features;
* the learned policy is a linear correction h_theta = h_0 +
  L * theta . phi(bucket) trained directly on the compiled bound by
  a (1+1) evolution strategy -- no targets, no solved instances.

Distances are integers (rounded Euclidean, or directed variants), so
bounds, optima and gaps are exact rational numbers.  Only the ridge
fit and the evolution strategy use floats.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations

# ----------------------------------------------------------------------
# Instances
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class Instance:
    """TSP instance: depot 0, customers 1..n, integer distances."""

    n: int
    dist: tuple  # (n+1) x (n+1) tuple of tuples of int
    coords: tuple = ()  # (x, y) per node incl. depot, may be empty
    family: str = "uniform"
    seed: int = 0

    def d(self, i: int, j: int) -> int:
        return self.dist[i][j]

    @property
    def scale(self) -> float:
        """L: median positive distance entry (paper, Section 3.1)."""
        vals = sorted(
            self.dist[i][j]
            for i in range(self.n + 1)
            for j in range(self.n + 1)
            if i != j and self.dist[i][j] > 0
        )
        return float(vals[len(vals) // 2]) if vals else 1.0


def _rounded_euclidean(coords):
    m = len(coords)
    return tuple(
        tuple(
            int(round(math.hypot(coords[i][0] - coords[j][0],
                                 coords[i][1] - coords[j][1])))
            for j in range(m)
        )
        for i in range(m)
    )


def make_instance(n, seed=0, family="uniform", alpha_asym=0.0):
    """Generate an instance from one of the paper's families (App. B)
    plus structured controls.

    uniform:      customers U[0,100]^2, depot U[0,1]^2 (corner depot).
    centre:       customers and depot ~ N(0, 50^2) (single-centre).
    clustered:    customers in 3 Gaussian clusters, depot at origin.
    grid:         customers on a jittered grid, depot at a corner.
    circle:       customers on a circle, depot at centre.
    line:         customers on a line segment, depot at one end.
    asymmetric:   uniform coordinates, directed distances perturbed
                  by a seeded factor (Appendix T control).
    """
    rng = random.Random(f"{family}-{n}-{seed}")
    if family == "uniform" or family == "asymmetric":
        depot = (rng.random(), rng.random())
        pts = [(100 * rng.random(), 100 * rng.random()) for _ in range(n)]
    elif family == "centre":
        depot = (rng.gauss(0, 50), rng.gauss(0, 50))
        pts = [(rng.gauss(0, 50), rng.gauss(0, 50)) for _ in range(n)]
    elif family == "clustered":
        centres = [(20, 20), (80, 25), (50, 85)]
        depot = (0.0, 0.0)
        pts = []
        for i in range(n):
            cx, cy = centres[i % 3]
            pts.append((rng.gauss(cx, 6), rng.gauss(cy, 6)))
    elif family == "grid":
        side = math.ceil(math.sqrt(n))
        depot = (0.0, 0.0)
        pts = []
        for i in range(n):
            gx, gy = i % side, i // side
            pts.append((15 + 25 * gx + rng.uniform(-3, 3),
                        15 + 25 * gy + rng.uniform(-3, 3)))
    elif family == "circle":
        depot = (50.0, 50.0)
        pts = [
            (50 + 45 * math.cos(2 * math.pi * i / n),
             50 + 45 * math.sin(2 * math.pi * i / n))
            for i in range(n)
        ]
    elif family == "line":
        depot = (0.0, 0.0)
        pts = [(10.0 * (i + 1), 0.0) for i in range(n)]
        rng.shuffle(pts)
    else:
        raise ValueError(family)
    coords = tuple([depot] + pts)
    dist = _rounded_euclidean(coords)
    if family == "asymmetric":
        amp = alpha_asym if alpha_asym else 0.6
        dist = tuple(
            tuple(
                0 if i == j else max(
                    1, int(round(dist[i][j] * (1 + amp * rng.uniform(-1, 1))))
                )
                for j in range(n + 1)
            )
            for i in range(n + 1)
        )
    return Instance(n=n, dist=dist, coords=coords, family=family, seed=seed)


def instance_from_dist(dist, family="custom"):
    n = len(dist) - 1
    return Instance(n=n, dist=tuple(tuple(r) for r in dist), family=family)


# ----------------------------------------------------------------------
# Exact oracle: Held-Karp optimum and exact cost-to-go
# ----------------------------------------------------------------------


def exact_cost_to_go(inst):
    """h*(mask, last) for every mask containing last (last in 1..n).

    Returns dict (mask, last) -> int.  mask bit j-1 = customer j.
    """
    n, dist = inst.n, inst.dist
    full = (1 << n) - 1
    h = {}
    for last in range(1, n + 1):
        h[(full, last)] = dist[last][0]
    # decreasing popcount
    masks = sorted(range(full + 1), key=lambda m: -bin(m).count("1"))
    for mask in masks:
        if mask == full:
            continue
        for last in range(1, n + 1):
            if not (mask >> (last - 1)) & 1:
                continue
            best = None
            for j in range(1, n + 1):
                if (mask >> (j - 1)) & 1:
                    continue
                v = dist[last][j] + h[(mask | (1 << (j - 1)), j)]
                if best is None or v < best:
                    best = v
            h[(mask, last)] = best
    return h


def optimum(inst, hstar=None):
    if hstar is None:
        hstar = exact_cost_to_go(inst)
    return min(inst.dist[0][j] + hstar[(1 << (j - 1), j)]
               for j in range(1, inst.n + 1))


def optimum_dp(inst):
    """Forward Held-Karp optimum only (array DP, no cost-to-go
    table); usable to n=16+ where the dict table is heavy."""
    n, dist = inst.n, inst.dist
    size = 1 << n
    INF = 10 ** 18
    dp = [[INF] * (n + 1) for _ in range(size)]
    for j in range(1, n + 1):
        dp[1 << (j - 1)][j] = dist[0][j]
    for mask in range(size):
        row = dp[mask]
        for last in range(1, n + 1):
            cur = row[last]
            if cur == INF or not (mask >> (last - 1)) & 1:
                continue
            drow = dist[last]
            for j in range(1, n + 1):
                if not (mask >> (j - 1)) & 1:
                    nmask = mask | (1 << (j - 1))
                    v = cur + drow[j]
                    if v < dp[nmask][j]:
                        dp[nmask][j] = v
    full = size - 1
    return min(dp[full][last] + dist[last][0] for last in range(1, n + 1))


def brute_force_optimum(inst):
    from itertools import permutations

    best = None
    for perm in permutations(range(1, inst.n + 1)):
        cost = inst.dist[0][perm[0]] + inst.dist[perm[-1]][0]
        cost += sum(inst.dist[a][b] for a, b in zip(perm, perm[1:]))
        if best is None or cost < best:
            best = cost
    return best


def coarse_h0(inst):
    """Width-one (per bucket) backward pass ignoring the served set.

    H[n][last] = d(last, depot);  H[k][last] = min over j != last of
    d(last, j) + H[k+1][j].  Repeats are allowed, so this is a
    relaxation of every exact cost-to-go at layer k.  Returns a dict
    (k, last) -> int for k = 1..n, plus the arc count charged for
    the precompute (paper charges h_0's compilation, Section 6.1).
    """
    n, dist = inst.n, inst.dist
    H = {}
    for last in range(1, n + 1):
        H[(n, last)] = dist[last][0]
    arcs = n
    for k in range(n - 1, 0, -1):
        for last in range(1, n + 1):
            H[(k, last)] = min(
                dist[last][j] + H[(k + 1, j)]
                for j in range(1, n + 1) if j != last
            )
            arcs += n - 1
    return H, arcs


# ----------------------------------------------------------------------
# Relaxed decision diagram compilation
# ----------------------------------------------------------------------


@dataclass
class Node:
    mask: int      # served set (intersection for merged nodes)
    last: int
    f: int         # root distance (shortest path in compiled DD)
    merged: bool = False
    members: tuple = ()  # candidate (mask, last, f) merged into here


@dataclass
class Diagram:
    bound: int
    arcs: int
    layers: list          # list of list[Node], layer k = index k-1
    layer_arcs: list      # per layer: list of (src_idx, dst_idx, cost)
    exact_sets: list      # per layer: frozenset of (mask, last) kept exact
    alloc: list           # per layer: dict bucket -> #exact kept
    width: int


def allocate(candidates, scores, width, bucket_of):
    """Paper's Algorithm 1 (width allocation at one layer).

    candidates: list of (mask, last, f).  scores: parallel list.
    Returns (exact_indices set, remainder dict bucket -> [indices]).
    """
    buckets = {}
    for i, c in enumerate(candidates):
        buckets.setdefault(bucket_of(c), []).append(i)
    n_k = len(buckets)
    budget = max(width, n_k)
    used = n_k
    remaining = {b: len(v) for b, v in buckets.items()}
    order = sorted(range(len(candidates)), key=lambda i: (scores[i], i))
    exact = set()
    for i in order:
        b = bucket_of(candidates[i])
        cost = 0 if remaining[b] == 1 else 1
        if used + cost > budget:
            break
        exact.add(i)
        used += cost
        remaining[b] -= 1
    remainder = {}
    for b, idxs in buckets.items():
        rest = [i for i in idxs if i not in exact]
        if rest:
            remainder[b] = rest
    return exact, remainder


def compile_dd(inst, width, score_fn, bucket_fn=None, width_by_layer=None,
               track=True):
    """Compile a relaxed DD.

    score_fn(k, mask, last, f) -> score (lower kept exact first).
    bucket_fn(mask, last) -> bucket key; default bucket = last.
    width_by_layer: optional dict k -> width overriding `width`
    (for one-layer-restriction experiments).
    track=False skips member/exact-set bookkeeping (training loop);
    bound and arcs are identical.
    """
    n, dist = inst.n, inst.dist
    if bucket_fn is None:
        bucket_fn = lambda mask, last: last
    cand = {}
    for j in range(1, n + 1):
        cand[(1 << (j - 1), j)] = dist[0][j]
    arcs = n
    layers, layer_arcs, exact_sets, allocs = [], [], [], []
    bound = None
    for k in range(1, n + 1):
        cands = [(mask, last, f) for (mask, last), f in cand.items()]
        scores = [score_fn(k, mask, last, f) for mask, last, f in cands]
        w = width_by_layer.get(k, width) if width_by_layer else width
        exact_idx, remainder = allocate(cands, scores, w,
                                        lambda c: bucket_fn(c[0], c[1]))
        nodes = []
        for i in sorted(exact_idx):
            mask, last, f = cands[i]
            nodes.append(Node(mask, last, f, merged=False,
                              members=(cands[i],) if track else ()))
        for b, idxs in remainder.items():
            inter = cands[idxs[0]][0]
            for i in idxs[1:]:
                inter &= cands[i][0]
            last = cands[idxs[0]][1]
            fmin = min(cands[i][2] for i in idxs)
            if len({cands[i][1] for i in idxs}) > 1:
                # non-default bucketing mixing last cities: merged
                # node keeps the cheapest member's last city
                last = cands[min(idxs, key=lambda i: cands[i][2])][1]
            nodes.append(Node(
                inter, last, fmin, merged=len(idxs) > 1,
                members=tuple(cands[i] for i in idxs) if track else ()))
        layers.append(nodes)
        if track:
            exact_sets.append(frozenset(
                (cands[i][0], cands[i][1]) for i in exact_idx))
            alloc = {}
            for i in exact_idx:
                b = bucket_fn(cands[i][0], cands[i][1])
                alloc[b] = alloc.get(b, 0) + 1
            allocs.append(alloc)
        if k == n:
            bound = min(node.f + dist[node.last][0] for node in nodes)
            arcs += len(nodes)
            if track:
                layer_arcs.append([(i, -1, dist[node.last][0])
                                   for i, node in enumerate(nodes)])
            break
        next_cand = {}
        arc_list = []
        for src_i, node in enumerate(nodes):
            drow = dist[node.last]
            nmask_base = node.mask
            for j in range(1, n + 1):
                bit = 1 << (j - 1)
                if nmask_base & bit or j == node.last:
                    continue
                key = (nmask_base | bit, j)
                nf = node.f + drow[j]
                old = next_cand.get(key)
                if old is None or nf < old:
                    next_cand[key] = nf
                arcs += 1
                if track:
                    arc_list.append((src_i, key, drow[j]))
        if track:
            layer_arcs.append(arc_list)
        cand = next_cand
    return Diagram(bound=bound, arcs=arcs, layers=layers,
                   layer_arcs=layer_arcs, exact_sets=exact_sets,
                   alloc=allocs, width=width)


def backward_values(inst, diagram):
    """Backward value b(u) of every node: cheapest completion from u
    inside the compiled diagram.  Returns list per layer of lists."""
    n, dist = inst.n, inst.dist
    b_layers = [None] * n
    last_layer = diagram.layers[-1]
    b_layers[-1] = [dist[node.last][0] for node in last_layer]
    for k in range(n - 1, 0, -1):
        nodes = diagram.layers[k - 1]
        nxt = diagram.layers[k]
        # map successor candidate key -> node index in next layer
        key_to_node = {}
        for idx, node in enumerate(nxt):
            for (mask, last, _f) in node.members:
                key_to_node[(mask, last)] = idx
        b = []
        for node in nodes:
            best = None
            for j in range(1, n + 1):
                if (node.mask >> (j - 1)) & 1 or j == node.last:
                    continue
                nmask = node.mask | (1 << (j - 1))
                dst = key_to_node.get((nmask, j))
                if dst is None:
                    continue
                v = dist[node.last][j] + b_layers[k][dst]
                if best is None or v < best:
                    best = v
            b.append(best if best is not None else dist[node.last][0])
        b_layers[k - 1] = b
    return b_layers


def gap_points(bound, opt):
    """Relative gap in points, as in the paper: (UB-LB)/UB * 100,
    here with UB = exact optimum."""
    return Fraction(opt - bound, opt) * 100


# ----------------------------------------------------------------------
# Ranking rules
# ----------------------------------------------------------------------


def root_distance_score():
    return lambda k, mask, last, f: f


def table_score(table):
    """f + h(k, last) for a bucket table dict (k, last) -> number."""
    return lambda k, mask, last, f: f + table[(k, last)]


def exact_table(inst, hstar, agg="min"):
    """Aggregate exact cost-to-go per bucket (k, last) by min/mean.
    Mean is an exact Fraction."""
    n = inst.n
    vals = {}
    for (mask, last), v in hstar.items():
        k = bin(mask).count("1")
        vals.setdefault((k, last), []).append(v)
    out = {}
    for key, vs in vals.items():
        out[key] = min(vs) if agg == "min" else Fraction(sum(vs), len(vs))
    return out


def relaxed_table(inst, width, agg="min", guide=None):
    """Backward values of a wider relaxed diagram, aggregated per
    bucket (k, last) by min/mean (the imitation target source)."""
    if guide is None:
        h0, _ = coarse_h0(inst)
        guide = table_score(h0)
    dd = compile_dd(inst, width, guide)
    b = backward_values(inst, dd)
    vals = {}
    for k, nodes in enumerate(dd.layers, start=1):
        for node, bv in zip(nodes, b[k - 1]):
            vals.setdefault((k, node.last), []).append(bv)
    out = {}
    for key, vs in vals.items():
        out[key] = min(vs) if agg == "min" else Fraction(sum(vs), len(vs))
    return out, dd


def self_guided(inst, width, rounds):
    """Self-guided f+h loop (Section 6.3): compile, take the
    diagram's own backward table (min aggregation) as the next h.
    Returns list of (bound, cumulative_arcs) per round; round 0 is
    f + h_0 with the h_0 precompute charged."""
    h0, h0_arcs = coarse_h0(inst)
    table = h0
    cum = h0_arcs
    out = []
    for _ in range(rounds + 1):
        dd = compile_dd(inst, width, table_score(table))
        cum += dd.arcs
        out.append((dd.bound, cum))
        b = backward_values(inst, dd)
        vals = {}
        for k, nodes in enumerate(dd.layers, start=1):
            for node, bv in zip(nodes, b[k - 1]):
                vals.setdefault((k, node.last), []).append(bv)
        table = {key: min(vs) for key, vs in vals.items()}
    return out


# ----------------------------------------------------------------------
# Features and the linear policy
# ----------------------------------------------------------------------


def bucket_features(inst, k, last, h0):
    """phi(k, last): bucket/instance features (paper Appendix F
    analogue; deliberately excludes the served set)."""
    n, dist = inst.n, inst.dist
    L = inst.scale
    row = [dist[last][j] for j in range(1, n + 1) if j != last]
    dmin, dmean, dmax = min(row), sum(row) / len(row), max(row)
    col = [dist[i][last] for i in range(1, n + 1) if i != last]
    cmin = min(col)
    coords = inst.coords
    if coords:
        xs = [c[0] for c in coords]
        ys = [c[1] for c in coords]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-9)
        x = (coords[last][0] - min(xs)) / span
        y = (coords[last][1] - min(ys)) / span
        cx = sum(xs[1:]) / n
        cy = sum(ys[1:]) / n
        dcent = math.hypot(coords[last][0] - cx, coords[last][1] - cy) / L
        ddepot_xy = math.hypot(coords[last][0] - coords[0][0],
                               coords[last][1] - coords[0][1]) / L
    else:
        x = y = dcent = ddepot_xy = 0.0
    h0v = h0[(k, last)]
    return [
        1.0,
        k / n,
        (n - k) / n,
        (k / n) ** 2,
        h0v / L,
        h0v / (L * max(1, n - k + 1)),
        dist[last][0] / L,
        dist[0][last] / L,
        dmin / L,
        dmean / L,
        dmax / L,
        dmin / dmean if dmean else 0.0,
        cmin / L,
        x,
        y,
        dcent,
        ddepot_xy,
        (n - k) * dmin / L,
    ]


N_FEATURES = 18


def state_features(inst, k, mask, last, h0):
    """Per-state extra features (paper's State class analogue)."""
    n, dist = inst.n, inst.dist
    L = inst.scale
    unserved = [j for j in range(1, n + 1) if not (mask >> (j - 1)) & 1]
    served = [j for j in range(1, n + 1) if (mask >> (j - 1)) & 1]
    if unserved:
        du = [dist[last][j] for j in unserved]
        umin, umean = min(du), sum(du) / len(du)
        near = sum(1 for v in du if v <= L) / len(du)
    else:
        umin = umean = near = 0.0
    if served:
        ds = [dist[last][j] for j in served]
        smean = sum(ds) / len(ds)
    else:
        smean = 0.0
    return [
        len(unserved) / n,
        umin / L,
        umean / L,
        near,
        smean / L,
        bin(mask).count("1") / n,
    ]


def policy_table(inst, theta, h0):
    """h_theta(k, last) = h_0 + L * theta . phi  (paper eq. 2)."""
    L = inst.scale
    out = {}
    for k in range(1, inst.n + 1):
        for last in range(1, inst.n + 1):
            phi = bucket_features(inst, k, last, h0)
            out[(k, last)] = h0[(k, last)] + L * sum(
                t * p for t, p in zip(theta, phi))
    return out


def policy_score(inst, theta, h0):
    table = policy_table(inst, theta, h0)
    return table_score(table)


def state_policy_score(inst, theta, theta_state, h0):
    L = inst.scale
    table = policy_table(inst, theta, h0)

    cache = {}

    def score(k, mask, last, f):
        key = (mask, last)
        extra = cache.get(key)
        if extra is None:
            phi = state_features(inst, k, mask, last, h0)
            extra = L * sum(t * p for t, p in zip(theta_state, phi))
            cache[key] = extra
        return f + table[(k, last)] + extra

    return score


# ----------------------------------------------------------------------
# Imitation: ridge fit to aggregated targets
# ----------------------------------------------------------------------


def _solve_linear(A, b):
    """Gaussian elimination with partial pivoting (floats)."""
    m = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(m):
        piv = max(range(col, m), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            continue
        M[col], M[piv] = M[piv], M[col]
        for r in range(m):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col] / M[col][col]
                for c in range(col, m + 1):
                    M[r][c] -= factor * M[col][c]
    return [M[i][m] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0
            for i in range(m)]


def ridge_fit(samples, lam=1.0):
    """samples: list of (phi, y).  Returns theta minimising
    sum (theta.phi - y)^2 + lam |theta|^2 (intercept unpenalised
    only through a small ridge on all coordinates)."""
    d = len(samples[0][0])
    A = [[0.0] * d for _ in range(d)]
    b = [0.0] * d
    for phi, y in samples:
        for i in range(d):
            b[i] += phi[i] * y
            for j in range(d):
                A[i][j] += phi[i] * phi[j]
    for i in range(d):
        A[i][i] += lam
    return _solve_linear(A, b)


def imitation_theta(train_insts, target_fn, lam=1.0):
    """Fit theta so h_theta imitates target tables.

    target_fn(inst) -> table dict (k, last) -> value.
    Target for the correction: (target - h_0) / L.
    """
    samples = []
    for inst in train_insts:
        h0, _ = coarse_h0(inst)
        table = target_fn(inst)
        L = inst.scale
        for k in range(1, inst.n + 1):
            for last in range(1, inst.n + 1):
                if (k, last) not in table:
                    continue
                phi = bucket_features(inst, k, last, h0)
                y = float(table[(k, last)] - h0[(k, last)]) / L
                samples.append((phi, y))
    return ridge_fit(samples, lam=lam)


# ----------------------------------------------------------------------
# Direct bound training: (1+1) evolution strategy
# ----------------------------------------------------------------------


def mean_gap(insts, opts, width, score_fn_of_inst):
    total = Fraction(0)
    for inst, opt in zip(insts, opts):
        dd = compile_dd(inst, width, score_fn_of_inst(inst))
        total += gap_points(dd.bound, opt)
    return total / len(insts)


def train_on_bound(train_insts, train_opts, width, theta0=None,
                   steps=120, sigma0=0.1, seed=0, state_dim=0,
                   record=False):
    """(1+1)-ES on theta (plus optional per-state weights),
    minimising mean compiled gap on the training instances.
    Step size adapts by the one-fifth rule with a floor and
    re-inflation after repeated rejections (paper Section 5.2).
    Returns (theta, theta_state, history) where history is the
    best-so-far mean gap after each step (if record)."""
    rng = random.Random(seed)
    dim = N_FEATURES + state_dim
    theta = list(theta0) if theta0 is not None else [0.0] * N_FEATURES
    if state_dim:
        theta = theta + [0.0] * state_dim
    h0s = [coarse_h0(inst)[0] for inst in train_insts]

    def objective(th):
        total = 0.0
        for inst, opt, h0 in zip(train_insts, train_opts, h0s):
            if state_dim:
                sf = state_policy_score(inst, th[:N_FEATURES],
                                        th[N_FEATURES:], h0)
            else:
                sf = policy_score(inst, th, h0)
            dd = compile_dd(inst, width, sf, track=False)
            total += float(gap_points(dd.bound, opt))
        return total / len(train_insts)

    best = objective(theta)
    sigma = sigma0
    rejects = 0
    history = [best]
    for step in range(steps):
        cand = [t + sigma * rng.gauss(0, 1) for t in theta]
        val = objective(cand)
        if val < best - 1e-12:
            theta, best = cand, val
            sigma *= 1.3
            rejects = 0
        else:
            rejects += 1
            sigma *= 0.82
            if rejects >= 25:
                sigma = max(sigma, sigma0)
                rejects = 0
            sigma = max(sigma, 1e-4)
        history.append(best)
    return theta[:N_FEATURES], theta[N_FEATURES:], history


# ----------------------------------------------------------------------
# Bias measurement helpers (Section 4.1)
# ----------------------------------------------------------------------


def true_completion(inst, mask, last, steps_left):
    """Cheapest walk of exactly `steps_left` city moves from `last`,
    then return to depot, that visits every customer outside `mask`
    at least once (repeats allowed).  Exact DP over
    (mask, last, steps).  This is the true cost-to-go of a relaxed
    node whose served set is `mask` with `steps_left` layers left."""
    n, dist = inst.n, inst.dist
    full = (1 << n) - 1
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def go(m, cur, t):
        if t == 0:
            return dist[cur][0] if m == full else None
        best = None
        for j in range(1, n + 1):
            if j == cur:
                continue
            v = go(m | (1 << (j - 1)), j, t - 1)
            if v is not None:
                v += dist[cur][j]
                if best is None or v < best:
                    best = v
        return best

    return go(mask, last, steps_left)


def node_biases(inst, diagram):
    """For each node u of a compiled diagram: bias =
    min over members x of true_completion(x) - b(u), where b(u) is
    the diagram backward value.  Equation (3) of the paper predicts
    bias >= 0.  Returns list of dicts."""
    b = backward_values(inst, diagram)
    out = []
    for k, nodes in enumerate(diagram.layers, start=1):
        steps_left = inst.n - k
        for node, bv in zip(nodes, b[k - 1]):
            member_vals = []
            for (mask, last, _f) in node.members:
                v = true_completion(inst, mask, last, steps_left)
                if v is not None:
                    member_vals.append(v)
            if not member_vals:
                continue
            out.append({
                "layer": k,
                "group_size": len(node.members),
                "merged": node.merged,
                "bias": min(member_vals) - bv,
                "backward": bv,
                "min_member_true": min(member_vals),
                "mean_member_true": Fraction(sum(member_vals),
                                             len(member_vals)),
            })
    return out


def allocation_overlap(dd_a, dd_b):
    """Per-layer Jaccard overlap of exact sets and share of buckets
    whose exact-node count changed (paper Table 3 analogues)."""
    js, bs = [], []
    for ea, eb, aa, ab in zip(dd_a.exact_sets, dd_b.exact_sets,
                              dd_a.alloc, dd_b.alloc):
        union = ea | eb
        js.append(Fraction(len(ea & eb), len(union)) if union
                  else Fraction(1))
        buckets = set(aa) | set(ab)
        changed = sum(1 for b in buckets if aa.get(b, 0) != ab.get(b, 0))
        bs.append(Fraction(changed, len(buckets)) if buckets
                  else Fraction(0))
    return js, bs
