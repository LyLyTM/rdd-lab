"""Benchmark 15 tables for rdd-lab (arXiv:2612.28741 simulation).

Main configuration: plain TSP, n=12 customers, width W=32, bucket =
last city.  Train on 8 uniform instances (seeds 100-107), test on
20 disjoint uniform instances (seeds 1000-1019).  Gaps are points
(OPT-LB)/OPT*100 against the exact Held-Karp optimum.
"""

import random
import statistics
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rdd_lab.core import (  # noqa: E402
    N_FEATURES,
    allocation_overlap,
    backward_values,
    bucket_features,
    coarse_h0,
    compile_dd,
    exact_cost_to_go,
    exact_table,
    gap_points,
    imitation_theta,
    make_instance,
    node_biases,
    optimum,
    optimum_dp,
    policy_score,
    policy_table,
    relaxed_table,
    root_distance_score,
    self_guided,
    table_score,
    train_on_bound,
)

T0 = time.time()
W = 32
N = 12


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def mean_gap(insts, opts, width, fn):
    return statistics.mean(
        float(gap_points(compile_dd(x, width, fn(x), track=False).bound, o))
        for x, o in zip(insts, opts))


def wins(insts, opts, width, fn_a, fn_b):
    """Instances where A's gap < B's gap."""
    w = 0
    for x, o in zip(insts, opts):
        ga = gap_points(compile_dd(x, width, fn_a(x), track=False).bound, o)
        gb = gap_points(compile_dd(x, width, fn_b(x), track=False).bound, o)
        w += ga < gb
    return w


# ---------------------------------------------------------------- setup
train = [make_instance(N, seed=100 + i) for i in range(8)]
train_opts = [optimum_dp(x) for x in train]
test = [make_instance(N, seed=1000 + i) for i in range(20)]
test_opts = [optimum_dp(x) for x in test]
test_hstar = [exact_cost_to_go(x) for x in test]
h0_of = {id(x): coarse_h0(x)[0] for x in train + test}


def h0(x):
    return h0_of.get(id(x)) or coarse_h0(x)[0]


def root_fn(x):
    return root_distance_score()


def round0_fn(x):
    return table_score(h0(x))


theta_ridge = imitation_theta(
    train, lambda x: relaxed_table(x, 2 * W, "min")[0])
log("setup done, ridge fitted")


def ridge_fn(x):
    return policy_score(x, theta_ridge, h0(x))


learned = []
histories = []
for seed in (1, 2, 3):
    th, _, hist = train_on_bound(train, train_opts, W,
                                 theta0=theta_ridge, steps=120, seed=seed)
    learned.append(th)
    histories.append(hist)
    log(f"learned seed {seed}: train gap {hist[0]:.2f} -> {hist[-1]:.2f}")
theta_zero, _, hist_zero = train_on_bound(
    train, train_opts, W, theta0=None, steps=120, seed=1)
log(f"learned from zero: train gap {hist_zero[0]:.2f} -> {hist_zero[-1]:.2f}")


def learned_fn(x, idx=0):
    return policy_score(x, learned[idx], h0(x))


def learned_mean_gap(insts, opts, width=W):
    return statistics.mean(
        mean_gap(insts, opts, width, lambda x, i=i: learned_fn(x, i))
        for i in range(3))


# ------------------------------------------------- 1. width ladder
print("\n== 1. Width ladder (n=12, 20 test): root / round0 / exact-min "
      "table / relaxed-2W-min table / ridge / learned ==")
for width in (12, 16, 24, 32, 48, 64, 96):
    row = [
        mean_gap(test, test_opts, width, root_fn),
        mean_gap(test, test_opts, width, round0_fn),
        statistics.mean(float(gap_points(
            compile_dd(x, width, table_score(exact_table(x, h, "min")),
                       track=False).bound, o))
            for x, o, h in zip(test, test_opts, test_hstar)),
        mean_gap(test, test_opts, width,
                 lambda x: table_score(relaxed_table(x, 2 * width, "min")[0])),
        mean_gap(test, test_opts, width, ridge_fn),
        learned_mean_gap(test, test_opts, width),
    ]
    print(f"  W={width:3d} " + " ".join(f"{v:6.2f}" for v in row))
log("table 1")

# ------------------------------------------------- 2. beta scaling of h
print("\n== 2. Score f + beta*h: how much cost-to-go should ranking "
      "use? (W=32) ==")
for name, table_of in (
        ("h0 coarse", lambda x, h: h0(x)),
        ("exact-min", lambda x, h: exact_table(x, h, "min")),
        ("exact-mean", lambda x, h: exact_table(x, h, "mean")),
        ("relaxed-2W-min", lambda x, h: relaxed_table(x, 2 * W, "min")[0])):
    vals = []
    for beta in (0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5):
        vals.append(statistics.mean(float(gap_points(
            compile_dd(x, W,
                       lambda k, m, l, f, t=table_of(x, h), b=beta:
                       f + b * float(t[(k, l)]), track=False).bound, o))
            for x, o, h in zip(test, test_opts, test_hstar)))
    print(f"  {name:16s} " + " ".join(f"{v:6.2f}" for v in vals)
          + "   (beta=0,.125,.25,.5,.75,1,1.5)")
log("table 2")

# ------------------------------------------------- 3. degraded h
print("\n== 3. Degrading h (Appendix D analogue, W=32) ==")
rng = random.Random(7)


def noisy_fn(level):
    def fn(x):
        base = h0(x)
        table = {key: v * (1 + level * rng.uniform(-1, 1))
                 for key, v in base.items()}
        return table_score(table)
    return fn


def shuffled_fn(x):
    base = h0(x)
    table = {}
    for k in range(1, x.n + 1):
        vals = [base[(k, l)] for l in range(1, x.n + 1)]
        rng.shuffle(vals)
        for l in range(1, x.n + 1):
            table[(k, l)] = vals[l - 1]
    return table_score(table)


def drop_last_fn(x):
    base = h0(x)
    table = {}
    for k in range(1, x.n + 1):
        avg = statistics.mean(base[(k, l)] for l in range(1, x.n + 1))
        for l in range(1, x.n + 1):
            table[(k, l)] = avg
    return table_score(table)


for name, fn in (("root distance (h=0)", root_fn),
                 ("round0 f+h0", round0_fn),
                 ("h0 + 10% noise", noisy_fn(0.10)),
                 ("h0 + 30% noise", noisy_fn(0.30)),
                 ("h0 + 100% noise", noisy_fn(1.0)),
                 ("h0 shuffled over buckets", shuffled_fn),
                 ("h0 averaged over last", drop_last_fn),
                 ("ridge imitation", ridge_fn)):
    print(f"  {name:26s} {mean_gap(test, test_opts, W, fn):6.2f}")
print(f"  {'learned (3 seeds)':26s} {learned_mean_gap(test, test_opts):6.2f}")
log("table 3")

# ------------------------------------------------- 4. bias, equation (3)
print("\n== 4. Relaxation bias b(u) vs min member true completion "
      "(eq. 3), wide DD W=64, n=9, 8 instances ==")
bias_rows = []
for i in range(8):
    x = make_instance(9, seed=3000 + i)
    dd = compile_dd(x, 64, table_score(coarse_h0(x)[0]))
    bias_rows += node_biases(x, dd)
print(f"  nodes={len(bias_rows)} bias>=0 everywhere: "
      f"{all(r['bias'] >= 0 for r in bias_rows)}")
for name, rows in (("singleton (exact) nodes",
                    [r for r in bias_rows if r["group_size"] == 1]),
                   ("merged nodes",
                    [r for r in bias_rows if r["group_size"] > 1])):
    if rows:
        print(f"  {name:24s} count={len(rows):5d} mean bias="
              f"{statistics.mean(r['bias'] for r in rows):7.2f} "
              f"max={max(r['bias'] for r in rows)}")
for lo, hi in ((1, 3), (4, 6), (7, 9)):
    rows = [r for r in bias_rows if lo <= r["layer"] <= hi]
    print(f"  layers {lo}-{hi}: mean bias "
          f"{statistics.mean(r['bias'] for r in rows):7.2f} "
          f"(merged share {statistics.mean(r['group_size'] > 1 for r in rows):.2f})")
merged = [r for r in bias_rows if r["group_size"] > 1]
if len(merged) > 2:
    xs = [r["group_size"] for r in merged]
    ys = [r["bias"] for r in merged]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    corr = (sum((a - mx) * (b - my) for a, b in zip(xs, ys))
            / (sum((a - mx) ** 2 for a in xs)
               * sum((b - my) ** 2 for b in ys)) ** 0.5)
    print(f"  corr(group size, bias) among merged nodes: {corr:+.3f}")
log("table 4")

# ------------------------------------------------- 5. target dispersion
print("\n== 5. Bucket target dispersion: exact mean-min and relaxed "
      "table error vs exact aggregates (n=12 test) ==")
for k in (2, 4, 6, 8, 10):
    disp, rel_err_min, rel_err_mean = [], [], []
    for x, h in zip(test, test_hstar):
        tmin = exact_table(x, h, "min")
        tmean = exact_table(x, h, "mean")
        trel = relaxed_table(x, 2 * W, "min")[0]
        for last in range(1, x.n + 1):
            disp.append(float(tmean[(k, last)] - tmin[(k, last)]))
            rel_err_min.append(float(trel[(k, last)] - tmin[(k, last)]))
            rel_err_mean.append(float(trel[(k, last)] - tmean[(k, last)]))
    print(f"  layer {k:2d}: mean-min={statistics.mean(disp):7.2f}  "
          f"relaxed-exactmin={statistics.mean(rel_err_min):+7.2f}  "
          f"relaxed-exactmean={statistics.mean(rel_err_mean):+7.2f}")
log("table 5")

# ------------------------------------------------- 6. imitation signals
print("\n== 6. Training signal (Table 1 analogue): policy fitted on "
      "train n=12, gap on test n=12 / transfer n=14 ==")
test14 = [make_instance(14, seed=1000 + i) for i in range(12)]
test14_opts = [optimum_dp(x) for x in test14]
signals = [
    ("none (round0)", None),
    ("exact min", lambda x: exact_table(x, exact_cost_to_go(x), "min")),
    ("exact mean", lambda x: exact_table(x, exact_cost_to_go(x), "mean")),
    ("relaxed 2W min", lambda x: relaxed_table(x, 2 * W, "min")[0]),
    ("relaxed 2W mean", lambda x: relaxed_table(x, 2 * W, "mean")[0]),
    ("relaxed 8W min", lambda x: relaxed_table(x, 8 * W, "min")[0]),
    ("relaxed 8W mean", lambda x: relaxed_table(x, 8 * W, "mean")[0]),
]
for name, target_fn in signals:
    if target_fn is None:
        fn = round0_fn
    else:
        theta = imitation_theta(train, target_fn)
        fn = lambda x, th=theta: policy_score(x, th, h0(x))
    print(f"  {name:18s} n=12 {mean_gap(test, test_opts, W, fn):6.2f}   "
          f"n=14 {mean_gap(test14, test14_opts, W, fn):6.2f}")
print(f"  {'bound (learned)':18s} n=12 {learned_mean_gap(test, test_opts):6.2f}   "
      f"n=14 {learned_mean_gap(test14, test14_opts):6.2f}")
log("table 6")

# ------------------------------------------------- 7. imitation data scale
print("\n== 7. More imitation data (relaxed 2W min target, n=10 "
      "train, test n=12): does bias wash out? ==")
test10 = test  # evaluate on main test set
for m in (4, 8, 16, 32, 64):
    insts = [make_instance(10, seed=500 + i) for i in range(m)]
    theta = imitation_theta(
        insts, lambda x: relaxed_table(x, 2 * W, "min")[0])
    fn = lambda x, th=theta: policy_score(x, th, h0(x))
    print(f"  train instances={m:3d}  test gap "
          f"{mean_gap(test10, test_opts, W, fn):6.2f}")
log("table 7")

# ------------------------------------------------- 8. direct training
print("\n== 8. Direct bound training: train-gap history and test gap "
      "by init/seed ==")
for seed, hist in zip((1, 2, 3), histories):
    marks = " ".join(f"{hist[s]:.2f}" for s in (0, 10, 30, 60, 120))
    print(f"  ridge init seed {seed}: train {marks}  "
          f"test {mean_gap(test, test_opts, W, lambda x, i=seed-1: learned_fn(x, i)):.2f}")
print(f"  zero init seed 1:  train "
      + " ".join(f"{hist_zero[s]:.2f}" for s in (0, 10, 30, 60, 120))
      + f"  test {mean_gap(test, test_opts, W, lambda x: policy_score(x, theta_zero, h0(x))):.2f}")
print(f"  ridge (no direct training): test "
      f"{mean_gap(test, test_opts, W, ridge_fn):.2f}   "
      f"learned wins vs ridge on "
      f"{wins(test, test_opts, W, lambda x: learned_fn(x, 0), ridge_fn)}/20")
# what theta learned: coefficient on h0 feature (index 4)
print(f"  theta[h0/L] ridge={theta_ridge[4]:+.3f} learned="
      + ",".join(f"{th[4]:+.3f}" for th in learned)
      + f"  |theta| ridge={sum(t*t for t in theta_ridge)**0.5:.2f} "
      f"learned={statistics.mean(sum(t*t for t in th)**0.5 for th in learned):.2f}")
log("table 8")

# ------------------------------------------------- 9. transfer
print("\n== 9. Frozen policy transfer: sizes and families "
      "(root / round0 / ridge / learned) ==")
for name, insts in (
        ("uniform n=10", [make_instance(10, seed=1000 + i) for i in range(15)]),
        ("uniform n=12", test),
        ("uniform n=14", test14),
        ("centre n=12", [make_instance(12, seed=1000 + i, family="centre")
                         for i in range(15)]),
        ("clustered n=12", [make_instance(12, seed=1000 + i, family="clustered")
                            for i in range(15)]),
        ("grid n=12", [make_instance(12, seed=1000 + i, family="grid")
                       for i in range(15)]),
        ("circle n=12", [make_instance(12, seed=1000 + i, family="circle")
                         for i in range(15)]),
        ("asymmetric n=12", [make_instance(12, seed=1000 + i,
                                           family="asymmetric")
                             for i in range(15)])):
    opts = [optimum_dp(x) for x in insts]
    print(f"  {name:18s} {mean_gap(insts, opts, W, root_fn):6.2f} "
          f"{mean_gap(insts, opts, W, round0_fn):6.2f} "
          f"{mean_gap(insts, opts, W, ridge_fn):6.2f} "
          f"{learned_mean_gap(insts, opts):6.2f}")
log("table 9")

# ------------------------------------------------- 10. per-state oracle
print("\n== 10. Per-state oracle lookup (Section 4.4 analogue, W=32; "
      "wide source W=64 not charged) ==")


def per_state_exact_fn(x):
    h = exact_cost_to_go(x)
    base = h0(x)
    return lambda k, m, l, f: f + h.get((m, l), base[(k, l)])


def per_state_relaxed_fn(x):
    dd = compile_dd(x, 2 * W, round0_fn(x))
    b = backward_values(x, dd)
    nodes_by = {}
    for k, nodes in enumerate(dd.layers, start=1):
        for node, bv in zip(nodes, b[k - 1]):
            nodes_by.setdefault((k, node.last), []).append((node.mask, bv))
    base = h0(x)

    def score(k, m, l, f):
        cand = [bv for (mask, bv) in nodes_by.get((k, l), [])
                if mask & ~m == 0]  # containing node: served subset
        return f + (min(cand) if cand else base[(k, l)])

    return score


for name, fn in (("bucket table relaxed-2W-min (charged table)",
                  lambda x: table_score(relaxed_table(x, 2 * W, "min")[0])),
                 ("per-state exact f+h*", per_state_exact_fn),
                 ("per-state relaxed containing-node", per_state_relaxed_fn),
                 ("root distance", root_fn),
                 ("round0", round0_fn)):
    print(f"  {name:44s} {mean_gap(test, test_opts, W, fn):6.2f}")
log("table 10")

# ------------------------------------------------- 11. allocation overlap
print("\n== 11. What the learned score moves (Table 3 analogue) + "
      "shuffle control ==")
for name, fn in (("root", root_fn), ("round0", round0_fn),
                 ("ridge", ridge_fn)):
    js, bs = [], []
    for x in test:
        dd_l = compile_dd(x, W, learned_fn(x, 0))
        dd_o = compile_dd(x, W, fn(x))
        j, b = allocation_overlap(dd_l, dd_o)
        js += [float(v) for v in j]
        bs += [float(v) for v in b]
    print(f"  learned vs {name:7s} Jaccard exact sets={statistics.mean(js):.3f} "
          f"buckets reallocated={statistics.mean(bs):.3f}")


def shuffled_learned_fn(x):
    table = policy_table(x, learned[0], h0(x))
    out = {}
    for k in range(1, x.n + 1):
        vals = [table[(k, l)] for l in range(1, x.n + 1)]
        rng.shuffle(vals)
        for l in range(1, x.n + 1):
            out[(k, l)] = vals[l - 1]
    return table_score(out)


print(f"  learned table shuffled within layer: gap "
      f"{mean_gap(test, test_opts, W, shuffled_learned_fn):.2f} "
      f"(learned {mean_gap(test, test_opts, W, lambda x: learned_fn(x, 0)):.2f}, "
      f"root {mean_gap(test, test_opts, W, root_fn):.2f})")
log("table 11")

# ------------------------------------------------- 12. self-guided + arcs
print("\n== 12. Self-guided f+h rounds and matched arcs (h0 charged) ==")
sg = [self_guided(x, W, rounds=5) for x in test]
for r in range(6):
    gap = statistics.mean(float(gap_points(rows[r][0], o))
                          for rows, o in zip(sg, test_opts))
    arcs = statistics.mean(rows[r][1] for rows in sg)
    print(f"  round {r}: gap {gap:6.2f}  cumulative arcs {arcs:9.0f}")
learned_arcs = statistics.mean(
    compile_dd(x, W, learned_fn(x, 0), track=False).arcs
    + coarse_h0(x)[1] for x in test)
print(f"  learned: gap {mean_gap(test, test_opts, W, lambda x: learned_fn(x, 0)):.2f}"
      f"  arcs (incl. h0) {learned_arcs:.0f}")
# root-distance width ladder, arcs vs gap, interpolate at learned arcs
ladder = []
for width in (16, 24, 32, 48, 64, 96, 128, 192):
    arcs = statistics.mean(
        compile_dd(x, width, root_fn(x), track=False).arcs for x in test)
    ladder.append((arcs, mean_gap(test, test_opts, width, root_fn)))
    print(f"  root W={width:3d}: arcs {arcs:9.0f} gap {ladder[-1][1]:6.2f}")
for (a1, g1), (a2, g2) in zip(ladder, ladder[1:]):
    if a1 <= learned_arcs <= a2:
        interp = g1 + (g2 - g1) * (learned_arcs - a1) / (a2 - a1)
        print(f"  root interpolated at learned arcs: gap {interp:.2f}")
log("table 12")

# ------------------------------------------------- 13. spare fraction
print("\n== 13. Fixed W=32, growing n: spare fraction (W-n)/W and "
      "learned-vs-ridge gain ==")
for n in (8, 10, 12, 14):
    insts = [make_instance(n, seed=1000 + i) for i in range(12)]
    opts = [optimum_dp(x) for x in insts]
    g_ridge = mean_gap(insts, opts, W, ridge_fn)
    g_learned = learned_mean_gap(insts, opts)
    print(f"  n={n:2d} spare={(W - n) / W:.2f} root "
          f"{mean_gap(insts, opts, W, root_fn):6.2f} ridge {g_ridge:6.2f} "
          f"learned {g_learned:6.2f} gain {g_ridge - g_learned:+.2f}")
log("table 13")

# ------------------------------------------------- 14. capacity / optimizer
print("\n== 14. Capacity and optimizer sensitivity (train n=12, "
      "test n=12) ==")
th_state, th_state_extra, hist_state = train_on_bound(
    train, train_opts, W, theta0=theta_ridge, steps=120, seed=1,
    state_dim=6)
g_state = mean_gap(
    test, test_opts, W,
    lambda x: __import__("rdd_lab.core", fromlist=["state_policy_score"])
    .state_policy_score(x, th_state, th_state_extra, h0(x)))
print(f"  linear bucket policy (18 par): test "
      f"{mean_gap(test, test_opts, W, lambda x: learned_fn(x, 0)):.2f}")
print(f"  + per-state features (24 par): train {hist_state[-1]:.2f} "
      f"test {g_state:.2f}")
for sigma in (0.05, 0.2):
    th, _, hist = train_on_bound(train, train_opts, W,
                                 theta0=theta_ridge, steps=120,
                                 sigma0=sigma, seed=1)
    print(f"  sigma0={sigma:<6} train {hist[-1]:.2f} test "
          f"{mean_gap(test, test_opts, W, lambda x, t=th: policy_score(x, t, h0(x))):.2f}")
for steps in (60,):
    th, _, hist = train_on_bound(train, train_opts, W,
                                 theta0=theta_ridge, steps=steps, seed=1)
    print(f"  steps={steps:<6} train {hist[-1]:.2f} test "
          f"{mean_gap(test, test_opts, W, lambda x, t=th: policy_score(x, t, h0(x))):.2f}")
log("table 14")

# ------------------------------------------------- 15. layer loss + buckets
print("\n== 15. One-layer restriction loss and merge granularity / "
      "width monotonicity ==")
base_exact = [optimum_dp(x) for x in test]
for k in range(1, N + 1):
    gaps = []
    for x, o in zip(test[:10], test_opts[:10]):
        wbl = {kk: 10 ** 6 for kk in range(1, N + 1)}
        wbl[k] = W
        dd = compile_dd(x, W, root_fn(x), width_by_layer=wbl,
                        track=False)
        gaps.append(float(gap_points(dd.bound, o)))
    print(f"  only layer {k:2d} capped at {W}: gap "
          f"{statistics.mean(gaps):6.2f}")
for name, bucket_fn in (
        ("bucket=last (paper analogue)", lambda m, l: l),
        ("bucket=last+parity(popcount)",
         lambda m, l: (l, bin(m).count("1") % 2)),
        ("bucket=global (one bucket)", lambda m, l: 0),
        ("bucket=(last,first served)",
         lambda m, l: (l, (m & -m).bit_length()))):
    gaps = [float(gap_points(
        compile_dd(x, W, root_fn(x), bucket_fn=bucket_fn,
                   track=False).bound, o))
        for x, o in zip(test, test_opts)]
    print(f"  {name:34s} gap {statistics.mean(gaps):6.2f}")
viol = 0
pairs = 0
for x in test:
    bounds = [compile_dd(x, w, root_fn(x), track=False).bound
              for w in (12, 16, 20, 24, 32, 40, 48, 64, 96)]
    for a, b in zip(bounds, bounds[1:]):
        pairs += 1
        viol += b < a
print(f"  width monotonicity violations (root, wider bound worse): "
      f"{viol}/{pairs} adjacent pairs")
log("table 15")
print(f"\nTotal benchmark time {time.time() - T0:.1f}s")
