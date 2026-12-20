import random
import statistics
import unittest
from fractions import Fraction

from rdd_lab.core import (
    N_FEATURES,
    allocate,
    backward_values,
    brute_force_optimum,
    bucket_features,
    coarse_h0,
    compile_dd,
    exact_cost_to_go,
    exact_table,
    gap_points,
    imitation_theta,
    instance_from_dist,
    make_instance,
    node_biases,
    optimum,
    optimum_dp,
    policy_score,
    policy_table,
    relaxed_table,
    ridge_fit,
    root_distance_score,
    self_guided,
    table_score,
    train_on_bound,
    true_completion,
)


def mean_gap(insts, width, fn):
    return statistics.mean(
        float(gap_points(compile_dd(x, width, fn(x)).bound, optimum(x)))
        for x in insts)


class TestOracle(unittest.TestCase):
    def test_held_karp_matches_brute_force(self):
        for seed in range(5):
            inst = make_instance(7, seed=seed)
            self.assertEqual(optimum(inst), brute_force_optimum(inst))

    def test_optimum_dp_matches_held_karp(self):
        for seed in range(4):
            inst = make_instance(10, seed=seed)
            self.assertEqual(optimum_dp(inst), optimum(inst))

    def test_line_instance_optimum(self):
        # depot at 0, customers at 10..10n on a line: go and return
        inst = make_instance(6, seed=3, family="line")
        self.assertEqual(optimum(inst), 120)

    def test_true_completion_equals_exact_when_steps_match(self):
        inst = make_instance(8, seed=1)
        h = exact_cost_to_go(inst)
        for (mask, last), v in list(h.items())[:50]:
            k = bin(mask).count("1")
            self.assertEqual(true_completion(inst, mask, last, 8 - k), v)

    def test_h0_is_optimistic(self):
        inst = make_instance(9, seed=2)
        h0, _ = coarse_h0(inst)
        h = exact_cost_to_go(inst)
        for (mask, last), v in h.items():
            k = bin(mask).count("1")
            self.assertLessEqual(h0[(k, last)], v)


class TestAllocation(unittest.TestCase):
    def test_paper_example(self):
        # Section 3.1: buckets {4,6,9} and {5,7,8} (f values), W=4.
        # Equal h: each bucket keeps its cheapest exact, merges rest.
        cands = [(0b001, 1, 4), (0b010, 1, 6), (0b100, 1, 9),
                 (0b001, 2, 5), (0b010, 2, 7), (0b100, 2, 8)]
        scores = [c[2] for c in cands]
        exact, remainder = allocate(cands, scores, 4, lambda c: c[1])
        self.assertEqual({cands[i][2] for i in exact}, {4, 5})
        self.assertEqual(
            {b: sorted(cands[i][2] for i in idxs)
             for b, idxs in remainder.items()},
            {1: [6, 9], 2: [7, 8]})

    def test_lowering_bucket_h_wins_all_spare(self):
        # Lowering one bucket's h by 10 keeps its three states exact
        # and merges the other bucket whole (paper Section 3.1).
        cands = [(0b001, 1, 4), (0b010, 1, 6), (0b100, 1, 9),
                 (0b001, 2, 5), (0b010, 2, 7), (0b100, 2, 8)]
        scores = [c[2] - (10 if c[1] == 1 else 0) for c in cands]
        exact, remainder = allocate(cands, scores, 4, lambda c: c[1])
        self.assertEqual({cands[i][1] for i in exact}, {1})
        self.assertEqual(len(exact), 3)
        self.assertEqual(sorted(remainder), [2])
        self.assertEqual(len(remainder[2]), 3)

    def test_layer_size_is_max_width_buckets(self):
        inst = make_instance(10, seed=0)
        for width in (1, 4, 10, 20, 64):
            dd = compile_dd(inst, width, root_distance_score())
            for k, nodes in enumerate(dd.layers, start=1):
                buckets = len({node.last for node in nodes})
                self.assertLessEqual(len(nodes), max(width, buckets))
                if width >= 10:
                    self.assertLessEqual(len(nodes), width)

    def test_merged_mask_is_intersection(self):
        inst = make_instance(9, seed=4)
        dd = compile_dd(inst, 12, root_distance_score())
        for nodes in dd.layers:
            for node in nodes:
                inter = node.members[0][0]
                for m, _, _ in node.members[1:]:
                    inter &= m
                if node.merged:
                    self.assertEqual(node.mask, inter)
                self.assertEqual(node.f, min(m[2] for m in node.members))


class TestValidity(unittest.TestCase):
    def test_exact_width_recovers_optimum(self):
        inst = make_instance(9, seed=5)
        dd = compile_dd(inst, 10 ** 6, root_distance_score())
        self.assertEqual(dd.bound, optimum(inst))

    def test_bound_valid_for_arbitrary_h(self):
        # Proposition 1: every h gives a valid lower bound.
        rng = random.Random(0)
        for seed in range(6):
            inst = make_instance(10, seed=seed)
            opt = optimum(inst)
            for trial in range(8):
                theta = [rng.gauss(0, 2) for _ in range(N_FEATURES)]
                h0, _ = coarse_h0(inst)
                dd = compile_dd(inst, 16, policy_score(inst, theta, h0))
                self.assertLessEqual(dd.bound, opt)
            # adversarial constant tables
            for c in (-10 ** 6, 10 ** 6):
                table = {(k, l): c for k in range(1, 11)
                          for l in range(1, 11)}
                dd = compile_dd(inst, 16, table_score(table))
                self.assertLessEqual(dd.bound, opt)

    def test_backward_values_consistent_with_bound(self):
        inst = make_instance(9, seed=6)
        dd = compile_dd(inst, 16, root_distance_score())
        b = backward_values(inst, dd)
        # shortest path = min over layer-1 nodes of f + b
        self.assertEqual(
            dd.bound,
            min(node.f + bv for node, bv in zip(dd.layers[0], b[0])))

    def test_bias_nonnegative_equation3(self):
        inst = make_instance(8, seed=7)
        h0, _ = coarse_h0(inst)
        dd = compile_dd(inst, 24, table_score(h0))
        biases = node_biases(inst, dd)
        self.assertTrue(biases)
        for row in biases:
            self.assertGreaterEqual(row["bias"], 0)


class TestTables(unittest.TestCase):
    def test_exact_mean_above_exact_min(self):
        inst = make_instance(9, seed=8)
        h = exact_cost_to_go(inst)
        tmin = exact_table(inst, h, "min")
        tmean = exact_table(inst, h, "mean")
        for key in tmin:
            self.assertLessEqual(tmin[key], tmean[key])
        # strictly somewhere in middle layers
        self.assertTrue(any(tmin[k] < tmean[k] for k in tmin))

    def test_relaxed_table_covers_all_buckets(self):
        inst = make_instance(9, seed=9)
        table, dd = relaxed_table(inst, 32, "min")
        for k in range(1, 10):
            for last in range(1, 10):
                self.assertIn((k, last), table)

    def test_self_guided_bounds_valid_and_arcs_grow(self):
        inst = make_instance(10, seed=10)
        opt = optimum(inst)
        rows = self_guided(inst, 20, rounds=3)
        self.assertEqual(len(rows), 4)
        for bound, _ in rows:
            self.assertLessEqual(bound, opt)
        arcs = [a for _, a in rows]
        self.assertEqual(arcs, sorted(arcs))


class TestPolicy(unittest.TestCase):
    def test_theta_zero_recovers_round0(self):
        inst = make_instance(9, seed=11)
        h0, _ = coarse_h0(inst)
        table = policy_table(inst, [0.0] * N_FEATURES, h0)
        for key in h0:
            self.assertEqual(table[key], h0[key])

    def test_feature_dimension(self):
        inst = make_instance(9, seed=12)
        h0, _ = coarse_h0(inst)
        self.assertEqual(len(bucket_features(inst, 3, 2, h0)), N_FEATURES)

    def test_ridge_recovers_linear_map(self):
        rng = random.Random(1)
        true = [rng.gauss(0, 1) for _ in range(5)]
        samples = []
        for _ in range(200):
            phi = [rng.gauss(0, 1) for _ in range(5)]
            samples.append((phi, sum(t * p for t, p in zip(true, phi))))
        theta = ridge_fit(samples, lam=1e-6)
        for a, b in zip(theta, true):
            self.assertAlmostEqual(a, b, places=3)

    def test_imitation_theta_shape(self):
        train = [make_instance(8, seed=100 + i) for i in range(4)]
        theta = imitation_theta(
            train, lambda x: exact_table(x, exact_cost_to_go(x), "min"))
        self.assertEqual(len(theta), N_FEATURES)

    def test_direct_training_never_worsens_train_gap(self):
        train = [make_instance(9, seed=100 + i) for i in range(6)]
        opts = [optimum(x) for x in train]
        theta, _, history = train_on_bound(
            train, opts, 16, theta0=None, steps=40, seed=2)
        self.assertLessEqual(history[-1], history[0] + 1e-9)
        self.assertEqual(len(theta), N_FEATURES)


class TestMechanism(unittest.TestCase):
    """Qualitative mechanism checks on a fixed sample (n=12, W=32).
    These encode what the lab actually finds in the plain-TSP
    analogue, which differs from the paper's TSP-D in places."""

    @classmethod
    def setUpClass(cls):
        cls.insts = [make_instance(12, seed=1000 + i) for i in range(12)]
        cls.W = 32

    def test_exact_min_table_beats_exact_mean_table(self):
        gmin = mean_gap(self.insts, self.W, lambda x: table_score(
            exact_table(x, exact_cost_to_go(x), "min")))
        gmean = mean_gap(self.insts, self.W, lambda x: table_score(
            exact_table(x, exact_cost_to_go(x), "mean")))
        self.assertLess(gmin, gmean)

    def test_per_state_exact_lookup_is_disastrous(self):
        groot = mean_gap(self.insts, self.W,
                         lambda x: root_distance_score())

        def per_state(x):
            h = exact_cost_to_go(x)
            return lambda k, m, l, f: f + h.get((m, l), 0)

        gstate = mean_gap(self.insts, self.W, per_state)
        self.assertGreater(gstate, groot + 5)

    def test_relaxed_table_beats_root(self):
        groot = mean_gap(self.insts, self.W,
                         lambda x: root_distance_score())
        grel = mean_gap(self.insts, self.W, lambda x: table_score(
            relaxed_table(x, 2 * self.W, "min")[0]))
        self.assertLess(grel, groot)


class TestInstances(unittest.TestCase):
    def test_families_generate(self):
        for family in ("uniform", "centre", "clustered", "grid",
                       "circle", "line", "asymmetric"):
            inst = make_instance(8, seed=0, family=family)
            self.assertEqual(len(inst.dist), 9)
            dd = compile_dd(inst, 16, root_distance_score())
            self.assertLessEqual(dd.bound, optimum(inst))

    def test_custom_instance(self):
        inst = instance_from_dist([[0, 1, 9], [1, 0, 1], [9, 1, 0]])
        self.assertEqual(optimum(inst), 11)

    def test_gap_points_exact_fraction(self):
        self.assertEqual(gap_points(90, 100), Fraction(10, 1))


if __name__ == "__main__":
    unittest.main()
