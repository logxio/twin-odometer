# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
import copy
import math
import random
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twin_odometer import qif_kernel as q


class BayesTests(unittest.TestCase):
    def test_validation_and_gain(self):
        prior = {"a": F(1, 4), "b": F(3, 4)}
        self.assertIsInstance(q.validate_distribution(prior)["a"], float)
        self.assertEqual(q.bayes_vulnerability(prior), 0.75)
        self.assertEqual(q.min_entropy_bits(prior), -math.log2(0.75))
        self.assertEqual(q.g_vulnerability(prior, {"w": {"b": 0, "a": 4},
                                                   "v": {"a": -1, "b": 2}}), 1.25)
        for dist in [{}, {"a": 1.2}, {"a": -1, "b": 2}, {"a": math.nan}, {"a": math.inf},
                     {"a": 1e308, "b": 1e308}]:
            with self.subTest(dist=dist), self.assertRaises(ValueError):
                q.validate_distribution(dist)
        for tol in [-1, math.inf, math.nan]:
            with self.assertRaises(ValueError):
                q.validate_distribution(prior, tol)
        for gains in [{}, {"x": {"a": 1}}, {"x": {"a": 0, "b": math.nan}}]:
            with self.assertRaises(ValueError):
                q.g_vulnerability(prior, gains)

    def test_exact_reference_parity(self):
        rng = random.Random(1709)
        for _ in range(160):
            counts = [0, 1, rng.randrange(1, 500), rng.randrange(1, 500)]
            prior = {str(i): F(n, sum(counts)) for i, n in enumerate(counts)}
            likes = {x: F(rng.randrange(1, 150), 150) for x in prior}
            posterior, z = q.conditional_bayes_update_exact(prior, likes)
            expected = sum(prior[x] * likes[x] for x in prior)
            self.assertIsInstance(z, F)
            self.assertEqual(z, expected)
            self.assertEqual(posterior, {x: p * likes[x] / expected for x, p in prior.items()})
            ratio = max(posterior[x] / p for x, p in prior.items() if p)
            self.assertEqual(q.pointwise_maximal_leakage_ratio_exact(prior, likes), ratio)
            fp = {x: float(p) for x, p in prior.items()}
            fl = {x: float(v) for x, v in likes.items()}
            post, evidence = q.conditional_bayes_update(fp, fl)
            self.assertAlmostEqual(evidence, float(z), places=14)
            for x in post:
                self.assertAlmostEqual(post[x], float(posterior[x]), places=14)
            self.assertLess(abs(q.pointwise_maximal_leakage_bits(fp, fl) - math.log2(float(ratio))), 1e-12)

    def test_impossible_and_invalid_inputs(self):
        prior = {"a": F(1), "b": F(0)}
        for fn in [q.conditional_bayes_update, q.conditional_bayes_update_exact,
                   q.pointwise_maximal_leakage_bits, q.pointwise_maximal_leakage_ratio_exact]:
            for row in [{"a": 0, "b": 1}, {"a": 1}, {"a": 1, "b": -1}]:
                with self.subTest(fn=fn, row=row), self.assertRaises(ValueError):
                    fn(prior, row)
        with self.assertRaises(ValueError):
            q.conditional_bayes_update_exact({"a": F(3, 4)}, {"a": F(1)})
        with self.assertRaises(ValueError):
            q.conditional_bayes_update(prior, {"a": 1, "b": math.nan})

    def test_rare_events(self):
        tiny = math.ulp(0.0)
        prior = {"a": tiny, "b": 1.0}
        self.assertEqual(q.pointwise_maximal_leakage_bits(prior, {"a": 1, "b": 0}), 1074)
        post, z = q.conditional_bayes_update({"a": .5, "b": .5}, {"a": tiny, "b": tiny})
        self.assertEqual((post, z), ({"a": .5, "b": .5}, tiny))
        post, z = q.conditional_bayes_update(prior, {"a": 1e308, "b": tiny})
        self.assertGreater(post["b"], 0)
        self.assertAlmostEqual(z / (1e308 * tiny), 1)


class CompositionTests(unittest.TestCase):
    def test_refusal(self):
        prior = {"0": .875, "1": .125}
        deterministic = {"0": 0.0, "1": 1.0}
        for refused, expected in [(True, 3), (False, -math.log2(.875))]:
            row = q.refusal_channel_likelihoods(deterministic, refused)
            self.assertAlmostEqual(q.pointwise_maximal_leakage_bits(prior, row), expected)
        for i in range(1, 101):
            row = q.refusal_channel_likelihoods(dict.fromkeys(prior, i / 100), True)
            self.assertEqual(q.pointwise_maximal_leakage_bits(prior, row), 0)
        for bad in [-.1, 1.01, math.nan]:
            with self.assertRaises(ValueError):
                q.refusal_channel_likelihoods({"x": bad}, True)

    def test_odometer_reversal_and_copy(self):
        prior = {"a": .5, "b": .5, "off": 0}
        s0 = q.make_odometer_state(prior)
        s1 = q.compose_odometer_step(s0, {"a": 1, "b": .25, "off": 1}, "release", "h1")
        saved = copy.deepcopy(s1)
        s2 = q.compose_odometer_step(s1, {"a": .25, "b": 1, "off": 1}, "refuse", "h2")
        self.assertEqual(s2["posterior"], prior)
        self.assertEqual(s2["exact_total_pml_bits"], 0)
        self.assertAlmostEqual(s2["cumulative_upper_pml_bits"], 2)
        self.assertEqual(s2["monotone_max_vuln"], .8)
        self.assertEqual(s2["actions"], ["release", "refuse"])
        self.assertEqual(s2["digests"], ["h1", "h2"])
        for key, value in s2.items():
            if isinstance(value, (list, dict)):
                value.clear()
        self.assertEqual(s1, saved)
        self.assertEqual(s0, q.make_odometer_state(prior))
        with self.assertRaises(ArithmeticError):
            q.compose_odometer_step(dict(s1, cumulative_upper_pml_bits=-4), dict.fromkeys(prior, 1), "", "")

    def test_xor_shares(self):
        # Reveal U, then U xor X, for independent fair U and X. Observe (1, 0).
        prior = {"0": .5, "1": .5}
        transcripts = {x: [(u, u ^ int(x)) for u in (0, 1)] for x in prior}
        for index, observed in enumerate((1, 0)):
            marginal = {x: sum(t[index] == observed for t in ts) / 2 for x, ts in transcripts.items()}
            self.assertEqual(q.pointwise_maximal_leakage_bits(prior, marginal), 0)
        first = {x: sum(u == 1 for u, v in ts) / 2 for x, ts in transcripts.items()}
        second = {x: sum(v == 0 for u, v in ts if u == 1) for x, ts in transcripts.items()}
        self.assertEqual(q.coalition_joint_update(prior, [first, second]),
                         dict(posterior={"0": 0, "1": 1}, exact_joint_pml_bits=1,
                              sum_step_pml_bits=1, bayes_vuln=1))

    def test_conditional_history_matches_exact_joint(self):
        rng = random.Random(811)
        prior = {"a": .125, "b": .375, "c": .5}
        state = q.make_odometer_state(prior)
        weights = {x: F(p) for x, p in prior.items()}
        for t in range(64):
            # The chosen row is already conditional on the realized history.
            row = {x: rng.randint(1, 16) / 16 for x in prior}
            state = q.compose_odometer_step(state, row, "release", str(t))
            weights = {x: mass * F(row[x]) for x, mass in weights.items()}
            total = sum(weights.values())
            realized = math.log2(float(max(w / total / F(prior[x]) for x, w in weights.items())))
            self.assertAlmostEqual(state["exact_total_pml_bits"], realized, places=12)
            self.assertLessEqual(realized, state["cumulative_upper_pml_bits"] + 1e-11)

    def test_deep_coalition_support(self):
        prior = {"a": .5, "b": .5}
        rows = [{"a": 1, "b": 1e-200}] * 2 + [{"a": 1e-200, "b": 1}] * 2
        result = q.coalition_joint_update(prior, rows)
        self.assertEqual(result["posterior"], prior)
        self.assertEqual(result["exact_joint_pml_bits"], 0)
        self.assertGreater(result["sum_step_pml_bits"], 1)
        self.assertEqual(q.coalition_joint_update(prior, [])["sum_step_pml_bits"], 0)


class EnvelopeTests(unittest.TestCase):
    def test_cp_independent_tail_inversion(self):
        for n in [1, 2, 5, 10, 36]:
            for k in range(n + 1):
                e = q.conservative_prior_envelope_binary(k, n)
                lo, hi = e["p_low"], e["p_high"]
                self.assertEqual(e["p_empirical"], k / n)
                self.assertEqual(e["p_laplace"], (k + 1) / (n + 2))
                if k > 0:
                    self.assertAlmostEqual(sum(math.comb(n,j)*lo**j*(1-lo)**(n-j)
                                               for j in range(k,n+1)), .025, places=12)
                if k < n:
                    self.assertAlmostEqual(sum(math.comb(n,j)*hi**j*(1-hi)**(n-j)
                                               for j in range(k+1)), .025, places=12)
                self.assertTrue(0 <= lo <= hi <= 1)
                expected = max(e["p_laplace"]/lo if lo else math.inf,
                               (1-e["p_laplace"])/(1-hi) if hi < 1 else math.inf)
                self.assertAlmostEqual(e["worst_case_pml_inflation_bits"], math.log2(expected))

    def test_interval_coverage(self):
        n = 20
        bands = [q.conservative_prior_envelope_binary(k, n, alpha=.1) for k in range(n+1)]
        for i in range(101):
            p = i/100
            coverage = sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k,b in enumerate(bands)
                           if b["p_low"] <= p <= b["p_high"])
            self.assertGreaterEqual(coverage, .9 - 1e-14)

    def test_unclipped_cp_endpoints_and_exact_binomial_coverage(self):
        for n in (1, 10, 60, 120):
            for alpha in (.02, .05):
                bands = [q.conservative_prior_envelope_binary(k, n, alpha) for k in range(n+1)]
                self.assertEqual(bands[0]['p_low'], 0.0)
                self.assertEqual(bands[-1]['p_high'], 1.0)
                for p in (0.0, .0001, .001, .005, .1, .5, .995, .999, 1.0):
                    coverage = math.fsum(math.comb(n,k)*p**k*(1-p)**(n-k)
                                         for k,b in enumerate(bands) if b['p_low'] <= p <= b['p_high'])
                    self.assertGreaterEqual(coverage, 1-alpha-1e-13, (n, alpha, p))
        self.assertAlmostEqual(q.conservative_prior_envelope_binary(1, 60, .02)['p_low'],
                               .00016749156927903388, places=16)

    def test_band_extrema(self):
        for pos, neg in [(1,0), (0,1), (.3,.3), (.35,.9), (.9,.35)]:
            values = [q.pointwise_maximal_leakage_bits({"1": i/100, "0": 1-i/100}, {"1": pos, "0": neg})
                      for i in range(10, 86)]
            self.assertAlmostEqual(q.conservative_pml_over_prior_band(.1,.85,pos,neg), max(values))
        self.assertEqual(q.conservative_pml_over_prior_band(0,1,1,0), math.inf)
        self.assertEqual(q.conservative_pml_over_prior_band(0,0,1,.1), 0)
        with self.assertRaises(ValueError):
            q.conservative_pml_over_prior_band(.2,.3,0,0)
        for args in [(1,0), (-1,3), (5,4), (1.5, 3), (1,3,1), (1,3,.05,-1)]:
            with self.assertRaises(ValueError):
                q.conservative_prior_envelope_binary(*args)


class DpTests(unittest.TestCase):
    def test_rr_direct_definition(self):
        for k in [2, 3, 11]:
            for p in [.05, 1/k, .51, .9, .999]:
                other = (1-p)/(k-1)
                a = [p] + [other]*(k-1)
                b = [other, p] + [other]*(k-2)
                self.assertAlmostEqual(q.rr_dp_epsilon_nats(p,k), max(math.log(x/y) for x,y in zip(a,b)))
                for order in [1.01, 2, 5, 25]:
                    oracle = math.log(sum(x*(x/y)**(order-1) for x,y in zip(a,b))) / (order-1)
                    self.assertAlmostEqual(q.rr_rdp_alpha(p,order,k), oracle, places=12)
        self.assertAlmostEqual(q.rr_rdp_alpha(.9,math.nextafter(1.0,2)), .8*math.log(9))
        self.assertAlmostEqual(q.rr_rdp_alpha(.9,1e9), math.log(9), places=8)
        for p in [0,1]:
            self.assertEqual(q.rr_rdp_alpha(p,2), math.inf)
            self.assertEqual(q.rr_dp_epsilon_nats(p), math.inf)

    def test_composition_and_conversion(self):
        eps = q.rr_dp_epsilon_nats(.75)
        self.assertAlmostEqual(q.compose_rr_basic_dp([eps]*3), 3*math.log(3))
        self.assertEqual(q.compose_rr_basic_dp([]), 0)
        orders = {2: .3, 5: .7, 10: 1.2}
        delta = 1e-5
        expected = min(v + math.log((a-1)/a) - math.log(delta*a)/(a-1) for a,v in orders.items())
        self.assertAlmostEqual(q.rdp_to_approx_dp(orders,delta), expected)
        self.assertEqual(q.rdp_to_approx_dp({2: 0},delta), 0)
        self.assertEqual(q.rdp_to_approx_dp({2: .1},.9), 0)
        for fn, args in [(q.rr_dp_epsilon_nats, (.5,1)), (q.rr_rdp_alpha, (.5,1)),
                         (q.compose_rr_basic_dp, ([-1],)), (q.rdp_to_approx_dp, ({},delta)),
                         (q.rdp_to_approx_dp, ({1:.3},delta)), (q.rdp_to_approx_dp, (orders,0))]:
            with self.assertRaises(ValueError):
                fn(*args)


if __name__ == "__main__":
    unittest.main()
