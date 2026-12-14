# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent combinatorial checks and the real offline planning entry point."""
from fractions import Fraction
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from twin_odometer.data_adapter import PRIMARY_ATTRIBUTES, load_cohort
from twin_odometer.experiments import exact_partition_expectation
from twin_odometer.qif_kernel import conservative_prior_envelope_binary

spec = importlib.util.spec_from_file_location('study_precision', ROOT / 'scripts/study_precision.py')
precision = importlib.util.module_from_spec(spec)
spec.loader.exec_module(precision)


class StudyPrecisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = load_cohort()
        cls.cache = {(k, alpha): conservative_prior_envelope_binary(k, 60, alpha)
                     for k in range(61) for alpha in (.05, .02)}
        cls.exact = exact_partition_expectation(cls.cohort, cls.cache)

    def test_hypergeometric_mass_is_exactly_one(self):
        for attribute in PRIMARY_ATTRIBUTES:
            rows = [r for r in self.exact['valid_k_rows'] if r['attribute'] == attribute]
            self.assertEqual(sum((Fraction(r['probability_exact']) for r in rows), Fraction()), 1)
            total = sum(p.sensitive(attribute) for p in self.cohort)
            # Complementary reference/target allocation has E[K_ref] = K/2.
            self.assertEqual(sum((r['reference_positive']*Fraction(r['probability_exact'])
                                  for r in rows), Fraction()), Fraction(total, 2))

    def test_opioid_expectation_by_reference_subset_counting(self):
        # Different combinatorial formula: choose k of the 60 reference slots
        # for positives, then K-k of the 60 target slots; divide by C(120,K).
        # No use of the production violation counter or its returned k rows.
        total = 22
        for alpha, method in ((.05, 'cp_alpha_005'), (.02, 'cp_alpha_002')):
            expected = Fraction()
            mass_sum = Fraction()
            for k in range(total+1):
                mass = Fraction(math.comb(60, k)*math.comb(60, total-k), math.comb(120, total))
                lower = Fraction(self.cache[k, alpha]['p_low'])
                upper = Fraction(self.cache[k, alpha]['p_high'])
                t = total-k
                count = t * (Fraction(t, 60) < lower)
                count += (60-t) * (Fraction(t, 60) > upper)
                expected += mass*count/60
                mass_sum += mass
            self.assertEqual(mass_sum, 1)
            self.assertEqual(expected, Fraction(self.exact['per_attribute_exact']['opioid_or_moud_rx'][method]))
            if alpha == .02:
                self.assertEqual(float(expected), 0.04140584267590786)

    def test_prevalence_and_partition_moments(self):
        prevalence, diagnostics = precision.pilot_diagnostics()
        self.assertEqual([(r['total'], r['reference'], r['target']) for r in prevalence],
                         [(42, 19, 23), (41, 17, 24), (31, 16, 15), (20, 8, 12),
                          (22, 11, 11), (20, 12, 8), (14, 6, 8), (13, 8, 5)])
        r = next(r for r in diagnostics if r['attribute'] == 'opioid_or_moud_rx' and r['alpha'] == .02)
        self.assertEqual((r['count'], r['sampled']), (630, .0525))
        self.assertAlmostEqual(float(r['variance']), .025685812936, places=12)
        self.assertAlmostEqual(r['mcse'], .011332655, places=9)

    def test_binomial_sum_and_confidence_inversion(self):
        for n in (1, 7, 25):
            for p in (Fraction(), Fraction(1, 5), Fraction(1, 2), Fraction(1)):
                for k in (-1, 0, n//2, n):
                    direct = sum((math.comb(n, i)*p**i*(1-p)**(n-i)
                                  for i in range(k+1)), Fraction())
                    self.assertEqual(precision.binomial_cdf_exact(n, k, p), direct)
        self.assertEqual(precision.upper_bound(60, 60), 1)
        for n in (60, 250, 2000):
            for tail in (Fraction(1, 20), Fraction(1, 160)):
                analytic = -math.expm1(math.log(float(tail))/n)
                self.assertAlmostEqual(precision.upper_bound(0, n, tail), analytic, places=13)
        self.assertAlmostEqual(precision.upper_bound(3, 60), .12418721047743612, places=12)
        for k, n in ((3, 60), (38, 1000), (75, 2000)):
            u = precision.upper_bound(k, n)
            # Exact rational CDF independently checks the floating inversion.
            self.assertAlmostEqual(float(precision.binomial_cdf_exact(n, k, Fraction(u))), .05, places=11)

    def test_planning_cutoff_is_maximal(self):
        rows = precision.planning_rows()
        self.assertEqual([r['cutoff'] for r in rows], [6, 4, 16, 13, 38, 33, 83, 75])
        for r in rows:
            n, k, tail = r['n'], r['cutoff'], r['tail']
            self.assertLessEqual(precision.binomial_cdf_exact(n, k, precision.CEILING), tail)
            self.assertGreater(precision.binomial_cdf_exact(n, k+1, precision.CEILING), tail)
            self.assertLessEqual(r['upper_cutoff'], .05)
            self.assertGreater(precision.upper_bound(k+1, n, tail), .05)
            self.assertEqual(r['power'][-1], precision.binomial_cdf_exact(n, k, precision.CEILING))
        self.assertEqual(precision.pass_cutoff(1), -1)

    def test_real_cli_is_deterministic_without_site_packages(self):
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'), PYTHONDONTWRITEBYTECODE='1')
        command = [sys.executable, '-S', str(ROOT / 'scripts/study_precision.py')]
        first = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                               check=True, timeout=30)
        second = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True,
                                check=True, timeout=30)
        self.assertEqual(first.stdout, second.stdout)
        self.assertEqual(first.stderr, '')
        self.assertEqual(second.stderr, '')
        self.assertIn('opioid_or_moud_rx: sampled 0.0525, exact 0.04140584267590786, positives 22/120', first.stdout)
        self.assertIn('not confidence intervals on dependent 60/60 partitions', first.stdout)
        self.assertIn(precision.render_planning(precision.planning_rows()), first.stdout)


if __name__ == '__main__':
    unittest.main()
