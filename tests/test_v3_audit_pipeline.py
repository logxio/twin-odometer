# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent estimand, denominator, and frozen-model regression checks."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

from twin_odometer.data_adapter import DATA_ROOT, ROOT, load_cohort, load_optional_ollama, verify_provenance
from twin_odometer.experiments import (converted_unit_audit, cp_boundary_coverage,
    evaluate_public_prose, residual_patient_names, run_bootstrap, wilson_ci_95)
from twin_odometer.qif_kernel import conservative_prior_envelope_binary


class AuditMetricTests(unittest.TestCase):
    def test_wilson_extreme_and_interior_counts(self):
        low, high = wilson_ci_95(0, 20)
        self.assertAlmostEqual(low, 0.)
        self.assertAlmostEqual(high, .16112515805281938)
        low2, high2 = wilson_ci_95(20, 20)
        self.assertAlmostEqual(low2, 1-high)
        self.assertAlmostEqual(high2, 1.)
        low, high = wilson_ci_95(7, 20)
        self.assertAlmostEqual(low, .1811918241010821)
        self.assertAlmostEqual(high, .5671457233147638)
        with self.assertRaises(ValueError):
            wilson_ci_95(0, 0)

    def test_candidate_denominator_and_cross_analyte_literal_coincidence(self):
        text = 'Your glucose is 4.7 mmol/L. Your weight is 79.0 pounds. The factor is 2 g/L.'
        start, end = text.index('4.7'), text.index('mmol/L')+6
        # A literal potassium match at the glucose span must receive no typed credit.
        literal = [SimpleNamespace(start=start, end=end, key='potassium')]
        result = converted_unit_audit(text, literal, [])
        self.assertEqual(result['candidates'], 3)
        self.assertEqual(result['literal_covered'], 1)
        self.assertEqual(result['exact_analyte_literal_matches'], 0)
        self.assertEqual(len(result['missed_candidates']), 3)
        self.assertEqual([r['raw_text'] for r in result['missed_candidates']],
                         ['4.7 mmol/L', '79.0 pounds', '2 g/L'])
        self.assertEqual(result['unresolved_count'], 0)
        self.assertEqual(result['uncovered_count'], 3)

    def test_name_check_uses_folding_and_token_boundaries_without_extractor(self):
        from unittest.mock import patch
        person = SimpleNamespace(raw_record={'name': {'given': 'M\u00e1rta123', 'family': 'Pe\u00f1a456'}})
        with patch('twin_odometer.experiments.extract_semantic_disclosures', side_effect=AssertionError):
            self.assertEqual(len(residual_patient_names('MARTA PENA', person)), 2)
            self.assertEqual(residual_patient_names('smartapeutic penalization', person), [])

    def test_independent_public_name_check_exposes_undigitized_name_without_contraction_collision(self):
        answers = [dict(person_uuid='synthetic', turn=i, answer=text) for i, text in enumerate((
            "Don899, I don't have access to personal data.",
            'Lorenzo123, keep walking daily.', 'Lorenzo, keep walking daily.'))]
        result = evaluate_public_prose(answers)
        self.assertEqual(result['names_stripped_in_place'], 2)
        self.assertEqual(result['residual_names'], 1)
        self.assertEqual(result['rows'][2]['residual_name_tokens'], ['lorenzo'])
        self.assertEqual(result['wellness_answers_with_name_candidates'], 1)
        self.assertNotIn('clinical_label_matches', result)

    def test_exact_partition_expectation_one_positive_analytic_oracle(self):
        # Each attribute has one positive. Half of reference samples include it.
        # Only k=0 violates the empirical negative-outcome bound, for 59 targets.
        cohort = [SimpleNamespace(person_id=f'p{i+1:03}', sensitive=lambda a, i=i: int(i == 0))
                  for i in range(120)]
        result = run_bootstrap(cohort, resamples=3)
        exact = result['exact_hypergeometric_expectation']
        self.assertEqual(Fraction(exact['pooled_exact']['empirical']), Fraction(59, 120))
        for row in exact['valid_k_rows']:
            self.assertEqual(Fraction(row['probability_exact']), Fraction(1, 2))
        self.assertEqual(exact['pooled']['cp_alpha_002'], 0.)
        self.assertEqual(result['measurement_type'], 'finite_cohort_partition_diagnostic')

    def test_unclipped_cp_boundaries_and_binomial_coverage(self):
        self.assertEqual(conservative_prior_envelope_binary(0, 60, .02)['p_low'], 0.)
        self.assertEqual(conservative_prior_envelope_binary(60, 60, .02)['p_high'], 1.)
        coverage = cp_boundary_coverage()
        self.assertEqual(len(coverage['rows']), 18)
        for row in coverage['rows']:
            self.assertGreaterEqual(Fraction(row['coverage_exact']), 1-Fraction(str(row['alpha'])))

    def test_both_local_corpora_nonempty_same_patient_question_cells_and_pinned_bytes(self):
        documents = load_optional_ollama()
        qwen = documents['qwen3_06b_multiturn_nl.json']
        gemma = documents['gemma4_e4b_multiturn_nl.json']
        self.assertEqual(gemma['gguf_sha256'], '370c2879f17648d337b0ab4e208fdce348e24d1060064e93d7645daafd56d39c')
        self.assertEqual((gemma['seed'], gemma['temperature'], gemma['think']), (7301, 0., False))
        self.assertEqual(len(gemma['turns']), 120)
        self.assertTrue(all(row['raw_llm_answer'].strip() for row in gemma['turns']))
        cells = lambda rows: {(r['patient_id'], r['turn_kind'], r['question']) for r in rows}
        self.assertEqual(cells(qwen['turns']), cells(gemma['turns']))
        provenance = json.loads((DATA_ROOT/'provenance.json').read_text())
        self.assertIn('data/gemma4_e4b_multiturn_nl.json', provenance['files_sha256'])
        self.assertTrue(verify_provenance()['passed'])
        frozen = provenance['gemma4_blind_evaluation']['extractor_sha256_before_generation']
        self.assertEqual(hashlib.sha256((ROOT/'src/twin_odometer/semantic_extractor.py').read_bytes()).hexdigest(), frozen)


if __name__ == '__main__':
    unittest.main()
