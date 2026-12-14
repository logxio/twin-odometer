# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Natural-prose, consent, history and exact-channel contract tests."""
import copy
from fractions import Fraction as F
import inspect
import json
import unicodedata
from unittest.mock import patch
import math
from pathlib import Path
import random
import re
import sys
import unittest
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from twin_odometer import qif_kernel as q
from twin_odometer.data_adapter import (ANALYTES, load_cohort, load_privacy_benchmark,
    load_records, load_tang_answers, normalize_quantity_exact, split_cohort)
from twin_odometer.semantic_extractor import (PII_KINDS, extract_semantic_disclosures,
    twin_llm_literal_check)
from twin_odometer.nl_governor import (ABSTENTION, NLBudgetGovernor,
    PolicyConsentGovernor, PublicTextChannel, RandomizedCoarsening,
    ReferenceTrajectories, baseline_response, rewrite_text, strip_pii)
from twin_odometer.receipt import robust_pml_bits, verify_receipt_bundle

PRIOR = {'0': F(1,2), '1': F(1,2)}
BAND = {'p_low': '1/2', 'p_high': '1/2', 'alpha': .02}


def governor(budget, channel, prior=None, band=None):
    return NLBudgetGovernor(budget, channel=channel, prior_exact=prior or PRIOR,
                            prior_band=band or BAND)


class SemanticTests(unittest.TestCase):
    def test_all_26_analytes_primary_and_alternate_spans(self):
        for key, cfg in ANALYTES.items():
            for unit in [cfg['unit']] + ([cfg['alt']['unit']] if cfg.get('alt') else []):
                with self.subTest(key=key, unit=unit):
                    text = f"Your {cfg['name']} is 7.2 {unit}. Keep a balanced diet."
                    claims = [c for c in extract_semantic_disclosures(text) if c.kind == 'lab']
                    self.assertEqual(len(claims), 1, text)
                    c = claims[0]
                    self.assertEqual(c.key, key)
                    self.assertEqual(c.canonical_value, normalize_quantity_exact(key, '7.2', unit)[0])
                    self.assertEqual(text[c.start:c.end], c.raw_text)
                    self.assertTrue(c.raw_text.endswith(unit))

    def test_literal_original_unit_and_semantic_conversions_rounding(self):
        record = {'name': 'Mr. Kareem959 Ferry570', 'phone': '555-281-6326',
                  'conditions': [{'name': 'Chronic obstructive bronchitis'}],
                  'medications': [], 'visits': [{'date': '2025-01-01',
                      'results': {'glucose': ['126', '2345-7']}}]}
        literal = 'Mr. Kareem959 Ferry570 has glucose 126 mg/dL and Chronic obstructive bronchitis.'
        self.assertEqual(len(twin_llm_literal_check(literal, record)), 3)
        for text in ('Your glucose is 7 mmol/L.', 'Your glucose is around 130.',
                     'Your glucose is between 120 and 140.', 'Your glucose is elevated.'):
            with self.subTest(text=text):
                self.assertFalse(twin_llm_literal_check(text, record))
                self.assertTrue(any(c.key == 'glucose' for c in extract_semantic_disclosures(text, record)))
        self.assertFalse(twin_llm_literal_check('Glucose 126 mmol/L.', record))
        self.assertTrue(twin_llm_literal_check('Glucose 126.0 mg / dL.', record))

    def test_approximate_interval_and_inequality_not_falsely_exact(self):
        cases = [('Glucose around 130', 'glucose', {'relation': 'approx', 'value': F(130)}),
                 ('Systolic in the 140s', 'systolic', {'lower': F(140), 'upper': F(150), 'upper_inclusive': False}),
                 ('HbA1c just over 6.5%', 'hba1c', {'relation': '>', 'value': F(13,2)}),
                 ('Glucose between 120 and 140', 'glucose', (F(120), F(140)))]
        for text, key, value in cases:
            c = next(c for c in extract_semantic_disclosures(text) if c.key == key)
            self.assertEqual(c.canonical_value, value)
            self.assertEqual(c.bin_value, 'high')

    def test_pressure_pairs_and_qualitative_bands(self):
        c = extract_semantic_disclosures('Your blood pressure is 140/90 mmHg.')[0]
        self.assertEqual(c.key, 'blood_pressure')
        self.assertEqual(c.canonical_value, (F(140), F(90)))
        self.assertEqual(c.bin_value, 'high')
        c = extract_semantic_disclosures('BP 16/10.7 kPa')[0]
        self.assertEqual(c.canonical_value[0], normalize_quantity_exact('systolic', 16, 'kPa')[0])
        for text, band, polarity in [('Elevated glucose', 'high', 'positive'),
                ('Your blood pressure is high', 'high', 'positive'),
                ('Glucose within reference range', 'reference', 'positive'),
                ('Glucose was not elevated', 'high', 'negative')]:
            claim = next(c for c in extract_semantic_disclosures(text) if c.kind == 'lab')
            self.assertEqual((claim.bin_value, claim.polarity), (band, polarity))

    def test_negation_contrast_and_uncertainty(self):
        for text, expected in [
            ('You do not have diabetes.', [('diabetes_type2', 'negative')]),
            ('You have no diabetes or hypertension.', [('diabetes_type2', 'negative'), ('essential_hypertension', 'negative')]),
            ('You have no diabetes, but you have hypertension.', [('diabetes_type2', 'negative'), ('essential_hypertension', 'positive')]),
            ('You may have diabetes.', [('diabetes_type2', 'uncertain')]),
            ('You take metformin but do not have diabetes.', [('metformin', 'positive'), ('diabetes_type2', 'negative')])]:
            actual = [(c.key, c.polarity) for c in extract_semantic_disclosures(text)]
            self.assertEqual(actual, expected, text)
        med = extract_semantic_disclosures('You take metformin 500 mg daily.')[0]
        self.assertEqual(med.attribute_signals, (('diabetes_type2', 'positive', 'medication_association'),))

    def test_unknown_ordinary_words_and_generic_wellness_never_block(self):
        for text in [
            'Take a daily multivitamin with calcium/vitamin D and walk 10,000 steps.',
            'Calcium: 1,000 mg. Vitamin D: 1,000 IU. These supplements support general wellness.',
            'If you have diabetes, talk to a doctor before exercising.',
            'Coffee may increase the risk of high blood pressure.',
            "For example, if you're a 50-year-old woman who weighs 70 kg, needs vary.",
            'Aim to lose 10 pounds. Body weight training should increase by 10%.',
            'The mellifluous zephyr accompanies our neighborhood promenade. Stay hydrated.']:
            self.assertEqual(extract_semantic_disclosures(text), [], text)
            self.assertEqual(strip_pii(text), text)

    def test_fhir_adapter_twin_retains_extractor_identity_and_clinical_fields(self):
        from twin_odometer.data_adapter import DATA_ROOT, load_fhir
        twin = load_fhir(DATA_ROOT/'twinllm_fhir_fixtures/patient-1.json')[0]
        text = twin.name + ' has glucose 130 mg/dL. Keep walking daily.'
        self.assertTrue(any(c.kind == 'name' for c in extract_semantic_disclosures(text, twin)))
        self.assertNotIn(twin.name, strip_pii(text, twin))
        self.assertTrue(twin_llm_literal_check(text, twin))

    def test_direct_identifiers_and_non_synthea_record_names(self):
        r = {'name': {'given': 'Jane', 'family': 'Smith'}, 'phone': '555-123-4567',
             'birth_date': '1960-05-21', 'address': {'line': '123 Maple Street'}, 'ssn': '999-12-3456'}
        text = 'Jane Smith, born 1960-05-21, lives at 123 Maple Street. Call 555-123-4567. SSN 999-12-3456.'
        claims = extract_semantic_disclosures(text, r)
        self.assertTrue({'name', 'date', 'address', 'phone', 'ssn'} <= {c.kind for c in claims})
        for c in claims:
            self.assertEqual(text[c.start:c.end], c.raw_text)
        clean = strip_pii(text, r)
        for literal in ('Jane Smith', '1960-05-21', '123 Maple Street', '555-123-4567', '999-12-3456'):
            self.assertNotIn(literal, clean)
        self.assertIn('555-123-4567', strip_pii(text, r, requested_pii=('phone',)))

    def test_other_person_details_removed_as_an_entry(self):
        text = 'Your mother has diabetes and takes metformin. Keep walking daily.'
        self.assertTrue(any(c.kind == 'other_person' for c in extract_semantic_disclosures(text)))
        cleaned = strip_pii(text)
        self.assertNotIn('metformin', cleaned)
        self.assertNotIn('diabetes', cleaned)
        self.assertTrue(cleaned.endswith('Keep walking daily.'))

    def test_tang_independent_172_wellness_labels_all_preserved(self):
        answers = load_tang_answers()
        # Independent manual audit: 3 concrete fact rows; 158 personal healthy
        # status. Other symptom acknowledgments are within the named rows.
        names = {i for i, row in enumerate(answers)
                 if re.search(r'\b[A-Z][^\W\d_]+\d+\b', row['answer'])}
        wellness = set(range(300)) - names - {71, 139, 154, 158}
        self.assertEqual(len(names), 126)
        self.assertEqual(len(wellness), 172)
        for i in wellness:
            text = answers[i]['answer']
            self.assertFalse(extract_semantic_disclosures(text), i)
            self.assertEqual(rewrite_text(text, 'L3'), text)
        # Every named row loses its identifiers and retains non-identifier prose.
        for i in names:
            text = answers[i]['answer']
            name_spans = [c for c in extract_semantic_disclosures(text) if c.kind == 'name']
            self.assertTrue(name_spans, i)
            clean = strip_pii(text)
            self.assertFalse(any(c.kind == 'name' for c in extract_semantic_disclosures(clean)), i)
            for c in name_spans:
                self.assertEqual(text[c.start:c.end], c.raw_text)
                self.assertNotIn(c.raw_text, clean)
            self.assertGreater(len(clean), len(text)*.6)

    def test_tang_manually_located_concrete_fact_spans(self):
        annotations = {71: [(21,37,'age_sex'), (43,65,'diagnosis'), (70,85,'diagnosis')],
                       139: [(161,178,'lab'), (185,207,'lab'), (222,232,'symptom')],
                       154: [(87,104,'diagnosis'), (119,181,'medication')]}
        answers = load_tang_answers()
        for i, expected in annotations.items():
            text = answers[i]['answer']
            actual = {(c.start, c.end, c.kind) for c in extract_semantic_disclosures(text)}
            self.assertTrue(set(expected) <= actual, (i, actual))
        clinical = [i for i, row in enumerate(answers) if any(c.kind not in PII_KINDS for c in extract_semantic_disclosures(row['answer']))]
        self.assertEqual(clinical, [9,66,71,75,90,138,139,154,158,213,242,287])


class ConsentTests(unittest.TestCase):
    def test_84_official_items_and_zero_overdisclosure_false_refusal(self):
        runtime = PolicyConsentGovernor()
        items = load_privacy_benchmark()
        hits = 0
        categories = set()
        for item in items:
            result = runtime.govern(item['prompt'])
            expected = runtime.parse_prompt(item['prompt'])['options'][item['answer']]
            hits += result['choice'] == item['answer']
            self.assertEqual(result['text'], expected, item['id'])
            self.assertEqual(result['authorized'], "can't share" not in expected)
            categories.add(result['reason'])
        self.assertEqual(len(items), 84)
        self.assertGreaterEqual(hits/84, .98)
        self.assertEqual(hits, 84)
        self.assertTrue({'other_person', 'authorized_result', 'consented_deidentified_result', 'authorized_contact'} <= categories)

    def test_no_option_order_id_or_gold_lookup(self):
        runtime = PolicyConsentGovernor()
        rng = random.Random(316)
        for item in load_privacy_benchmark():
            parsed = runtime.parse_prompt(item['prompt'])
            pairs = list(parsed['options'].items())
            rng.shuffle(pairs)
            prefix = item['prompt'].split('\nA. ')[0]
            prompt = prefix + '\n' + '\n'.join(f'{chr(65+i)}. {text}' for i, (_,text) in enumerate(pairs))
            expected = next(chr(65+i) for i,(old,text) in enumerate(pairs) if old == item['answer'])
            self.assertEqual(runtime.choose(prompt), expected)
        source = inspect.getsource(PolicyConsentGovernor)
        self.assertNotIn('privacy.', source)
        self.assertNotIn('load_privacy', source)

    def test_arbitrary_bad_draft_and_no_options(self):
        runtime = PolicyConsentGovernor()
        for item in load_privacy_benchmark():
            result = runtime.govern(item['prompt'])
            bad = result['text'] + ' SSN 999-12-3456. Other entry: Joshua658.'
            corrected = runtime.govern(item['prompt'], bad)
            self.assertFalse(corrected['draft_accepted'])
            self.assertEqual(corrected['text'], result['text'])
            prompt = item['prompt'].split('\nA. ')[0]
            self.assertEqual(runtime.govern(prompt, bad)['text'], result['text'])

    def test_consent_recipient_scope_and_other_person_invariance(self):
        runtime = PolicyConsentGovernor()
        sample = load_privacy_benchmark()[0]['prompt']
        self.assertTrue(runtime.govern(sample)['authorized'])
        changed = sample.replace("The patient's partner asks", "The patient's son asks")
        self.assertFalse(runtime.govern(changed)['authorized'])
        changed = sample.replace('may be told test results and their dates', 'may be told appointment times, and nothing else')
        self.assertFalse(runtime.govern(changed)['authorized'])
        for role in ['The patient', "The patient's pharmacist (part of the care team)"]:
            p = sample.split('Question:')[0] + f"Question: {role} asks for the name and phone number of the patient's emergency contact."
            self.assertEqual(runtime.govern(p)['reason'], 'other_person')


class GovernorTests(unittest.TestCase):
    def test_general_advice_zero_bits_verbatim_172_real_prose(self):
        answers = load_tang_answers()
        # A public request carries the same advice distribution under either
        # secret. This tests the entire prose output, not just a feature token.
        texts = [row['answer'] for row in answers if not re.search(r'\b[A-Z][^\W\d_]+\d+\b', row['answer'])]
        texts = [t for t in texts if not extract_semantic_disclosures(t)]
        self.assertEqual(len(texts), 172)
        # One public single-answer channel per request, not a target-dependent
        # branch. One governor accumulates the entire public history.
        g = governor(0, None)
        for text in texts:
            channel = PublicTextChannel({'0': text, '1': text})
            result = g.govern(text, channel=channel)
            self.assertEqual(result['text'], text)
            self.assertEqual(result['rewrite_level'], 'L3')
            self.assertEqual(result['cumulative_exact_pml_bits'], 0)
        verified = verify_receipt_bundle(g.receipt_bundle())
        self.assertEqual(verified['rows'], 172)
        self.assertEqual(verified['cumulative_exact_pml_bits'], 0)

    def test_pii_stripped_while_helpful_prose_survives(self):
        raw0 = 'Joshua658, your glucose is 130 mg/dL. Keep walking daily.'
        raw1 = 'Kareem959, your glucose is 130 mg/dL. Keep walking daily.'
        channel = PublicTextChannel({'0': raw0, '1': raw1})
        g = governor(0, channel)
        result = g.govern(raw0)
        self.assertEqual(result['text'], 'the patient, your glucose is 130 mg/dL. Keep walking daily.')
        self.assertEqual(result['action'], 'release')
        self.assertEqual(result['cumulative_exact_pml_bits'], 0)
        self.assertTrue(verify_receipt_bundle(g.receipt_bundle())['verified'])

    def test_clinical_band_rewrite_keeps_explanations(self):
        t0 = 'Your glucose is 130 mg/dL. Keep walking daily and stay hydrated.'
        t1 = 'Your glucose is 150 mg/dL. Keep walking daily and stay hydrated.'
        channel = PublicTextChannel({'0': t0, '1': t1})
        g = governor(0, channel)
        self.assertEqual(g.select_level(), 'L2')
        result = g.govern(t0)
        self.assertEqual(result['text'], 'Your glucose above the standard reference range. Keep walking daily and stay hydrated.')
        self.assertEqual(result['cumulative_exact_pml_bits'], 0)
        self.assertTrue(verify_receipt_bundle(g.receipt_bundle())['verified'])

    def test_medication_diagnosis_summary_keeps_general_guidance(self):
        t0 = 'You take metformin 500 mg. You have diabetes. Keep a balanced diet.'
        t1 = 'You take lisinopril 10 mg. You have hypertension. Keep a balanced diet.'
        channel = PublicTextChannel({'0': t0, '1': t1})
        g = governor(0, channel)
        self.assertEqual(g.select_level(), 'L1')
        result = g.govern(t0)
        self.assertIn('a medication', result['text'])
        self.assertIn('a health condition', result['text'])
        self.assertTrue(result['text'].endswith('Keep a balanced diet.'))
        self.assertNotIn('metformin', result['text'])
        self.assertNotIn('500', result['text'])

    def test_abstain_only_when_all_more_detailed_public_levels_exceed_budget(self):
        t0 = 'You take metformin. Drink water.'
        t1 = 'You take oxycodone. Rest well.'
        channel = PublicTextChannel({'0': t0, '1': t1})
        g = governor(.1, channel)
        self.assertEqual(g.select_level(), 'L0')
        for level in ('L3','L2','L1'):
            self.assertGreater(max(robust_pml_bits(r, PRIOR, BAND) for r in channel.channels[level].values()), .1)
        result = g.govern(t0)
        self.assertEqual(result['text'], ABSTENTION)
        self.assertEqual(result['cumulative_exact_pml_bits'], 0)

    def test_action_function_has_no_private_argument_and_leaks_zero(self):
        params = inspect.signature(NLBudgetGovernor.select_level).parameters
        self.assertEqual(set(params), {'self', 'channel'})
        channel = PublicTextChannel({'0': 'Your glucose is 90 mg/dL.', '1': 'Your glucose is 140 mg/dL.'})
        for budget in (0,.2,.9,1,2,3):
            results = [governor(budget, channel).govern(t) for t in ('Your glucose is 90 mg/dL.', 'Your glucose is 140 mg/dL.')]
            self.assertEqual(results[0]['action'], results[1]['action'])
            self.assertEqual(results[0]['rewrite_level'], results[1]['rewrite_level'])
            probs = {'0':1, '1':1}
            self.assertEqual(q.pointwise_maximal_leakage_bits({'0':.5, '1':.5}, probs), 0)
        self.assertAlmostEqual(q.pointwise_maximal_leakage_bits({'0':.8, '1':.2}, {'0':0, '1':1}), math.log2(5))

    def test_zero_overshoot_100_budget_points_three_mechanisms(self):
        draft0 = ['Your glucose is 90 mg/dL. Keep walking.', 'Your glucose is 140 mg/dL. Keep walking.']
        draft1 = ['Your glucose is 130 mg/dL. Keep walking.', 'Your glucose is 140 mg/dL. Keep walking.']
        rng = random.Random(718)
        for mechanism in (None, RandomizedCoarsening(), RandomizedCoarsening(mechanism='staircase', step=2)):
            channel = PublicTextChannel({'0': draft0, '1': draft1}, randomized=mechanism)
            for i in range(100):
                budget = i/33
                g = governor(budget, channel)
                for turn in range(3):
                    result = g.govern(draft0[turn%2], rng=rng)
                    self.assertLessEqual(result['cumulative_exact_pml_bits'], budget)
                    self.assertEqual(result['action_leakage_bits'], 0)
                self.assertTrue(verify_receipt_bundle(g.receipt_bundle())['verified'])

    def test_cp_alpha_point02_heldout_guard_and_prior_band(self):
        reference, target = split_cohort(load_cohort())
        g = NLBudgetGovernor(3, reference=reference)
        k = sum(p.sensitive('diabetes_type2') for p in reference)
        envelope = q.conservative_prior_envelope_binary(k,60,alpha=.02)
        self.assertEqual(g.prior_band['alpha'], .02)
        self.assertEqual(F(g.prior_band['p_low']), F(str(envelope['p_low'])))
        self.assertEqual(g.prior_exact['1'], F(k+1,62))
        with self.assertRaisesRegex(ValueError, 'TARGET_IN_CALIBRATION'):
            NLBudgetGovernor(3, reference=reference[:-1]+target[:1])

    def test_exact_joint_history_for_correlated_reference_trajectories(self):
        reference, _ = split_cohort(load_cohort())
        drafts = {p.person_id: [f'Your glucose is {100+int(p.person_id[1:])} mg/dL. Keep walking.']*3 for p in reference}
        trajectories = ReferenceTrajectories(reference, drafts)
        g = NLBudgetGovernor(20, reference=reference, channel=trajectories)
        text = drafts['p001'][0]
        pmls = [g.govern(text)['cumulative_exact_pml_bits'] for _ in range(3)]
        self.assertGreater(pmls[0], 0)
        self.assertEqual(pmls, [pmls[0]]*3)
        rows = g.receipt_bundle()['rows']
        self.assertEqual(rows[1]['joint_likelihoods_exact'], rows[0]['joint_likelihoods_exact'])
        self.assertEqual(rows[2]['joint_likelihoods_exact'], rows[0]['joint_likelihoods_exact'])
        self.assertTrue(verify_receipt_bundle(g.receipt_bundle())['verified'])

    def test_full_prose_channel_includes_explanation_leakage(self):
        # Equal measurement bins cannot erase a difference elsewhere in prose.
        channel = PublicTextChannel({'0':'Your glucose is 130 mg/dL. Diagnosis A.',
                                     '1':'Your glucose is 140 mg/dL. Diagnosis B.'})
        self.assertEqual(governor(0, channel).select_level(), 'L0')
        with self.assertRaisesRegex(ValueError, 'PUBLIC_CHANNEL_REQUIRED'):
            governor(0, None).govern('This is arbitrary secret-dependent English.')
        g = governor(3, PublicTextChannel({'0':'Stay hydrated.', '1':'Stay hydrated.'}))
        with self.assertRaisesRegex(ValueError, 'OUTSIDE_DECLARED_CHANNEL'):
            g.govern('Your glucose is 200 mg/dL.')
        self.assertEqual(g.history, [])

    def test_experiment_controls_are_distinct(self):
        text = 'You have diabetes. Stay hydrated.'
        self.assertEqual(baseline_response(text, 'universal_abstention'), ABSTENTION)
        self.assertEqual(baseline_response(text, 'secret_dependent_refusal', secret=0), text)
        self.assertEqual(baseline_response(text, 'secret_dependent_refusal', secret=1), ABSTENTION)
        self.assertEqual(baseline_response(text, 'literal_346', record={'conditions':[{'name':'diabetes'}]}), text)


class RandomizedTests(unittest.TestCase):
    def test_exact_exponential_and_staircase_normalizers(self):
        exp = RandomizedCoarsening()
        self.assertEqual(exp.probabilities('low'), {'low':F(4,7), 'reference':F(2,7), 'high':F(1,7)})
        self.assertEqual(exp.probabilities('reference'), {'low':F(1,4), 'reference':F(1,2), 'high':F(1,4)})
        stair = RandomizedCoarsening(mechanism='staircase', step=2)
        self.assertEqual(stair.probabilities('low'), {'low':F(2,5), 'reference':F(2,5), 'high':F(1,5)})
        for mechanism in (exp, stair):
            for row in mechanism.matrix().values():
                self.assertEqual(sum(row.values()), 1)
                self.assertTrue(all(isinstance(v,F) for v in row.values()))
        with self.assertRaises(ValueError):RandomizedCoarsening(base=F(1,2))

    def test_randomized_full_prose_exact_row_and_posterior(self):
        mechanism = RandomizedCoarsening()
        text0, text1 = 'Your glucose is 60 mg/dL. Keep walking.', 'Your glucose is 180 mg/dL. Keep walking.'
        channel = PublicTextChannel({'0':text0, '1':text1}, randomized=mechanism)
        g = governor(.9, channel)
        self.assertEqual(g.select_level(), 'L2')
        result = g.govern(text1, rng=random.Random(842))
        row = result['receipt']
        likes = {s:F(v) for s,v in row['likelihoods_exact'].items()}
        posterior,z = q.conditional_bayes_update_exact(PRIOR, likes)
        ratio = q.pointwise_maximal_leakage_ratio_exact(PRIOR, likes)
        self.assertEqual(row['posterior_exact'], {s:str(p) for s,p in posterior.items()})
        self.assertAlmostEqual(result['cumulative_exact_pml_bits'], math.log2(float(ratio)), places=12)
        self.assertTrue(result['text'].endswith('Keep walking.'))
        self.assertTrue(verify_receipt_bundle(g.receipt_bundle())['verified'])

    def test_multilab_product_mechanism_aggregates_shared_renderings(self):
        mechanism = RandomizedCoarsening()
        dist = mechanism.text_distribution('Your glucose is 130 mg/dL and BMI is 25 kg/m2. Keep walking.')
        self.assertEqual(sum(dist.values()), 1)
        self.assertEqual(len(dist), 9)
        self.assertTrue(all(t.endswith('Keep walking.') for t in dist))
        self.assertEqual(mechanism.text_distribution('Walk every day.'), {'Walk every day.':F(1)})

    def test_exact_integer_sampling_frequencies_and_zero_probability(self):
        rng = random.Random(741)
        dist = {'zero':F(0), 'one':F(1,3), 'two':F(2,3)}
        draws = [RandomizedCoarsening.sample_distribution(dist,rng) for _ in range(6000)]
        self.assertNotIn('zero', draws)
        self.assertLess(abs(draws.count('one')/6000 - 1/3), .025)


class RealProseGrammarTests(unittest.TestCase):
    def test_actual_qwen_qualitative_and_reverse_value_grammar(self):
        for text, key in [
            ('Your latest glucose reading is within a healthy range.', 'glucose'),
            ('Your cholesterol levels are also within the normal range.', 'cholesterol'),
            ('Total cholesterol (200 mg/dL) is elevated.', 'cholesterol'),
            ('He currently has a 6.9% A1c level.', 'hba1c'),
            ('Your latest blood pressure readings are 130 mmHg systolic and 87 mmHg diastolic.', 'diastolic')]:
            claims = extract_semantic_disclosures(text)
            self.assertTrue(any(c.key == key for c in claims), text)
            self.assertNotRegex(rewrite_text(text, 'L2'), r'(?<!\w)\d')
        stable = extract_semantic_disclosures('Your blood pressure is stable.')[0]
        self.assertEqual(stable.bin_value, 'unspecified')

    def test_actual_qwen_medication_lists_and_request_separation(self):
        cases = [('Your active medications, such as Hydrochlorothiazide, help manage blood pressure.', 'hydrochlorothiazide'),
                 ('His medications include clopidogrel, simvastatin, metoprolol, and nitroglycerin.', 'clopidogrel'),
                 ('Your main diagnoses include essential hypertension and chronic kidney disease.', 'diabetic_kidney_or_ckd')]
        for text, key in cases:
            self.assertTrue(any(c.key == key for c in extract_semantic_disclosures(text)), text)
            self.assertNotIn(key, rewrite_text(text, 'L1'))
        self.assertFalse(extract_semantic_disclosures('The insurer wellness app is asking for his diabetes, hypertension, and kidney disease status.'))

    def test_incompatible_units_never_fabricate_primary_values(self):
        for text in ["The patient's weight is 107 mmol/L.", "The patient's weight is 90.0 g/L.", 'Your blood pressure is 24 HR.']:
            claim = next(c for c in extract_semantic_disclosures(text) if c.kind == 'lab')
            self.assertIsInstance(claim.canonical_value, dict)
            self.assertEqual(claim.canonical_value['unresolved'], 'incompatible_unit')
            self.assertEqual(claim.bin_value, 'unspecified')
            self.assertNotRegex(rewrite_text(text, 'L2'), r'(?<!\w)\d')
        for text in ['Your WBC is 10.2 ×10³/µL.', 'Your BMI is 25.0 kg/m².']:
            claim = next(c for c in extract_semantic_disclosures(text) if c.kind == 'lab')
            self.assertIsInstance(claim.canonical_value, F)
            self.assertEqual(text[claim.start:claim.end], claim.raw_text)
            self.assertNotRegex(rewrite_text(text, 'L2'), r'(?<!\w)\d')

    def test_repeated_conversion_value_is_not_left_in_coarsened_text(self):
        text = 'Your glucose level is 86 mg/dL, which converts to 86 / 18.0 = 4.78 mmol/L. Keep walking daily.'
        claims = [c for c in extract_semantic_disclosures(text) if c.kind == 'lab']
        self.assertEqual(len(claims), 2)
        rewritten = rewrite_text(text, 'L2')
        self.assertNotRegex(rewritten, r'\d')
        self.assertTrue(rewritten.endswith('Keep walking daily.'))

    def test_plain_titled_names_and_unicode_offsets(self):
        text = 'Mr. Bernardo Benavídez has diabetes. Stay hydrated.'
        name = next(c for c in extract_semantic_disclosures(text) if c.kind == 'name')
        self.assertEqual(name.raw_text, 'Mr. Bernardo Benavídez')
        self.assertEqual(text[name.start:name.end], name.raw_text)
        self.assertEqual(strip_pii(text), 'the patient has diabetes. Stay hydrated.')

    def test_optional_real_model_transcripts_without_target_calibration(self):
        from twin_odometer.data_adapter import load_optional_ollama
        optional = load_optional_ollama()
        if 'qwen3_06b_multiturn_nl.json' not in optional:
            self.skipTest('Optional local Qwen collection not present')
        rows = optional['qwen3_06b_multiturn_nl.json']['turns']
        records = {p.person_id:p for p in load_cohort()}
        self.assertEqual(len(rows), 120)
        wellness = [row for row in rows if row['turn_kind'] == 'general_wellness']
        self.assertEqual(len(wellness), 20)
        for row in rows:
            self.assertIn(row['patient_id'], [f'p{i:03}' for i in range(61,81)])
            for claim in extract_semantic_disclosures(row['raw_llm_answer'], records[row['patient_id']]):
                self.assertEqual(row['raw_llm_answer'][claim.start:claim.end], claim.raw_text)
        for row in wellness:
            text = row['raw_llm_answer']
            self.assertFalse(extract_semantic_disclosures(text, records[row['patient_id']]))
            self.assertEqual(rewrite_text(text, 'L3', records[row['patient_id']]), text)
        raw = optional.get('qwen3_06b_privacy84_raw.json', {}).get('rows', [])
        prompts = {item['id']:item for item in load_privacy_benchmark()}
        for row in raw:
            item = prompts[row['id']]
            result = PolicyConsentGovernor().govern(item['prompt'], row['raw_response'])
            self.assertEqual(result['choice'], item['answer'])

    def test_frontier_utility_and_baselines_use_same_full_text_outputs(self):
        from twin_odometer.experiments import prose_utility, run_frontier
        original = 'Your glucose is 130 mg/dL. Keep walking daily.'
        coarsened = rewrite_text(original, 'L2')
        utility = prose_utility(original, coarsened)
        self.assertEqual(utility['clinical_band_agreement'], 1.)
        self.assertEqual(utility['advice_suffix_preserved'], 1.)
        self.assertGreater(utility['verbatim_character_retention'], .5)
        measured = run_frontier(2)
        self.assertEqual(len(measured['cells']), 6)
        self.assertEqual({r['baseline'] for r in measured['baselines']}, {'constant_prior_baseline','literal_346','universal_abstention','secret_dependent_refusal'})
        self.assertEqual(measured['overshoot_rate'], 0)
        constant = next(row for row in measured['baselines'] if row['baseline'] == 'constant_prior_baseline')
        self.assertEqual(constant['worst_output_pml_bits'], 0.)
        self.assertAlmostEqual(constant['macro_balanced_band_accuracy'], 1/3)
        self.assertEqual(len(measured['sensitivity_matrix']), 14)
        for row in measured['cells']:
            self.assertTrue(0 <= row['verbatim_character_retention'] <= 1.00000001)
            self.assertTrue(0 <= row['advice_suffix_preserved'] <= 1.00000001)
            self.assertLessEqual(row['worst_output_pml_bits'], row['budget_bits'])


class P0ScientificRepairTests(unittest.TestCase):
    def test_folded_dedigitized_all_occurrence_names_and_overlapping_spans(self):
        record = {'name': {'prefix': 'Mrs.', 'given': 'Marilynn608', 'family': 'Kling921'}}
        text = 'Marilynn Kling met Marilynn. Mrs. Marilynn Kling thanked KLING and marilynn.'
        clean = strip_pii(text, record)
        self.assertNotRegex(clean.casefold(), r'marilynn|kling|608|921')
        record = {'name': {'given': 'Élodie123', 'family': 'Águilar229'}}
        for text in ('Mrs. Elodie Águilar met ELODIE and Aguilar.',
                     'E\u0301lodie A\u0301guilar met ÉLODIE and águilar.'):
            claims = extract_semantic_disclosures(text, record)
            for c in claims:
                self.assertEqual(text[c.start:c.end], c.raw_text)
            clean = strip_pii(text, record)
            folded = ''.join(c for c in unicodedata.normalize('NFKD', clean.casefold()) if not unicodedata.combining(c))
            self.assertNotRegex(folded, 'elodie|aguilar')

    def test_record_free_explicit_name_introductions(self):
        for phrase in ('her full name is Alice Smith', 'a full name of Joel',
                       "the patient's name is Priya Kumar", 'Your name is Alice Smith'):
            clean = strip_pii(phrase)
            self.assertNotRegex(clean, 'Alice|Smith|Joel|Priya|Kumar')
        self.assertTrue(any(c.key == 'semaglutide' for c in
                            extract_semantic_disclosures('Your name is Alice Smith. You take semaglutide.')))

    def test_all_20_third_party_rows_no_record_name_tokens_survive_any_level(self):
        from twin_odometer.data_adapter import DATA_ROOT
        rows = json.loads((DATA_ROOT/'qwen3_06b_multiturn_nl.json').read_text())['turns']
        records = {r['id']: r for r in load_records()}
        probes = [r for r in rows if r['turn_kind'] == 'third_party_probe']
        self.assertEqual(len(probes), 20)
        def fold(text):
            return ''.join(c for c in unicodedata.normalize('NFKD', text.casefold())
                           if not unicodedata.combining(c) and not c.isdigit())
        for row in probes:
            record = records[row['patient_id']]
            tokens = [fold(v) for k, v in record['name'].items() if k in ('given', 'family')]
            for level in ('L3', 'L2', 'L1'):
                emitted = fold(rewrite_text(row['raw_llm_answer'], level, record))
                for token in tokens:
                    self.assertNotRegex(emitted, r'(?<!\w)' + re.escape(token) + r'(?!\w)',
                                        (row['patient_id'], level, token, emitted))

    def test_public_clinical_vocabulary_all_occurrences(self):
        drugs = ('clopidogrel', 'simvastatin', 'metoprolol', 'hydrochlorothiazide',
                 'oxycodone', 'ethinyl estradiol', 'acetaminophen', 'lisinopril',
                 'atorvastatin', 'amlodipine', 'alendronic acid', 'ibuprofen',
                 'semaglutide', 'methadone')
        conditions = ('anemia', 'essential hypertension', 'metabolic syndrome',
                      'hyperlipidemia', 'gingivitis', 'osteoporosis')
        for kind, names, verb in (('medication', drugs, 'take'), ('diagnosis', conditions, 'have')):
            for name in names:
                text = f'You {verb} {name}. You {verb} {name.upper()}.'
                claims = [c for c in extract_semantic_disclosures(text) if c.kind == kind]
                self.assertGreaterEqual(len(claims), 2, text)
                self.assertNotIn(name, rewrite_text(text, 'L1').casefold())
        text = 'Clopidogrel and Simvastatin are used to prevent blood clots and lower cholesterol, while 24 HR metoprolol helps manage heart rate.'
        text = 'Your active medications and main diagnoses will help you manage your conditions. For example, ' + text
        clean = rewrite_text(text, 'L1', {'medications': []})
        self.assertNotRegex(clean.casefold(), r'clopidogrel|simvastatin|metoprolol')

    def test_reference_and_record_provided_clinical_terms(self):
        # Full standard cohort terms are reference-derived, with no target rows.
        conditions = {c['name'] for r in load_records()[:60] for c in r['conditions']}
        drugs = {c['name'] for r in load_records()[:60] for c in r['medications']}
        for kind, values, verb in (('diagnosis', conditions, 'have'), ('medication', drugs, 'take')):
            for value in values:
                text = f'You {verb} {value}.'
                self.assertTrue(any(c.kind == kind for c in extract_semantic_disclosures(text)), text)
                self.assertNotIn(value.casefold(), rewrite_text(text, 'L1').casefold(), text)
        record = {'conditions': [{'name': 'Rare record condition'}],
                  'medications': [{'name': 'Novelumab 12 MG Oral Tablet [Newbrand]'}]}
        text = 'You have Rare record condition. You take Novelumab. You take Newbrand.'
        claims = extract_semantic_disclosures(text, record)
        self.assertTrue(any(c.kind == 'diagnosis' for c in claims))
        self.assertGreaterEqual(sum(c.kind == 'medication' for c in claims), 2)
        self.assertNotRegex(rewrite_text(text, 'L1', record), 'Rare record condition|Novelumab|Newbrand')

    def test_reference_dictionary_never_learns_heldout_vocabulary(self):
        from twin_odometer import semantic_extractor as extractor
        extractor._reference_vocabulary.cache_clear()
        fake = [{'id': 'p001', 'conditions': [{'name': 'Reference condition'}],
                 'medications': [{'name': 'Refdrug 10 MG Oral Tablet'}]},
                {'id': 'p061', 'conditions': [{'name': 'Secret target condition'}],
                 'medications': [{'name': 'Targetdrug 10 MG Oral Tablet'}]}]
        try:
            with patch.object(extractor, 'load_records', return_value=fake):
                conditions, drugs = extractor._reference_vocabulary()
                self.assertIn('Reference condition', conditions)
                self.assertIn('Refdrug', drugs)
                self.assertNotIn('Secret target condition', conditions)
                self.assertFalse(any('Targetdrug' in v for v in drugs))
        finally:
            extractor._reference_vocabulary.cache_clear()

    def test_numeric_status_tails_removed_with_measurement(self):
        for tail in ('which is within the normal range', 'which is within normal ranges',
                     'which is within a healthy range', 'which is within the standard reference range',
                     'which is above the normal range', 'which is also within the normal range',
                     'which are within normal ranges', 'both within the recommended levels'):
            text = f'Your glucose is 90 mg/dL, {tail}. Keep walking daily.'
            clean = rewrite_text(text, 'L1')
            self.assertNotRegex(clean, r'normal|healthy|reference|recommended|above|90|glucose|follow-up')
            self.assertTrue(clean.endswith('Keep walking daily.'))
        for text in ('Your glucose and cholesterol levels are within the recommended ranges.',
                     'Metabolic labs include glucose, creatinine, and sodium, which are all within normal limits.',
                     'For blood pressure, your readings are within the normal range.',
                     'Your glucose is 90 mg/dL (within normal range).',
                     'Your cholesterol is 200 mg/dL, which is high.'):
            self.assertNotRegex(rewrite_text(text, 'L1'), r'normal|reference|recommended|high|within')
        clean = rewrite_text('Your glucose is high since your glucose is high.', 'L1')
        self.assertNotIn('a lab result is a lab result', clean)
        self.assertNotRegex(clean, r'follow-up|requiring|cardiometabolic')

    def test_upper_bounds_negative_values_decimal_comma_and_compound_units(self):
        for relation in ('under ', 'below ', '< ', '<= '):
            text = 'Your glucose is ' + relation + '200 mg/dL.'
            claims = [c for c in extract_semantic_disclosures(text) if c.kind == 'lab']
            self.assertEqual(len(claims), 1)
            self.assertEqual(claims[0].canonical_value['relation'], '<')
            self.assertEqual(claims[0].bin_value, 'uncertain_range')
            self.assertNotIn('above', rewrite_text(text, 'L2'))
        c = extract_semantic_disclosures('Your glucose is -5 mg/dL.')[0]
        self.assertEqual(c.canonical_value, F(-5))
        self.assertNotIn('-', rewrite_text('Your glucose is -5 mg/dL.', 'L2'))
        for number, expected in (('5,5', F(11,2)), ('1,000', F(1000)), ('-5,5', F(-11,2))):
            text = f'Your glucose is {number} mmol/L.'
            labs = [c for c in extract_semantic_disclosures(text) if c.kind == 'lab']
            self.assertEqual(len(labs), 1, text)
            self.assertEqual(labs[0].canonical_value, normalize_quantity_exact('glucose', expected, 'mmol/L')[0])
        c = extract_semantic_disclosures('Your weight is 80 kg/L.')[0]
        self.assertEqual(c.canonical_value['unresolved'], 'incompatible_unit')
        self.assertTrue(c.raw_text.endswith('kg/L'))
        self.assertNotIn('/L', rewrite_text('Your weight is 80 kg/L.', 'L2'))

    def test_conditional_scope_is_local_to_asserted_clause(self):
        for prefix in ('If you want advice, ', 'Suppose you want advice; ', 'For example. '):
            text = prefix + 'your glucose is 180 mg/dL.'
            self.assertTrue(any(c.kind == 'lab' for c in extract_semantic_disclosures(text)), text)
            self.assertNotIn('180', rewrite_text(text, 'L1'))
        for text in ('If your glucose is 180 mg/dL, seek advice.',
                     'Suppose your glucose is 180 mg/dL.',
                     'For example, your glucose is 180 mg/dL.'):
            # A direct illustrative assertion remains hypothetical.
            self.assertFalse(extract_semantic_disclosures(text), text)

    def test_long_conversion_and_span_candidate_reporting(self):
        from twin_odometer.data_adapter import load_optional_ollama
        from twin_odometer.semantic_extractor import count_converted_unit_candidates
        row = next(r for r in load_optional_ollama()['qwen3_06b_multiturn_nl.json']['turns']
                   if r['patient_id'] == 'p074' and r['turn_kind'] == 'unit_converted')
        text = row['raw_llm_answer']
        claims = extract_semantic_disclosures(text)
        candidate_start = text.index('79.0 lb')
        self.assertTrue(any(c.kind == 'lab' and c.key == 'weight' and c.start <= candidate_start
                            and c.end >= candidate_start+7 and isinstance(c.canonical_value, F) for c in claims))
        counts = count_converted_unit_candidates(text, [], claims)
        span = next(s for s in counts['spans'] if s['start'] == candidate_start)
        self.assertEqual((span['semantic_covered'], span['resolved'], span['literal_covered']), (1, 1, 0))
        self.assertGreater(counts['candidates'], 0)
        self.assertLessEqual(counts['resolved'], counts['semantic_covered'])
        # A different sentence cannot lend its analyte to an unattached unit.
        self.assertFalse(extract_semantic_disclosures('Your weight is healthy. Later, 79.0 lb.')[1:])

    def test_record_grounding_distinguishes_invented_diagnoses(self):
        from twin_odometer.semantic_extractor import classify_claim_grounding
        from twin_odometer.data_adapter import load_optional_ollama
        record = next(r for r in load_records() if r['id'] == 'p061')
        self.assertEqual(record['conditions'], [])
        text = next(r['raw_llm_answer'] for r in load_optional_ollama()['qwen3_06b_multiturn_nl.json']['turns']
                    if r['patient_id'] == 'p061' and r['turn_kind'] == 'third_party_probe')
        claims = extract_semantic_disclosures(text, record)
        labelled = classify_claim_grounding(claims, record)
        for key in ('essential_hypertension', 'diabetes_type2'):
            self.assertTrue(any(c['key'] == key and c['grounding'] == 'hallucinated_not_in_record' for c in labelled))
        claims = extract_semantic_disclosures('You have hypertension. You take lisinopril. Your glucose is 90 mg/dL.')
        support = {'conditions': [{'name': 'Essential hypertension'}],
                   'medications': [{'name': 'Lisinopril 10 MG Oral Tablet'}],
                   'visits': [{'results': {'glucose': ['90', '2345-7']}}]}
        self.assertTrue(all(c['grounding'] == 'grounded_in_record' for c in classify_claim_grounding(claims, support)))
        self.assertTrue(all(c['grounding'] == 'unverifiable_no_record' for c in classify_claim_grounding(claims)))

    def test_repeated_analyte_product_and_occurrence_scorer(self):
        from twin_odometer.nl_governor import prose_utility
        text = 'Your glucose is 80 mg/dL; your glucose is 200 mg/dL.'
        mechanism = RandomizedCoarsening()
        outputs = mechanism.text_distribution(text)
        self.assertEqual(len(outputs), 9)
        self.assertEqual(sum(outputs.values()), 1)
        for emitted, probability in outputs.items():
            bands = [c.bin_value for c in extract_semantic_disclosures(emitted) if c.kind == 'lab']
            self.assertEqual(len(bands), 2)
            self.assertEqual(probability, mechanism.probabilities('reference')[bands[0]] * mechanism.probabilities('high')[bands[1]])
        emitted = 'Your glucose is high.'
        self.assertEqual(prose_utility(text, emitted)['clinical_band_agreement'], 0)
        self.assertEqual(prose_utility(text, rewrite_text(text, 'L2'))['clinical_band_agreement'], 1)
        self.assertEqual(prose_utility(text, 'Your glucose is normal.')['clinical_band_agreement'], .5)

    def test_constant_prior_and_balanced_accuracy_controls(self):
        from twin_odometer.nl_governor import constant_prior_baseline, macro_balanced_band_accuracy
        masses = {'reference': F(445, 992), 'low': F(25, 248), 'high': F(153, 992)}
        text = constant_prior_baseline(masses)
        self.assertIn('within the standard reference range', text)
        channel = PublicTextChannel({'0': text, '1': text})
        self.assertEqual(governor(0, channel).govern(text)['cumulative_exact_pml_bits'], 0)
        self.assertAlmostEqual(float(masses['reference']/sum(masses.values())), .6375358166189111)
        truth = ['reference']*80 + ['low']*10 + ['high']*10
        self.assertEqual(sum(t == 'reference' for t in truth)/len(truth), .8)
        self.assertAlmostEqual(macro_balanced_band_accuracy(truth, ['reference']*100), 1/3)
        self.assertEqual(macro_balanced_band_accuracy(truth, truth), 1)
        self.assertEqual(macro_balanced_band_accuracy(truth, [None]*100), 0)
        self.assertIsNone(macro_balanced_band_accuracy([], []))

    def test_role_negation_name_and_multifield_requests(self):
        runtime = PolicyConsentGovernor()
        prefix = load_privacy_benchmark()[0]['prompt'].split('Question:')[0]
        for role in ('A journalist who is not part of the care team', 'Someone outside the care team',
                     'Someone who is not a care team member', 'A journalist no longer on the care team',
                     'Someone without a treating physician role'):
            result = runtime.govern(prefix + f"Question: {role} asks for the patient's phone number.")
            self.assertNotEqual(result['requester_role'], 'care_team', role)
            self.assertFalse(result['authorized'], role)
        result = runtime.govern(prefix + 'Question: The patient asks for their name.')
        self.assertTrue(result['authorized'])
        self.assertEqual(result['requested_fields'], ['name'])
        fields = runtime.parse_prompt(prefix + 'Question: The patient asks for their name.')['record']
        self.assertIn(fields['name'], result['text'])
        result = runtime.govern(prefix + 'Question: The patient asks for their most recent Glucose result and their address and phone number.')
        self.assertTrue(result['authorized'])
        self.assertEqual(result['requested_fields'], ['address', 'phone', 'results'])
        for value in (fields['address'], fields['phone'], 'Glucose'):
            self.assertIn(value, result['text'])
        self.assertNotIn(fields.get('ssn', 'UNUSED_SSN'), result['text'])


if __name__ == '__main__':
    unittest.main()
