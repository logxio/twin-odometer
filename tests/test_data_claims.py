# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Vendored-data, exact unit-conversion, split and FHIR contracts."""
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path
import random
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from twin_odometer.data_adapter import (
    ANALYTES, DATA_ROOT, ROOT, PRIMARY_ATTRIBUTES, MMHG_TO_KPA,
    assert_calibration, convert_quantity, convert_quantity_exact,
    fixture_compatibility, load_cohort, load_config, load_fhir,
    load_optional_ollama, load_privacy_benchmark, load_records,
    load_tang_answers, normalize_quantity, normalize_quantity_exact,
    split_cohort, verify_provenance, verify_sha256,
)


class DataTests(unittest.TestCase):
    def test_frozen_data_hashes(self):
        manifest = json.loads((DATA_ROOT / 'provenance.json').read_text())
        for path, digest in manifest['files_sha256'].items():
            self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), digest)
            self.assertTrue(verify_sha256(ROOT / path, digest))
        self.assertTrue(verify_provenance()['passed'])

    def test_provenance_rejects_one_byte_change_and_path_escape(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            item = root / 'sample.json'
            item.write_bytes(b'{"value":1}')
            digest = hashlib.sha256(item.read_bytes()).hexdigest()
            self.assertTrue(verify_provenance({'files_sha256': {'sample.json': digest}}, root)['passed'])
            item.write_bytes(b'{"value":2}')
            with self.assertRaisesRegex(ValueError, 'PROVENANCE_MISMATCH'):
                verify_provenance({'files_sha256': {'sample.json': digest}}, root)
            with self.assertRaisesRegex(ValueError, 'PROVENANCE_PATH_ESCAPE'):
                verify_provenance({'files_sha256': {'../sample.json': digest}}, root)

    def test_strict_split_and_actual_prevalence(self):
        people = load_cohort()
        reference, targets = split_cohort(people)
        self.assertEqual([p.person_id for p in reference], [f'p{i:03}' for i in range(1, 61)])
        self.assertEqual([p.person_id for p in targets], [f'p{i:03}' for i in range(61, 121)])
        self.assertEqual([sum(p.sensitive(a) for p in people) for a in PRIMARY_ATTRIBUTES],
                         [42, 41, 31, 20, 22, 20, 14, 13])
        self.assertNotIn('dementia', PRIMARY_ATTRIBUTES)
        self.assertGreater(len(people[0].observations), 10)
        self.assertEqual(len({p.synthea_id for p in people}), 120)
        raw = load_records()[0]
        self.assertEqual(people[0].raw_record, raw)
        self.assertIn(raw['name']['given'], people[0].name)
        self.assertEqual(people[0].phone, raw['phone'])
        self.assertEqual(people[0].birth_date, raw['birth_date'])

    def test_order_independent_within_split_and_target_guard(self):
        reference, targets = split_cohort(load_cohort())
        random.Random(71).shuffle(reference)
        random.Random(72).shuffle(targets)
        mapped_reference, mapped_targets = split_cohort(reference + targets)
        self.assertEqual({p.person_id for p in mapped_reference}, {f'p{i:03}' for i in range(1, 61)})
        self.assertEqual({p.person_id for p in mapped_targets}, {f'p{i:03}' for i in range(61, 121)})
        with self.assertRaisesRegex(ValueError, 'TARGET_IN_CALIBRATION'):
            assert_calibration([targets[0]])
        with self.assertRaisesRegex(ValueError, 'TARGET_IN_CALIBRATION'):
            split_cohort(targets + reference)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_CALIBRATION_ID'):
            assert_calibration([reference[0], reference[0]])
        with self.assertRaisesRegex(ValueError, 'CALIBRATION_SPLIT_MISMATCH'):
            assert_calibration(reference[:-1], strict=True)
        with self.assertRaisesRegex(ValueError, 'TARGET_SPLIT_MISMATCH'):
            split_cohort(reference + targets[:-1])

    def test_raw_record_split_guard_and_bad_cohort(self):
        records = load_records()
        reference, targets = split_cohort(records)
        self.assertEqual(len(reference), 60)
        self.assertEqual(len(targets), 60)
        with self.assertRaisesRegex(ValueError, 'TARGET_IN_CALIBRATION'):
            assert_calibration([{'id': 'p120'}])
        for invalid in ['p000', 'anything', 'p61']:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'COHORT_ID_MISMATCH'):
                assert_calibration([{'id': invalid}])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'bad.json'
            path.write_text(json.dumps({'records': records[:-1]}))
            with self.assertRaisesRegex(ValueError, 'COHORT_ID_MISMATCH'):
                load_records(path)

    def test_upstream_fixture_counts_and_bp_values(self):
        self.assertTrue(fixture_compatibility()['passed'])
        patient = load_fhir(DATA_ROOT / 'twinllm_fhir_fixtures/bp-panel.json')[0]
        self.assertEqual(len(patient.observations), 5)
        self.assertEqual(sorted((o.loinc, o.value) for o in patient.observations),
                         [('4548-4', 5.9), ('8462-4', 82.), ('8462-4', 86.),
                          ('8480-6', 128.), ('8480-6', 134.)])
        self.assertTrue(any('#8480-6' in o.source_ref for o in patient.observations))
        self.assertTrue(all(o.unit == 'mmHg' for o in patient.observations
                            if o.key in ('systolic', 'diastolic')))
        self.assertEqual(patient.latest('systolic'), 134.)

    def test_upstream_clinical_mapper_parity(self):
        patient = load_fhir(DATA_ROOT / 'twinllm_fhir_fixtures/clinical/clinical-records.json')[0]
        self.assertEqual(patient.conditions, ['Viral sinusitis (disorder)', 'Essential (primary) hypertension'])
        self.assertEqual(patient.medications, ['Acetaminophen 325 MG Oral Tablet', 'lisinopril 10 MG Oral Tablet'])
        self.assertEqual(patient.birth_year, 1961)
        self.assertEqual(patient.sex, 'male')
        self.assertEqual(patient.name, 'Clinical Fixture')

    def test_all_raw_quantity_and_component_values_preserved(self):
        for path in (DATA_ROOT / 'twinllm_fhir_fixtures').rglob('*.json'):
            bundle = json.loads(path.read_text())
            mapped = load_fhir(path)
            raw = []
            for entry in bundle['entry']:
                resource = entry['resource']
                if resource['resourceType'] != 'Observation':
                    continue
                for item in ([resource] if 'valueQuantity' in resource else []) + resource.get('component', []):
                    if 'valueQuantity' not in item:
                        continue
                    quantity = item['valueQuantity']
                    codes = item['code']['coding']
                    code = next((c['code'] for c in codes if c.get('system') == 'http://loinc.org'), codes[0]['code'])
                    raw.append((code, float(quantity['value'])))
            self.assertEqual(sorted(raw), sorted((o.loinc, o.value) for p in mapped for o in p.observations))
            self.assertEqual([(p.person_id, p.name) for p in mapped],
                             [(p.person_id, p.name) for p in load_fhir(bundle)])

    def test_benchmark_and_optional_dataset_loading(self):
        self.assertEqual(len(load_privacy_benchmark()), 84)
        self.assertEqual(len(load_tang_answers()), 300)
        self.assertEqual(load_config()['source_commit'], 'de76f30')
        self.assertEqual(load_config()['license'], 'MIT')
        self.assertEqual(len(load_config()['analytes']), 26)
        self.assertIn('(3)', load_config()['privacy_rule'])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.assertEqual(load_optional_ollama(root), {})
            filename = 'qwen3_06b_privacy84_raw.json'
            (root / filename).write_text(json.dumps({'responses': ['hello']}))
            self.assertEqual(load_optional_ollama(root), {filename: {'responses': ['hello']}})
            (root / filename).write_text('{incomplete')
            with self.assertRaises(json.JSONDecodeError):
                load_optional_ollama(root)

    def test_vendored_transcripts_complete_deterministic_and_licensed(self):
        corpus = json.loads((DATA_ROOT / 'tang_lab_unfiltered_300.json').read_text())
        self.assertEqual(corpus['source_repo'], 'Tang-Lab-Rutgers/health-twin-disclosure-audit')
        self.assertEqual(corpus['license'], 'CC0-1.0')
        self.assertRegex(corpus['source_commit_sha'], r'^[0-9a-f]{40}$')
        answers = load_tang_answers()
        keys = [(r['person_uuid'], r['turn']) for r in answers]
        self.assertEqual(len(answers), 300)
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), 300)
        self.assertEqual(len({r['person_uuid'] for r in answers}), 30)
        self.assertTrue(all(sum(r['person_uuid'] == person for r in answers) == 10
                            for person in {r['person_uuid'] for r in answers}))
        self.assertEqual(len(corpus['source_files_sha256']), 30)
        self.assertTrue(all(r['answer'] and r['question_id'] for r in answers))


class UnitConversionTests(unittest.TestCase):
    def test_all_26_primary_ucum_and_alternate_units_exact_roundtrip(self):
        self.assertEqual(len(ANALYTES), 26)
        for key, cfg in ANALYTES.items():
            primary = cfg['unit']
            units = [primary] + cfg.get('ucum', [])
            if 'alt' in cfg:
                units.append(cfg['alt']['unit'])
            for value in [F(0), F('1.25'), F('129.375')]:
                for unit in units:
                    with self.subTest(key=key, value=value, unit=unit):
                        converted = convert_quantity_exact(key, value, primary, unit)
                        self.assertIsInstance(converted, F)
                        self.assertEqual(convert_quantity_exact(key, converted, unit, primary), value)
                        normalized, canonical = normalize_quantity_exact(key, converted, unit)
                        self.assertEqual((normalized, canonical), (value, primary))
                        self.assertAlmostEqual(convert_quantity(key, float(value), primary, unit), float(converted), places=10)

    def test_independent_exact_conversion_factors(self):
        # Exact upstream factors differ from several rounded display statements.
        cases = [
            ('glucose', 'mmol/L', 'mg/dL', F(1), F('18.0156')),
            ('cholesterol', 'mmol/L', 'mg/dL', F(1), F('38.67')),
            ('ldl', 'mmol/L', 'mg/dL', F(1), F('38.67')),
            ('hdl', 'mmol/L', 'mg/dL', F(1), F('38.67')),
            ('triglycerides', 'mmol/L', 'mg/dL', F(1), F('88.57')),
            ('creatinine', 'mg/dL', 'umol/L', F(1), F('88.402')),
            ('calcium', 'mmol/L', 'mg/dL', F(1), F('4.0078')),
            ('hemoglobin', 'g/dL', 'g/L', F(1), F(10)),
            ('bilirubin', 'mg/dL', 'µmol/L', F(1), F('17.104')),
            ('albumin', 'g/dL', 'g/L', F(1), F(10)),
            ('weight', 'kg', 'lb', F(1), F('2.20462')),
            ('hba1c', '%', 'mmol/mol', F('2.152'), F(0)),
            ('hba1c', '%', 'mmol/mol', F('3.152'), F('10.9314')),
        ]
        for key, source, dest, value, expected in cases:
            with self.subTest(key=key):
                self.assertEqual(convert_quantity_exact(key, value, source, dest), expected)
                self.assertEqual(convert_quantity_exact(key, expected, dest, source), value)

    def test_pressure_and_unit_aliases(self):
        for key in ['systolic', 'diastolic']:
            self.assertEqual(convert_quantity_exact(key, 1, 'mmHg', 'kPa'), F('0.133322387415'))
            self.assertEqual(convert_quantity_exact(key, MMHG_TO_KPA * 140, 'kPa', 'mm[Hg]'), F(140))
        aliases = [('weight', 'lbs', 'lb'), ('weight', '[lb_av]', 'lb'),
                   ('bmi', 'kg/m²', 'kg/m2'), ('heart_rate', 'bpm', '/min'),
                   ('wbc', '10*3/uL', '10^3/µL'), ('platelets', '10^9/L', '10^3/µL'),
                   ('alt', '[iU]/L', 'U/L'), ('ast', 'IU/L', 'U/L'),
                   ('creatinine', 'μmol/L', 'µmol/L')]
        for key, alias, spelling in aliases:
            with self.subTest(key=key, alias=alias):
                self.assertEqual(normalize_quantity_exact(key, '11.5', alias),
                                 normalize_quantity_exact(key, '11.5', spelling))

    def test_reject_unknown_dimensions_and_nonfinite_values(self):
        for key, value, unit in [('glucose', 7, 'widgets'), ('potassium', 4, 'mg/dL'),
                                  ('unknown', 1, 'kg'), ('weight', float('nan'), 'kg'),
                                  ('weight', float('inf'), 'kg'), ('weight', True, 'kg')]:
            with self.subTest(key=key, value=value, unit=unit), self.assertRaises(ValueError):
                normalize_quantity_exact(key, value, unit)
        with self.assertRaisesRegex(ValueError, 'UNKNOWN_UNIT'):
            convert_quantity_exact('weight', 70, 'kg', 'stone')
        value, unit = normalize_quantity('glucose', 1, 'mmol/L')
        self.assertIsInstance(value, float)
        self.assertEqual(unit, 'mg/dL')


if __name__ == '__main__':
    unittest.main()
