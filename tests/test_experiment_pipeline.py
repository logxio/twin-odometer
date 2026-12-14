# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end offline reproduction and independent experiment regressions."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from twin_odometer.data_adapter import ROOT, load_cohort
from twin_odometer.experiments import run_bootstrap, run_rational_oracle
from twin_odometer.receipt import verify_receipt_bundle


class ExperimentTests(unittest.TestCase):
    def test_bootstrap_partitions_and_exact_denominators(self):
        cohort = load_cohort()
        result = run_bootstrap(cohort, resamples=3)
        self.assertEqual(result, run_bootstrap(cohort, resamples=3))
        self.assertEqual(result['seed'], 7301)
        self.assertEqual(result['evaluations'], 3 * 60 * 8)
        for split in result['split_details']:
            ids = set(split['reference_ids'])
            self.assertEqual(len(ids), 60)
            for index, attr in enumerate(result['attributes']):
                total = sum(p.sensitive(attr) for p in cohort)
                self.assertEqual(split['reference_positive_counts'][index] +
                                 split['target_positive_counts'][index], total)
        for method, count in result['violation_counts'].items():
            self.assertEqual(count, sum(s['violations'][method] for s in result['split_details']))
            self.assertEqual(count, sum(v[method] for v in result['per_attribute_violation_counts'].values()))
        self.assertLessEqual(result['violation_counts']['cp_alpha_002'],
                             result['violation_counts']['cp_alpha_005'])

    def test_rational_oracle_detects_broken_accounting(self):
        self.assertTrue(run_rational_oracle()['passed'])
        with patch('twin_odometer.experiments.robust_pml_bits', return_value=0.):
            result = run_rational_oracle()
        self.assertFalse(result['passed'])
        self.assertGreater(result['max_abs_err'], .1)

    def test_offline_hook_denies_socket_and_dns(self):
        script = '''
from twin_odometer.experiments import install_offline_audit_hook
import socket
state = install_offline_audit_hook()
for call in (lambda: socket.socket(), lambda: socket.getaddrinfo('localhost', 80)):
    try:
        call()
    except PermissionError as exc:
        assert str(exc).startswith('OFFLINE_SOCKET_DENIED:')
    else:
        raise AssertionError('socket audit bypass')
assert state['denied_events'] == 3
'''
        result = subprocess.run([sys.executable, '-B', '-S', '-c', script],
                                env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')),
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_readonly_checkout_empty_path_separate_output_and_tampers(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            checkout, output = root / 'checkout', root / 'output'
            shutil.copytree(ROOT / 'src', checkout / 'src', ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copytree(ROOT / 'data', checkout / 'data', ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copyfile(ROOT / 'reproduce.py', checkout / 'reproduce.py')
            paths = list(checkout.rglob('*')) + [checkout]
            for path in paths:
                path.chmod(0o555 if path.is_dir() else 0o444)
            try:
                env = dict(os.environ, PATH='', PYTHONDONTWRITEBYTECODE='1', PYTHONPATH='')
                result = subprocess.run([sys.executable, '-S', str(checkout / 'reproduce.py'),
                                         '--mode', 'deterministic', '--offline', '--quick', '--out', str(output)],
                                        cwd=root, env=env, capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
                summary = json.loads((output / 'summary.json').read_text())
                self.assertEqual(summary['gates_passed'], 8)
                self.assertEqual(summary['gates_total'], 8)
                self.assertEqual(set(summary['acceptance_gates'].values()), {'PASS'})
                self.assertTrue(summary['offline_audit']['socket_self_test_passed'])
                self.assertEqual(summary['offline_audit']['unexpected_socket_attempts'], 0)
                self.assertLess(summary['peak_rss_mib'], 4096)
                frontier = json.loads((output / 'nl_frontier.json').read_text())
                self.assertEqual(frontier['points_per_mechanism'], 25)
                self.assertEqual(len(frontier['cells']), 75)
                receipts = json.loads((output / 'receipt_verification.json').read_text())
                self.assertEqual(receipts['verified_bundles'], 60)
                self.assertEqual(receipts['tamper_probes']['rejected'], 6)
                self.assertEqual(receipts['tamper_probes']['attacks']['rehashed_action_flip']['code'],
                                 'ACTION_POLICY_MISMATCH')
                self.assertEqual(len(list((output / 'sample_receipts').glob('*.json'))), 60)
                sample = verify_receipt_bundle(output / 'sample_receipts/p066.json')
                self.assertEqual(sample['rows'], 6)
                self.assertGreater(sample['cumulative_exact_pml_bits'], 0)
                self.assertEqual(verify_receipt_bundle(output / 'sample_receipts/p066.jsonl')['anchor'], sample['anchor'])
                self.assertFalse(list(checkout.rglob('__pycache__')))
                self.assertFalse(list(output.rglob('*.sqlite*')))
            finally:
                for path in paths:
                    path.chmod(0o755 if path.is_dir() else 0o644)

    def test_corrupt_provenance_fails_with_nonzero_exit(self):
        script = '''
from twin_odometer.experiments import run_all_experiments
from unittest.mock import patch
with patch('twin_odometer.data_adapter.verify_provenance', side_effect=ValueError('PROVENANCE_MISMATCH')):
    run_all_experiments()
'''
        result = subprocess.run([sys.executable, '-B', '-S', '-c', script],
                                env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')),
                                capture_output=True, text=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('PROVENANCE_MISMATCH', result.stderr)

    def test_measured_svgs_are_valid_narrow_and_deterministic(self):
        import xml.etree.ElementTree as ET
        from twin_odometer.plots import FIGURES, LEGACY, generate_all_plots
        inputs = ('nl_frontier.json', 'real_llm_eval.json', 'bootstrap_200.json',
                  'receipt_verification.json', 'rational_oracle.json', 'fhir_fixtures.json')
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in inputs:
                shutil.copyfile(ROOT / 'results' / 'cpu' / name, out / name)
            (out / LEGACY[0]).write_text('<svg/>')
            status = generate_all_plots(out)
            self.assertEqual(status, {'status': 'generated', 'figures': list(FIGURES)})
            self.assertFalse(any((out / name).exists() for name in LEGACY))
            first = {name: (out / name).read_bytes() for name in FIGURES}
            generate_all_plots(out)
            for name in FIGURES:
                raw = (out / name).read_bytes()
                self.assertEqual(raw, first[name], name)
                text = raw.decode('utf-8')
                self.assertTrue(text.startswith('<!-- SPDX-FileCopyrightText: 2026 TwinOdometer Contributors -->\n'
                                                '<!-- SPDX-License-Identifier: CC-BY-4.0 -->\n'))
                self.assertNotIn('\u2014', text)
                self.assertNotIn('\u2013', text)
                root = ET.fromstring(raw)
                self.assertLessEqual(int(root.get('width')), 830)


if __name__ == '__main__':
    unittest.main()
