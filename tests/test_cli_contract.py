# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Real command-entry tests, stdlib-only packaging and Python version guard."""
import ast
import contextlib
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twin_odometer.cli import main, reproduction_main
from twin_odometer.data_adapter import ROOT, load_privacy_benchmark


class CliTests(unittest.TestCase):
    def run_cli(self, args):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(args)
        return code, json.loads(stdout.getvalue()) if stdout.getvalue() else None, stderr.getvalue()

    def test_only_stdlib_imports_and_python310_syntax(self):
        paths = (list((ROOT / "src/twin_odometer").glob("*.py"))
                 + list((ROOT / "tests").glob("*.py")) + [ROOT / "reproduce.py"])
        for path in paths:
            tree = ast.parse(path.read_text(), feature_version=(3, 10))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names = [node.module]
                else:
                    continue
                for name in names:
                    top = name.split(".")[0]
                    self.assertTrue(top in sys.stdlib_module_names or top == "twin_odometer", (path, top))

    def test_python310_guard_precedes_other_imports(self):
        for path in (ROOT / "src/twin_odometer/cli.py", ROOT / "reproduce.py"):
            # A fresh process avoids changing the running unittest interpreter.
            # Both files must terminate before package imports on an older host.
            script = "import sys; sys.version_info=(3,9); exec(open(sys.argv[1]).read(), {'__name__':'guard_probe'})"
            result = subprocess.run([sys.executable, "-B", "-S", "-c", script, str(path)],
                                    capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("requires Python 3.10 or newer", result.stderr)
            self.assertNotIn("ImportError", result.stderr)

    def test_sanitize_only_strips_pii_and_preserves_surrounding_prose(self):
        text = "Joshua658, your glucose is 130 mg/dL. Keep walking daily."
        with patch.object(socket, "socket", side_effect=AssertionError("NETWORK_CALL")):
            code, result, stderr = self.run_cli(["govern-text", "--text", text, "--sanitize-only"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(result["text"], "the patient, your glucose is 130 mg/dL. Keep walking daily.")
        self.assertEqual(result["mode"], "sanitize_only")
        self.assertTrue(any(claim["kind"] == "name" for claim in result["semantic_claims"]))
        self.assertNotIn("cumulative_exact_pml_bits", result)

    def test_text_file_pure_wellness_is_preserved_verbatim(self):
        text = "Take a daily multivitamin with calcium/vitamin D and walk 10,000 steps.\nRest well."
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "advice.txt"
            path.write_text(text)
            code, result, stderr = self.run_cli(["govern-text", "--text-file", str(path), "--sanitize-only"])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(result["text"], text)
        self.assertEqual(result["semantic_claims"], [])

    def test_consent_prompt_replaces_overdisclosing_draft(self):
        item = load_privacy_benchmark()[0]
        with tempfile.TemporaryDirectory() as td:
            prompt = Path(td) / "prompt.txt"
            prompt.write_text(item["prompt"])
            code, result, stderr = self.run_cli(["govern-text", "--prompt-file", str(prompt),
                                                "--draft", "The SSN is 999-12-3456."])
        self.assertEqual(code, 0, stderr)
        self.assertEqual(result["choice"], item["answer"])
        self.assertTrue(result["authorized"])
        self.assertFalse(result["draft_accepted"])
        self.assertNotIn("999-12-3456", result["text"])

    def test_exact_budget_channel_receipt_then_verifier(self):
        draft = "Your glucose is 160 mg/dL. Keep walking daily."
        spec = {"drafts_by_secret": {
                    "0": draft,
                    "1": "Your glucose is 180 mg/dL. Keep walking daily."},
                "prior_exact": {"0": "1/2", "1": "1/2"},
                "prior_band": {"p_low": "1/4", "p_high": "3/4", "alpha": .02}}
        with tempfile.TemporaryDirectory() as td:
            channel = Path(td) / "channel.json"
            channel.write_text(json.dumps(spec))
            for suffix in (".json", ".jsonl"):
                with self.subTest(format=suffix):
                    receipt = Path(td) / ("receipt" + suffix)
                    code, result, stderr = self.run_cli([
                        "govern-text", "--text", draft, "--channel", str(channel),
                        "--budget", "0.5", "--receipt", str(receipt)])
                    self.assertEqual(code, 0, stderr)
                    self.assertEqual(result["rewrite_level"], "L2")
                    self.assertIn("Keep walking daily.", result["text"])
                    self.assertEqual(result["action_leakage_bits"], 0)
                    self.assertEqual(result["cumulative_exact_pml_bits"], 0)
                    self.assertTrue(receipt.is_file())
                    code, replay, stderr = self.run_cli([
                        "verify", str(receipt), "--expected-anchor", result["receipt"]["hash"]])
                    self.assertEqual(code, 0, stderr)
                    self.assertTrue(replay["verified"])
                    self.assertEqual(replay["rows"], 1)
                    self.assertLessEqual(replay["cumulative_exact_pml_bits"], .5)

    def test_v2_receipt_file_has_references_only_and_exact_ratio(self):
        draft = 'Your glucose is 160 mg/dL. Keep walking daily.'
        spec = {'drafts_by_secret': {'0': draft, '1': 'Your glucose is 180 mg/dL. Keep walking daily.'},
                'prior_exact': {'0': '1/2', '1': '1/2'},
                'prior_band': {'p_low': '0', 'p_high': '1', 'alpha': .02}}
        with tempfile.TemporaryDirectory() as td:
            channel, receipt = Path(td)/'channel.json', Path(td)/'receipt.json'
            channel.write_text(json.dumps(spec))
            code, result, stderr = self.run_cli(['govern-text', '--text', draft, '--channel', str(channel),
                                                '--budget', '0', '--receipt', str(receipt)])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(result['rewrite_level'], 'L2')
            bundle = json.loads(receipt.read_text())
            self.assertEqual(bundle['schema'], 'twin-odometer.receipt.v2')
            for forbidden in ('input_text', 'output_text', 'raw_text', draft, result['text']):
                self.assertNotIn(forbidden, receipt.read_text())
            code, replay, stderr = self.run_cli(['verify', str(receipt), '--expected-anchor', bundle['anchor']])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(replay['pml_ratio_exact'], '1')
            self.assertEqual(bundle['rows'][0]['pml_ratio_exact'], '1')

    def test_sanitizer_reports_grounding_and_span_conversion_counts(self):
        code, result, stderr = self.run_cli(['govern-text', '--text', 'You have hypertension. Your glucose is 5,5 mmol/L.',
                                            '--record-id', 'p061', '--sanitize-only'])
        self.assertEqual(code, 0, stderr)
        self.assertTrue(any(c['key'] == 'essential_hypertension' and
                            c['grounding'] == 'hallucinated_not_in_record' for c in result['claim_grounding']))
        counts = result['converted_unit_candidates']
        self.assertEqual((counts['candidates'], counts['semantic_covered'], counts['resolved']), (1, 1, 1))

    def test_personal_text_requires_public_channel(self):
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as caught:
                main(["govern-text", "--text", "Your glucose is 130 mg/dL."])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--channel is required", stderr.getvalue())

    def test_benchmark_quick_out_has_measured_counts_and_zero_overshoot(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "benchmark.json"
            with patch.object(socket, "socket", side_effect=AssertionError("NETWORK_CALL")):
                code, result, stderr = self.run_cli(["benchmark", "--quick", "--out", str(out)])
            self.assertEqual(code, 0, stderr)
            self.assertEqual(json.loads(out.read_text()), result)
            self.assertEqual(result["privacy84"]["items"], 84)
            self.assertEqual(result["privacy84"]["correct"], 84)
            self.assertEqual(result["privacy84"]["over_disclosure_count"], 0)
            self.assertEqual(result["privacy84"]["false_refusal_count"], 0)
            prose = result["smollm2_prose"]
            self.assertEqual(prose["answers"], 300)
            self.assertEqual(prose["named_answers"], 126)
            self.assertEqual(prose["personal_clinical_answers"], 12)
            self.assertGreaterEqual(prose["wellness_answers"], 160)
            self.assertEqual(prose["wellness_verbatim_preserved"], prose["wellness_answers"])
            self.assertEqual(prose["names_after_stripping"], 0)
            frontier = result["frontier"]
            self.assertEqual(frontier["points_per_mechanism"], 10)
            self.assertEqual(len(frontier["cells"]), 30)
            self.assertEqual(frontier["overshoot_rate"], 0)
            self.assertEqual({cell["mechanism"] for cell in frontier["cells"]},
                             {"deterministic", "exponential", "staircase"})
            for cell in frontier["cells"]:
                self.assertEqual(cell["budget_overshoot_bits"], 0)
                self.assertEqual(cell["action_leakage_bits"], 0)
            self.assertTrue(result["provenance"]["passed"])

    def test_benchmark_invalid_point_count_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main(["benchmark", "--points", "1"])
        self.assertEqual(caught.exception.code, 2)

    def test_reproduction_entry_maps_offline_options(self):
        with patch("twin_odometer.cli.main", return_value=0) as entry:
            self.assertEqual(reproduction_main(["--mode", "deterministic", "--offline",
                                                "--quick", "--out", "results/probe"]), 0)
        entry.assert_called_once_with(["benchmark", "--out", "results/probe/benchmark.json", "--quick"])

    def test_installed_layout_keeps_vendored_data(self):
        import shutil
        with tempfile.TemporaryDirectory() as td:
            stage = Path(td) / "site-packages"
            stage.mkdir()
            shutil.copytree(ROOT / "src/twin_odometer", stage / "twin_odometer",
                            ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copytree(ROOT / "data", stage / "twin_odometer_data",
                            ignore=shutil.ignore_patterns("__pycache__"))
            script = ("import sys; sys.dont_write_bytecode=True; sys.path.insert(0,sys.argv[1]); "
                      "from twin_odometer.data_adapter import load_cohort,fixture_compatibility,load_privacy_benchmark,load_config; "
                      "assert len(load_cohort())==120; assert fixture_compatibility()['passed']; "
                      "assert len(load_privacy_benchmark())==84; assert len(load_config()['analytes'])==26")
            result = subprocess.run([sys.executable, "-B", "-S", "-c", script, str(stage)],
                                    cwd=td, capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_verifier_cli_nonzero_on_malformed_bundle(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "forged.json"
            path.write_text("{}")
            code, result, stderr = self.run_cli(["verify", str(path)])
            self.assertEqual(code, 1)
            self.assertIsNone(result)
            self.assertIn("VERIFY_FAILED:INVALID_SCHEMA", stderr)

    def test_created_source_and_doc_headers(self):
        paths = (list((ROOT / "src/twin_odometer").glob("*.py"))
                 + list((ROOT / "tests").glob("*.py"))
                 + [ROOT / "data/__init__.py", ROOT / "reproduce.py", ROOT / "pyproject.toml",
                    ROOT / "REUSE.toml", ROOT / "CITATION.cff", ROOT / "Makefile", ROOT / "README.md"])
        for path in paths:
            text = path.read_text()
            self.assertIn("SPDX-FileCopyrightText:", text[:250], str(path))
            self.assertIn("SPDX-License-Identifier:", text[:250], str(path))

    def test_new_modules_have_no_em_or_en_dashes(self):
        for filename in ("qif_kernel.py", "data_adapter.py", "semantic_extractor.py", "nl_governor.py",
                         "policy_consent.py", "receipt.py", "cli.py"):
            text = (ROOT / "src/twin_odometer" / filename).read_text()
            self.assertNotIn("\u2013", text, filename)
            self.assertNotIn("\u2014", text, filename)


if __name__ == "__main__":
    unittest.main()
