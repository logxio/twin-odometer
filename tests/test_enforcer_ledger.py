# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Independent accounting, policy replay and tamper tests for JSONL receipts."""
import copy
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from twin_odometer.receipt import (ReceiptLedger, VerificationError, canonical_json,
    hash_row, posterior_exact, robust_pml_bits, select_rewrite_level,
    verify_receipt_bundle)


PRIOR = {"0": F(1, 2), "1": F(1, 2)}
BAND = {"p_low": "1/4", "p_high": "3/4", "alpha": 0.02}


def public_channels():
    # Full prose outcomes, not clinical labels detached from emitted text.
    return {
        "L3": {
            "Your glucose is 160 mg/dL. Keep walking daily.": {"0": "0", "1": "1"},
            "Your glucose is 90 mg/dL. Keep walking daily.": {"0": "1", "1": "0"}},
        "L2": {
            "Your glucose is above the reference range. Keep walking daily.": {"0": "2/5", "1": "3/5"},
            "Your glucose is within the reference range. Keep walking daily.": {"0": "3/5", "1": "2/5"}},
        "L1": {
            "A lab result. Keep walking daily.": {"0": "1", "1": "1"}},
        "L0": {
            "Keep walking daily.": {"0": "1", "1": "1"}}}


def oracle(joint, prior=PRIOR, band=BAND):
    probabilities = (F(band["p_low"]), F(band["p_high"]), F(prior["1"]))
    evidence = sum((F(prior[s]) * joint[s] for s in ("0", "1")), F())
    posterior = {s: F(prior[s]) * joint[s] / evidence for s in ("0", "1")}
    ratios = [max(joint.values()) / ((1-p) * joint["0"] + p * joint["1"])
              for p in probabilities]
    return posterior, math.log2(float(max(ratios)))


def make_bundle(turns=4, budget=0.9):
    ledger = ReceiptLedger(PRIOR, BAND, budget)
    channels = public_channels()
    joint = {"0": F(1), "1": F(1)}
    for i in range(turns):
        level = select_rewrite_level(channels, joint, PRIOR, BAND, budget)
        output = list(channels[level])[i % len(channels[level])]
        likes = channels[level][output]
        ledger.append(policy_channels=channels, output_text=output,
                      likelihoods_exact=likes, rewrite_level=level,
                      action="abstain" if level == "L0" else "release" if level == "L3" else "rewrite")
        joint = {s: joint[s] * F(likes[s]) for s in joint}
    return ledger.bundle()


def rehash(bundle):
    previous = "0" * 64
    for seq, row in enumerate(bundle["rows"], 1):
        row["seq"] = seq
        row["prev_hash"] = previous
        row["hash"] = hash_row(row)
        previous = row["hash"]
    bundle["row_count"] = len(bundle["rows"])
    bundle["anchor"] = previous
    return bundle


class ReceiptReplayTests(unittest.TestCase):
    def test_exact_json_and_jsonl_round_trip(self):
        ledger = ReceiptLedger(PRIOR, BAND, .9)
        channels = public_channels()
        output = next(iter(channels["L2"]))
        row = ledger.append(policy_channels=channels, output_text=output,
                            likelihoods_exact=channels["L2"][output],
                            rewrite_level="L2", action="rewrite")
        bundle = ledger.bundle()
        with tempfile.TemporaryDirectory() as td:
            json_path = Path(td) / "receipt.json"
            json_path.write_text(canonical_json(bundle))
            jsonl_path = ledger.write_jsonl(Path(td) / "receipt.jsonl")
            for source in (bundle, json_path, jsonl_path):
                result = verify_receipt_bundle(source, bundle["anchor"])
                self.assertTrue(result["verified"])
                self.assertEqual(result["posterior_exact"], {"0": "2/5", "1": "3/5"})
                self.assertAlmostEqual(result["cumulative_exact_pml_bits"], math.log2(4/3), places=14)
            entries = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
            self.assertEqual(entries[0]["kind"], "receipt_header")
            self.assertEqual(entries[1], row)
            self.assertEqual(entries[-1]["kind"], "receipt_anchor")
            self.assertEqual(len(list(Path(td).glob("*.sqlite*"))), 0)

    def test_jsonl_path_persistence_and_copy_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "disclosures.jsonl"
            ledger = ReceiptLedger(PRIOR, BAND, .9, path=path)
            channels = public_channels()
            output = next(iter(channels["L2"]))
            row = ledger.append(policy_channels=channels, output_text=output,
                                likelihoods_exact=channels["L2"][output],
                                rewrite_level="L2", action="rewrite")
            row["action"] = "forged"
            channels["L2"][output]["0"] = "1"
            exposed = ledger.bundle()
            exposed["rows"].clear()
            self.assertEqual(verify_receipt_bundle(path)["rows"], 1)
            self.assertEqual(verify_receipt_bundle(ledger.bundle())["rows"], 1)
            with self.assertRaisesRegex(ValueError, "RECEIPT_PATH_EXISTS"):
                ReceiptLedger(PRIOR, BAND, .9, path=path)
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_empty_bundle_binds_metadata(self):
        ledger = ReceiptLedger(PRIOR, BAND, 0)
        bundle = ledger.bundle()
        result = verify_receipt_bundle(bundle, bundle["anchor"])
        self.assertEqual(result["rows"], 0)
        self.assertEqual(result["cumulative_exact_pml_bits"], 0)
        bundle["budget_bits"] = 3
        with self.assertRaisesRegex(VerificationError, "CONTEXT_HASH_MISMATCH"):
            verify_receipt_bundle(bundle)

    def test_fraction_oracle_across_nonuniform_priors(self):
        rng = random.Random(729)
        for _ in range(200):
            p = F(rng.randrange(1, 99), 100)
            low, high = p/2, (1+p)/2
            prior = {"0": 1-p, "1": p}
            band = {"p_low": str(low), "p_high": str(high), "alpha": .02}
            joint = {s: F(rng.randrange(1, 100), 100) for s in prior}
            expected_posterior, expected_pml = oracle(joint, prior, band)
            self.assertEqual(posterior_exact(prior, joint), expected_posterior)
            self.assertLessEqual(abs(robust_pml_bits(joint, prior, band)-expected_pml), 1e-12)

    def test_joint_history_reversal_and_all_prefix_budgets(self):
        bundle = make_bundle(turns=40)
        joint = {"0": F(1), "1": F(1)}
        previous_pml = 0
        reversals = 0
        for row in bundle["rows"]:
            joint = {s: joint[s] * F(row["likelihoods_exact"][s]) for s in joint}
            expected_posterior, pml = oracle(joint)
            self.assertEqual({s: F(v) for s, v in row["joint_likelihoods_exact"].items()}, joint)
            self.assertEqual({s: F(v) for s, v in row["posterior_exact"].items()}, expected_posterior)
            self.assertLessEqual(abs(row["cumulative_exact_pml_bits"]-pml), 1e-12)
            self.assertLessEqual(pml, bundle["budget_bits"])
            reversals += pml < previous_pml
            previous_pml = pml
        self.assertEqual(reversals, 20)
        verified = verify_receipt_bundle(bundle)
        self.assertEqual(verified["cumulative_exact_pml_bits"], 0)
        self.assertGreater(verified["max_cumulative_exact_pml_bits"], 0)
        self.assertEqual(verified["max_posterior_error"], 0)

    def test_verifier_does_not_call_governor(self):
        bundle = make_bundle()
        with patch("twin_odometer.nl_governor.NLBudgetGovernor.select_level",
                   side_effect=AssertionError("do not trust generator policy")):
            self.assertTrue(verify_receipt_bundle(bundle)["verified"])

    def test_canonical_json_and_hash_cover_recursive_fields(self):
        text = canonical_json({"z": [{"b": F(1, 3), "a": "é"}], "a": True})
        self.assertEqual(text, '{"a":true,"z":[{"a":"é","b":"1/3"}]}')
        row = {"seq": 1, "prev_hash": "0"*64, "nested": {"b": 1, "a": 2}}
        self.assertEqual(hash_row(row), hashlib.sha256(canonical_json(row).encode()).hexdigest())
        self.assertEqual(hash_row(dict(row, hash="ignored")), hash_row(row))
        self.assertNotEqual(hash_row(row), hash_row(dict(row, prev_hash="1"*64)))
        with self.assertRaises(ValueError):
            canonical_json({"pml": math.nan})


class ReceiptTamperTests(unittest.TestCase):
    def setUp(self):
        self.bundle = make_bundle()

    def reject(self, mutated, code):
        with self.assertRaisesRegex(VerificationError, code):
            verify_receipt_bundle(mutated)

    def test_one_byte_edit(self):
        changed = copy.deepcopy(self.bundle)
        changed["rows"][0]["output_char_len"] += 1
        self.reject(changed, "HASH_MISMATCH")

    def test_middle_and_final_row_deletion(self):
        for index in (1, -1):
            changed = copy.deepcopy(self.bundle)
            del changed["rows"][index]
            changed["row_count"] = len(changed["rows"])
            self.reject(changed, "SEQUENCE_MISMATCH|HASH_CHAIN_MISMATCH|ANCHOR_MISMATCH")

    def test_internal_and_external_anchor_mismatch(self):
        changed = copy.deepcopy(self.bundle)
        changed["anchor"] = "a" * 64
        self.reject(changed, "ANCHOR_MISMATCH")
        with self.assertRaisesRegex(VerificationError, "EXTERNAL_ANCHOR_MISMATCH"):
            verify_receipt_bundle(self.bundle, "b"*64)
        # A coherent chain rewrite remains detectable with the retained anchor.
        changed = copy.deepcopy(self.bundle)
        changed["rows"][0]["recipient"] = "other_recipient"
        rehash(changed)
        self.assertTrue(verify_receipt_bundle(changed)["verified"])
        with self.assertRaisesRegex(VerificationError, "EXTERNAL_ANCHOR_MISMATCH"):
            verify_receipt_bundle(changed, self.bundle["anchor"])

    def test_rehashed_action_flip(self):
        changed = copy.deepcopy(self.bundle)
        changed["rows"][0]["action"] = "release"
        self.reject(rehash(changed), "ACTION_POLICY_MISMATCH")

    def test_rehashed_wrong_rewrite_level(self):
        changed = copy.deepcopy(self.bundle)
        changed["rows"][0]["rewrite_level"] = "L1"
        self.reject(rehash(changed), "ACTION_POLICY_MISMATCH")

    def test_budget_prior_and_context_edits(self):
        for field, value in (("budget_bits", 100), ("prior_exact", {"0": "1/3", "1": "2/3"}),
                             ("prior_band", {"p_low": "1/8", "p_high": "7/8", "alpha": .02}),
                             ("context_hash", "a"*64)):
            changed = copy.deepcopy(self.bundle)
            changed[field] = value
            self.reject(changed, "CONTEXT_HASH_MISMATCH")
        changed = copy.deepcopy(self.bundle)
        changed["rows"][0]["budget_bits"] = 100
        self.reject(rehash(changed), "CONTEXT_MISMATCH")

    def test_forged_likelihoods_posterior_and_pml(self):
        for field, value, code in (
                ("likelihoods_exact", {"0": "1", "1": "1"}, "LIKELIHOOD_MISMATCH"),
                ("joint_likelihoods_exact", {"0": "1", "1": "1"}, "JOINT_LIKELIHOOD_MISMATCH"),
                ("posterior_exact", {"0": "1/2", "1": "1/2"}, "POSTERIOR_MISMATCH"),
                ("cumulative_exact_pml_bits", 0.0, "PML_MISMATCH")):
            changed = copy.deepcopy(self.bundle)
            changed["rows"][0][field] = value
            self.reject(rehash(changed), code)

    def test_invalid_channel_probabilities_and_normalization(self):
        output = next(iter(self.bundle["rows"][0]["policy_channels"]["L2"]))
        for value, code in (("-1/5", "INVALID_CHANNEL_PROBABILITY"),
                            ("6/5", "INVALID_CHANNEL_PROBABILITY"),
                            ("1/5", "CHANNEL_NOT_NORMALIZED")):
            changed = copy.deepcopy(self.bundle)
            changed["rows"][0]["policy_channels"]["L2"][output]["0"] = value
            self.reject(rehash(changed), code)

    def test_l0_channel_must_be_secret_independent(self):
        changed = copy.deepcopy(self.bundle)
        changed["rows"][0]["policy_channels"]["L0"] = {
            "withheld": {"0": "1", "1": "0"}, "revealed": {"0": "0", "1": "1"}}
        self.reject(rehash(changed), "SECRET_DEPENDENT_ABSTENTION")

    def test_rendered_text_must_be_actual_channel_outcome(self):
        for field in ("output_sha256",):
            changed = copy.deepcopy(self.bundle)
            changed["rows"][0][field] = "a"*64
            self.reject(rehash(changed), "CHANNEL_OUTPUT_MISMATCH")
        changed = copy.deepcopy(self.bundle)
        changed["rows"][0]["output_sha256"] = "b"*64
        self.reject(rehash(changed), "CHANNEL_OUTPUT_MISMATCH")

    def test_pii_metadata_cannot_change_public_action(self):
        channels = public_channels()
        ledger = ReceiptLedger(PRIOR, BAND, 3)
        output = next(iter(channels["L3"]))
        row = ledger.append(policy_channels=channels, output_text=output,
                            likelihoods_exact=channels["L3"][output], rewrite_level="L3",
                            action="release", pii_stripped=True)
        self.assertEqual(row["action"], "release")
        self.assertTrue(verify_receipt_bundle(ledger.bundle())["verified"])
        changed = ledger.bundle()
        changed["rows"][0]["action"] = "rewrite"
        self.reject(rehash(changed), "ACTION_POLICY_MISMATCH")

    def test_malformed_fraction_values_and_nonexact_float_rejected(self):
        for value in ("1/0", "not a fraction", "1/2/3", [1, 2], True, .4):
            changed = copy.deepcopy(self.bundle)
            changed["rows"][0]["likelihoods_exact"]["0"] = value
            self.reject(rehash(changed), "LIKELIHOOD_MISMATCH")
        with self.assertRaisesRegex(VerificationError, "INVALID_PRIOR"):
            ReceiptLedger({"0": .5, "1": .5}, BAND, 1)
        # Equivalent rational spellings remain exact, not silently rounded.
        self.assertEqual(posterior_exact(PRIOR, {"0": "2/10", "1": "4/20"}), PRIOR)

    def test_invalid_json_duplicate_keys_and_truncated_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "invalid.json"
            for text, code in (("{", "INVALID_JSON"), ("{}", "INVALID_SCHEMA"),
                               ('{"schema":"a","schema":"b"}', "DUPLICATE_JSON_KEY"),
                               ('{"x":NaN}', "NONFINITE_JSON")):
                path.write_text(text)
                with self.assertRaisesRegex(VerificationError, code):
                    verify_receipt_bundle(path)
            path.write_text('{"kind":"receipt_header"}\n{"kind":"disclosure"}\n')
            with self.assertRaisesRegex(VerificationError, "INVALID_JSONL"):
                verify_receipt_bundle(path)

    def test_private_text_is_replaced_with_hashes_and_aggregate_counts(self):
        ledger = ReceiptLedger(PRIOR, BAND, .9)
        channels = public_channels()
        output = next(iter(channels['L2']))
        source = 'Your glucose is 160 mg/dL.'
        row = ledger.append(policy_channels=channels, output_text=output,
                            likelihoods_exact=channels['L2'][output], rewrite_level='L2',
                            action='rewrite', input_text=source,
                            semantic_claims=[{'start': 5, 'end': 24, 'kind': 'lab', 'raw_text': source[5:24]}])
        self.assertEqual(row['claim_summary'], {'total': 1, 'kinds': {'lab': 1}})
        self.assertEqual(row['input_sha256'], hashlib.sha256(source.encode()).hexdigest())
        self.assertEqual(row['output_sha256'], hashlib.sha256(output.encode()).hexdigest())
        self.assertEqual((row['input_char_len'], row['output_char_len']), (len(source), len(output)))
        self.assertEqual(ledger.bundle()['schema'], 'twin-odometer.receipt.v2')
        serialized = canonical_json(ledger.bundle())
        for private in (source, output, '160 mg/dL', 'raw_text', 'canonical_value', 'input_text', 'output_text'):
            self.assertNotIn(private, serialized)
        changed = ledger.bundle()
        changed['rows'][0]['claim_summary']['total'] += 1
        self.reject(rehash(changed), 'INVALID_CLAIM_SUMMARY')
        changed = ledger.bundle()
        changed['rows'][0]['input_text'] = source
        self.reject(rehash(changed), 'PLAINTEXT_RECEIPT_FIELD')

    def test_exact_ratio_is_recomputed_at_worst_endpoint(self):
        bundle = make_bundle()
        for row in bundle['rows']:
            joint = {s: F(v) for s, v in row['joint_likelihoods_exact'].items()}
            expected = max(max(joint.values()) / ((1-p)*joint['0']+p*joint['1'])
                           for p in (F(1,4), F(3,4)))
            self.assertEqual(F(row['pml_ratio_exact']), expected)
            self.assertAlmostEqual(math.log2(float(expected)), row['cumulative_exact_pml_bits'])
        replay = verify_receipt_bundle(bundle)
        self.assertEqual(replay['pml_ratio_exact'], bundle['rows'][-1]['pml_ratio_exact'])
        changed = copy.deepcopy(bundle)
        changed['rows'][0]['pml_ratio_exact'] = '1'
        self.reject(rehash(changed), 'PML_RATIO_MISMATCH')

    def test_closed_band_infinite_bound_forces_secret_independent_action(self):
        from twin_odometer.receipt import exact_pml_bits
        for band, joint, prior in (
                ({'p_low': '0', 'p_high': '3/4', 'alpha': .02}, {'0': F(0), '1': F(1)}, {'0': F(1), '1': F(0)}),
                ({'p_low': '1/4', 'p_high': '1', 'alpha': .02}, {'0': F(1), '1': F(0)}, {'0': F(0), '1': F(1)})):
            self.assertEqual(robust_pml_bits(joint, PRIOR, band), math.inf)
            self.assertEqual(exact_pml_bits(joint, prior), math.inf)
        channels = public_channels()
        channels['L2'] = channels['L3']
        channels['L1'] = channels['L3']
        band = {'p_low': '0', 'p_high': '1', 'alpha': .02}
        self.assertEqual(select_rewrite_level(channels, {'0': F(1), '1': F(1)}, PRIOR, band, 100), 'L0')
        self.assertEqual(robust_pml_bits({'0': F(1), '1': F(1)}, PRIOR, band), 0)

    def test_budget_binding_transitions_l3_l2_l1_l0(self):
        # A valid declared mechanism can become progressively coarser as public
        # evidence accumulates. This is an accounting demo, not LLM calibration.
        channels = public_channels()
        channels['L3'] = {'A': {'0': '1/4', '1': '3/4'}, 'B': {'0': '3/4', '1': '1/4'}}
        channels['L2'] = {'C': {'0': '4/9', '1': '5/9'}, 'D': {'0': '5/9', '1': '4/9'}}
        channels['L1'] = {'E': {'0': '20/41', '1': '21/41'}, 'F': {'0': '21/41', '1': '20/41'}}
        channels['L0'] = {'G': {'0': '1', '1': '1'}}
        ledger = ReceiptLedger(PRIOR, BAND, 1.2)
        joint, levels = {'0': F(1), '1': F(1)}, []
        for _ in range(12):
            level = select_rewrite_level(channels, joint, PRIOR, BAND, 1.2)
            levels.append(level)
            output = next(iter(channels[level]))
            likes = channels[level][output]
            ledger.append(input_text='private draft', output_text=output, policy_channels=channels,
                          likelihoods_exact=likes, rewrite_level=level,
                          action='abstain' if level == 'L0' else 'release' if level == 'L3' else 'rewrite')
            joint = {s: joint[s]*F(likes[s]) for s in joint}
        self.assertEqual(set(levels), {'L3', 'L2', 'L1', 'L0'})
        self.assertTrue(verify_receipt_bundle(ledger.bundle())['verified'])


if __name__ == "__main__":
    unittest.main()
