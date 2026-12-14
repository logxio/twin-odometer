# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical JSONL disclosure receipts and independent exact-rational replay.

The hash-chained audit design is inspired by TwinLLM #140: references and
hashes replace private plaintext values. This standalone v2 format is not an
upstream adapter. Hashes, lengths, counts, and likelihoods are owner-private
metadata, not a public zero-leakage certificate. Low-entropy hashes can be guessed.
The chain authenticates its bytes against a separately retained final anchor.
Replay certifies accounting for declared finite full-text channels. It cannot
certify whether an external language model obeys those declared probabilities.
"""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re


SCHEMA = "twin-odometer.receipt.v2"
ZERO_HASH = "0" * 64
LEVELS = ("L3", "L2", "L1", "L0")
HEX_HASH = re.compile(r"^[0-9a-f]{64}$")


class VerificationError(ValueError):
    """A stable machine-readable failure code plus optional diagnostic detail."""

    def __init__(self, code, detail=""):
        self.code = code
        super().__init__(code + (":" + detail if detail else ""))


def _jsonable(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def canonical_json(value):
    """The stable UTF-8, sorted-key representation used by the hash chain."""
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)


def hash_row(row):
    """Hash all row fields, including ``prev_hash``, except the hash itself."""
    return hashlib.sha256(canonical_json({key: value for key, value in row.items()
                                          if key != "hash"}).encode("utf-8")).hexdigest()


def _fraction(value, code="INVALID_FRACTION"):
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise VerificationError(code, "use an integer or exact fraction string")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError):
        raise VerificationError(code) from None


def _binary(values, code="INVALID_DISTRIBUTION", probability=False):
    if not isinstance(values, dict) or set(values) != {"0", "1"}:
        raise VerificationError(code, "expected binary secret domain")
    result = {key: _fraction(value, code) for key, value in values.items()}
    if any(value < 0 or (probability and value > 1) for value in result.values()):
        raise VerificationError(code)
    return result


def _prior_and_band(prior_exact, prior_band):
    prior = _binary(prior_exact, "INVALID_PRIOR", probability=True)
    if sum(prior.values()) != 1 or not all(prior.values()):
        raise VerificationError("INVALID_PRIOR", "both binary secrets need positive prior mass")
    if not isinstance(prior_band, dict):
        raise VerificationError("INVALID_PRIOR_BAND")
    low = _fraction(prior_band.get("p_low"), "INVALID_PRIOR_BAND")
    high = _fraction(prior_band.get("p_high"), "INVALID_PRIOR_BAND")
    if not 0 <= low <= prior["1"] <= high <= 1:
        raise VerificationError("INVALID_PRIOR_BAND")
    alpha = prior_band.get("alpha")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise VerificationError("INVALID_PRIOR_BAND")
    return prior, (low, high)


def _budget(value):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise VerificationError("INVALID_BUDGET")
    return float(value)


def _log2_fraction(value):
    # Separate integer logs handle arbitrarily long histories without float
    # underflow when probabilities are products of tiny rational quantities.
    if value <= 0:
        raise VerificationError("IMPOSSIBLE_OBSERVATION")
    try:
        ratio = float(value)
    except OverflowError:
        ratio = math.inf
    if math.isfinite(ratio) and ratio > 0:
        return math.log2(ratio)
    return math.log2(value.numerator) - math.log2(value.denominator)


def posterior_exact(prior_exact, joint_likelihoods):
    prior = _binary(prior_exact, "INVALID_PRIOR", probability=True)
    joint = _binary(joint_likelihoods, "INVALID_JOINT_LIKELIHOODS", probability=True)
    weights = {key: prior[key] * joint[key] for key in prior}
    evidence = sum(weights.values(), Fraction())
    if not evidence:
        raise VerificationError("IMPOSSIBLE_OBSERVATION")
    return {key: value / evidence for key, value in weights.items()}


def exact_pml_ratio(joint_likelihoods, prior_exact):
    """Full-domain likelihood ratio; zero evidence at a boundary returns infinity.

    This uses the closed-band limiting convention: a positive likelihood on a
    vanishing-mass secret can have unbounded leakage. It does not silently drop
    that secret from a confidence set's limiting support.
    """
    prior = _binary(prior_exact, "INVALID_PRIOR", probability=True)
    if sum(prior.values()) != 1:
        raise VerificationError("INVALID_PRIOR")
    joint = _binary(joint_likelihoods, "INVALID_JOINT_LIKELIHOODS", probability=True)
    if not any(joint.values()):
        raise VerificationError("IMPOSSIBLE_OBSERVATION")
    evidence = sum((prior[s]*joint[s] for s in prior), Fraction())
    return max(joint.values()) / evidence if evidence else math.inf


def exact_pml_bits(joint_likelihoods, prior_exact):
    ratio = exact_pml_ratio(joint_likelihoods, prior_exact)
    return math.inf if ratio == math.inf else max(0.0, _log2_fraction(ratio))


def robust_pml_ratio_exact(joint_likelihoods, prior_exact, prior_band):
    """Exact max_x J_x / sum_x p_x J_x at the worst band endpoint.

    The stored cumulative PML uses this robust ratio, not the nominal prior.
    """
    _, (low, high) = _prior_and_band(prior_exact, prior_band)
    joint = _binary(joint_likelihoods, "INVALID_JOINT_LIKELIHOODS", probability=True)
    p = low if joint['1'] >= joint['0'] else high
    return exact_pml_ratio(joint, {'0': 1-p, '1': p})


def robust_pml_bits(joint_likelihoods, prior_exact, prior_band):
    ratio = robust_pml_ratio_exact(joint_likelihoods, prior_exact, prior_band)
    return math.inf if ratio == math.inf else max(0.0, _log2_fraction(ratio))


def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def reference_channels(policy_channels):
    """Commit full-text outcome labels without retaining them in the receipt."""
    return {level: {text_sha256(output): row for output, row in outcomes.items()}
            for level, outcomes in policy_channels.items()}


def _channels(policy_channels):
    if not isinstance(policy_channels, dict) or set(policy_channels) != set(LEVELS):
        raise VerificationError("INVALID_POLICY_CHANNELS", "all four public levels are required")
    result = {}
    for level in LEVELS:
        channel = policy_channels[level]
        if not isinstance(channel, dict) or not channel:
            raise VerificationError("INVALID_POLICY_CHANNELS")
        outcomes = {}
        for output, row in channel.items():
            if not isinstance(output, str):
                raise VerificationError("INVALID_CHANNEL_OUTPUT")
            outcomes[output] = _binary(row, "INVALID_CHANNEL_PROBABILITY", probability=True)
        if any(sum((row[secret] for row in outcomes.values()), Fraction()) != 1 for secret in ("0", "1")):
            raise VerificationError("CHANNEL_NOT_NORMALIZED")
        if level == "L0" and any(row["0"] != row["1"] for row in outcomes.values()):
            raise VerificationError("SECRET_DEPENDENT_ABSTENTION")
        result[level] = outcomes
    return result


def select_rewrite_level(policy_channels, joint_likelihoods, prior_exact, prior_band, budget_bits):
    """Choose the most detailed level using only public history and channels.

    Every possible next output must fit the budget. The currently observed
    private draft and the target secret are deliberately absent from this API.
    """
    channels = _channels(policy_channels)
    joint = _binary(joint_likelihoods, "INVALID_JOINT_LIKELIHOODS", probability=True)
    budget = _budget(budget_bits)
    _prior_and_band(prior_exact, prior_band)
    for level in LEVELS:
        safe = True
        for row in channels[level].values():
            projected = {key: joint[key] * row[key] for key in joint}
            if not any(projected.values()):
                continue
            # No tolerance is added to the budget: overshoot is never licensed
            # by the numerical tolerance used for comparing reported bit values.
            if robust_pml_bits(projected, prior_exact, prior_band) > budget:
                safe = False
                break
        if safe:
            return level
    raise VerificationError("BUDGET_ALREADY_EXCEEDED")


def _header(bundle):
    return {key: bundle[key] for key in ("schema", "budget_bits", "prior_exact", "prior_band", "channel_scope")}


def _context_hash(bundle):
    return hashlib.sha256(canonical_json(_header(bundle)).encode("utf-8")).hexdigest()


def _same_rationals(actual, expected, code):
    if _binary(actual, code, probability=True) != expected:
        raise VerificationError(code)


def claim_summary(claims):
    """Aggregate kinds/counts only; never persist raw values or entity keys."""
    counts = {}
    for c in claims:
        kind = c.get('kind') if isinstance(c, dict) else c.kind
        if kind not in {'lab', 'name', 'phone', 'ssn', 'address', 'date',
                        'age_sex', 'other_person', 'medication', 'diagnosis',
                        'symptom', 'clinical_status'}:
            raise VerificationError('INVALID_CLAIM_SUMMARY')
        counts[kind] = counts.get(kind, 0) + 1
    return {'total': sum(counts.values()), 'kinds': counts}


def _verify_references(row):
    if {'input_text', 'output_text', 'semantic_claims', 'selected_channel_output'} & row.keys():
        raise VerificationError('PLAINTEXT_RECEIPT_FIELD')
    for side in ('input', 'output'):
        digest, length = row[side + '_sha256'], row[side + '_char_len']
        if not isinstance(digest, str) or not HEX_HASH.fullmatch(digest):
            raise VerificationError('INVALID_TEXT_REFERENCE')
        if isinstance(length, bool) or not isinstance(length, int) or length < 0:
            raise VerificationError('INVALID_TEXT_REFERENCE')
    summary = row['claim_summary']
    if not isinstance(summary, dict) or set(summary) != {'total', 'kinds'} or not isinstance(summary['kinds'], dict):
        raise VerificationError('INVALID_CLAIM_SUMMARY')
    allowed = {'lab', 'name', 'phone', 'ssn', 'address', 'date', 'age_sex',
               'other_person', 'medication', 'diagnosis', 'symptom', 'clinical_status'}
    if not set(summary['kinds']) <= allowed or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 0
            for n in [summary['total'], *summary['kinds'].values()]):
        raise VerificationError('INVALID_CLAIM_SUMMARY')
    if summary['total'] != sum(summary['kinds'].values()):
        raise VerificationError('INVALID_CLAIM_SUMMARY')
    if any(not HEX_HASH.fullmatch(output) for outcomes in _channels(row['policy_channels']).values() for output in outcomes):
        raise VerificationError('INVALID_CHANNEL_REFERENCE')


def _verify_row(row, seq, prev_hash, joint, bundle, context_hash):
    if not isinstance(row, dict):
        raise VerificationError("INVALID_ROW")
    required = {"seq", "kind", "direction", "recipient", "free_text_checked", "literal_346_count",
                "claim_summary", "input_sha256", "output_sha256", "input_char_len", "output_char_len", "pml_ratio_exact", "rewrite_level", "action", "prior_band", "likelihoods_exact",
                "joint_likelihoods_exact", "posterior_exact", "cumulative_exact_pml_bits", "prev_hash",
                "hash", "policy_channels", "policy_mode",
                "budget_bits", "context_hash"}
    if not required <= row.keys():
        raise VerificationError("MISSING_ROW_FIELD", ",".join(sorted(required - row.keys())))
    if isinstance(row["seq"], bool) or row["seq"] != seq:
        raise VerificationError("SEQUENCE_MISMATCH")
    if row["prev_hash"] != prev_hash:
        raise VerificationError("HASH_CHAIN_MISMATCH")
    if not isinstance(row["hash"], str) or not HEX_HASH.fullmatch(row["hash"]) or hash_row(row) != row["hash"]:
        raise VerificationError("HASH_MISMATCH")
    if row["context_hash"] != context_hash:
        raise VerificationError("CONTEXT_HASH_MISMATCH")
    if row["kind"] != "disclosure" or row["direction"] != "outbound" or not isinstance(row["recipient"], str) or not row["recipient"]:
        raise VerificationError("INVALID_LEDGER_METADATA")
    if row["free_text_checked"] is not True:
        raise VerificationError("UNCHECKED_FREE_TEXT")
    count = row["literal_346_count"]
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise VerificationError("INVALID_LITERAL_COUNT")
    if row["prior_band"] != bundle["prior_band"] or row["budget_bits"] != bundle["budget_bits"]:
        raise VerificationError("CONTEXT_MISMATCH")
    if row["policy_mode"] not in ("deterministic", "randomized"):
        raise VerificationError("INVALID_POLICY_MODE")
    _verify_references(row)
    chosen = select_rewrite_level(row["policy_channels"], joint, bundle["prior_exact"],
                                  bundle["prior_band"], bundle["budget_bits"])
    if row["rewrite_level"] != chosen:
        raise VerificationError("ACTION_POLICY_MISMATCH", "rewrite level")
    stripped = row.get("pii_stripped", False)
    if not isinstance(stripped, bool):
        raise VerificationError("INVALID_PII_ACTION")
    expected_action = "abstain" if chosen == "L0" else "rewrite" if chosen != "L3" else "release"
    if row["action"] != expected_action:
        raise VerificationError("ACTION_POLICY_MISMATCH", "action")
    outcomes = _channels(row["policy_channels"])[chosen]
    if row["output_sha256"] not in outcomes:
        raise VerificationError("CHANNEL_OUTPUT_MISMATCH")
    likelihoods = outcomes[row["output_sha256"]]
    _same_rationals(row["likelihoods_exact"], likelihoods, "LIKELIHOOD_MISMATCH")
    next_joint = {key: joint[key] * likelihoods[key] for key in joint}
    _same_rationals(row["joint_likelihoods_exact"], next_joint, "JOINT_LIKELIHOOD_MISMATCH")
    posterior = posterior_exact(bundle["prior_exact"], next_joint)
    _same_rationals(row["posterior_exact"], posterior, "POSTERIOR_MISMATCH")
    pml = robust_pml_bits(next_joint, bundle["prior_exact"], bundle["prior_band"])
    ratio = robust_pml_ratio_exact(next_joint, bundle['prior_exact'], bundle['prior_band'])
    if _fraction(row['pml_ratio_exact'], 'PML_RATIO_MISMATCH') != ratio:
        raise VerificationError('PML_RATIO_MISMATCH')
    reported = row["cumulative_exact_pml_bits"]
    if (isinstance(reported, bool) or not isinstance(reported, (int, float))
            or not math.isfinite(reported) or abs(reported - pml) > 1e-12):
        raise VerificationError("PML_MISMATCH")
    if pml > bundle["budget_bits"]:
        raise VerificationError("BUDGET_EXCEEDED")
    return next_joint, posterior, pml


def _reject_constant(value):
    raise VerificationError("NONFINITE_JSON", value)


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise VerificationError("DUPLICATE_JSON_KEY", key)
        result[key] = value
    return result


def _decode(text):
    return json.loads(text, parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)


def _load_bundle(source):
    if isinstance(source, dict):
        return deepcopy(source)
    try:
        text = Path(source).read_text(encoding="utf-8")
    except (OSError, TypeError, ValueError) as exc:
        raise VerificationError("READ_ERROR", str(exc)) from None
    try:
        return _decode(text)
    except json.JSONDecodeError:
        try:
            entries = [_decode(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise VerificationError("INVALID_JSON", str(exc)) from None
        if len(entries) < 2 or any(not isinstance(entry, dict) for entry in entries):
            raise VerificationError("INVALID_JSONL")
        header, footer = entries[0], entries[-1]
        if header.get("kind") != "receipt_header" or footer.get("kind") != "receipt_anchor":
            raise VerificationError("INVALID_JSONL")
        bundle = {key: value for key, value in header.items() if key != "kind"}
        bundle["rows"] = entries[1:-1]
        bundle["anchor"] = footer.get("anchor")
        bundle["row_count"] = footer.get("row_count")
        return bundle


def verify_receipt_bundle(source, expected_anchor=None):
    """Verify JSON/JSONL or an in-memory bundle, raising VerificationError.

    Exact rational products and posteriors are recomputed from scratch, as are
    policy selection and all possible next-output budget checks. A trusted
    external ``expected_anchor`` detects coherent complete-bundle replacement.
    """
    try:
        bundle = _load_bundle(source)
        if not isinstance(bundle, dict) or bundle.get("schema") != SCHEMA:
            raise VerificationError("INVALID_SCHEMA")
        required = {"schema", "budget_bits", "prior_exact", "prior_band", "channel_scope", "rows", "anchor"}
        if not required <= bundle.keys():
            raise VerificationError("MISSING_BUNDLE_FIELD")
        if bundle["channel_scope"] != "declared_finite_channel":
            raise VerificationError("INVALID_CHANNEL_SCOPE")
        _budget(bundle["budget_bits"])
        prior, _ = _prior_and_band(bundle["prior_exact"], bundle["prior_band"])
        if not isinstance(bundle["rows"], list):
            raise VerificationError("INVALID_ROWS")
        if "row_count" in bundle and (isinstance(bundle["row_count"], bool) or bundle["row_count"] != len(bundle["rows"])):
            raise VerificationError("ROW_COUNT_MISMATCH")
        context_hash = _context_hash(bundle)
        if "context_hash" in bundle and bundle["context_hash"] != context_hash:
            raise VerificationError("CONTEXT_HASH_MISMATCH")
        joint = {"0": Fraction(1), "1": Fraction(1)}
        posterior = prior
        pml = max_pml = 0.0
        previous = ZERO_HASH
        for seq, row in enumerate(bundle["rows"], 1):
            joint, posterior, pml = _verify_row(row, seq, previous, joint, bundle, context_hash)
            max_pml = max(max_pml, pml)
            previous = row["hash"]
        anchor = previous if bundle["rows"] else context_hash
        if bundle["anchor"] != anchor:
            raise VerificationError("ANCHOR_MISMATCH")
        if expected_anchor is not None and expected_anchor != anchor:
            raise VerificationError("EXTERNAL_ANCHOR_MISMATCH")
        return dict(verified=True, rows=len(bundle["rows"]), anchor=anchor,
                    posterior_exact=_jsonable(posterior), joint_likelihoods_exact=_jsonable(joint),
                    pml_ratio_exact=str(robust_pml_ratio_exact(joint, bundle['prior_exact'], bundle['prior_band'])),
                    cumulative_exact_pml_bits=pml, max_cumulative_exact_pml_bits=max_pml,
                    budget_bits=bundle["budget_bits"], max_posterior_error=0.0,
                    channel_scope=bundle["channel_scope"])
    except VerificationError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError, UnicodeError, RecursionError) as exc:
        raise VerificationError("MALFORMED_BUNDLE", str(exc)) from None


class ReceiptLedger:
    """An in-memory ledger with optional atomic, lightweight JSONL persistence."""

    def __init__(self, prior_exact, prior_band, budget_bits, path=None):
        _prior_and_band(prior_exact, prior_band)
        _budget(budget_bits)
        self._metadata = _jsonable(dict(schema=SCHEMA, budget_bits=float(budget_bits),
                                       prior_exact=prior_exact, prior_band=prior_band,
                                       channel_scope="declared_finite_channel"))
        self._rows = []
        self._joint = {"0": Fraction(1), "1": Fraction(1)}
        self.path = Path(path) if path is not None else None
        if self.path is not None and self.path.exists() and self.path.stat().st_size:
            raise ValueError("RECEIPT_PATH_EXISTS")

    def append(self, **fields):
        row = _jsonable(deepcopy(fields))
        input_text = row.pop('input_text', '')
        output_text = row.pop('output_text', None)
        selected = row.pop('selected_channel_output', output_text)
        if not isinstance(input_text, str) or not isinstance(output_text, str) or selected != output_text:
            raise VerificationError('INVALID_TEXT_REFERENCE')
        claims = row.pop('semantic_claims', [])
        # Check supplied offsets while the private input is transiently available.
        for claim in claims:
            start, end = claim.get('start'), claim.get('end')
            if (isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int)
                    or not isinstance(end, int) or not 0 <= start < end <= len(input_text)
                    or input_text[start:end] != claim.get('raw_text')):
                raise VerificationError('SEMANTIC_SPAN_MISMATCH')
        row['claim_summary'] = claim_summary(claims)
        row.update(input_sha256=text_sha256(input_text), output_sha256=text_sha256(output_text),
                   input_char_len=len(input_text), output_char_len=len(output_text))
        row['policy_channels'] = reference_channels(row.get('policy_channels', {}))
        context_hash = _context_hash(self._metadata)
        likelihoods = _binary(row.get("likelihoods_exact"), "INVALID_LIKELIHOODS", probability=True)
        joint = {key: self._joint[key] * likelihoods[key] for key in self._joint}
        row.setdefault("seq", len(self._rows) + 1)
        row.setdefault("kind", "disclosure")
        row.setdefault("direction", "outbound")
        row.setdefault("recipient", "patient")
        row.setdefault("free_text_checked", True)
        row.setdefault("literal_346_count", 0)
        row.setdefault("prior_band", deepcopy(self._metadata["prior_band"]))
        row.setdefault("budget_bits", self._metadata["budget_bits"])
        row.setdefault("context_hash", context_hash)
        row.setdefault("joint_likelihoods_exact", _jsonable(joint))
        row.setdefault("posterior_exact", _jsonable(posterior_exact(self._metadata["prior_exact"], joint)))
        row.setdefault("cumulative_exact_pml_bits", robust_pml_bits(joint, self._metadata["prior_exact"], self._metadata["prior_band"]))
        row.setdefault('pml_ratio_exact', str(robust_pml_ratio_exact(
            joint, self._metadata['prior_exact'], self._metadata['prior_band'])))
        row.setdefault("policy_mode", "deterministic")
        row.setdefault("pii_stripped", False)
        previous = self._rows[-1]["hash"] if self._rows else ZERO_HASH
        row.setdefault("prev_hash", previous)
        row["hash"] = hash_row(row)
        next_joint, _, _ = _verify_row(row, len(self._rows) + 1, previous, self._joint,
                                        self._metadata, context_hash)
        self._rows.append(row)
        self._joint = next_joint
        if self.path is not None:
            self.write_jsonl(self.path)
        return deepcopy(row)

    def bundle(self):
        result = deepcopy(self._metadata)
        result["context_hash"] = _context_hash(result)
        result["rows"] = deepcopy(self._rows)
        result["row_count"] = len(self._rows)
        result["anchor"] = self._rows[-1]["hash"] if self._rows else result["context_hash"]
        return result

    def write_jsonl(self, path):
        path = Path(path)
        bundle = self.bundle()
        header = dict(_header(bundle), kind="receipt_header", context_hash=bundle["context_hash"])
        footer = dict(kind="receipt_anchor", anchor=bundle["anchor"], row_count=len(self._rows))
        content = "\n".join(canonical_json(entry) for entry in [header, *self._rows, footer]) + "\n"
        # No database, reservation, crash-before-send lock, or network operation.
        # The receipt records completed outbound disclosures only.
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(path)
        return path
