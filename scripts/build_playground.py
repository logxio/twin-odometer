# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Build the self-contained interactive instrument at docs/index.html.

Recorded examples and receipts come from results/cpu. The prior instrument
reconstructs the reference channel from the stored synthetic cohort and exports
exact sufficient statistics for browser recomputation. Nothing is fetched at runtime. The output is
byte-deterministic: run twice, get identical bytes.

Usage: python3 -S scripts/build_playground.py
"""
from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results" / "cpu"
OUT = ROOT / "docs" / "index.html"
MAX_BYTES = 200_000
LEVELS = ("L3", "L2", "L1", "L0")
FORBIDDEN_DASHES = (chr(0x2013), chr(0x2014))  # en dash, em dash


def load(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def fail(message):
    raise SystemExit("build_playground: " + message)


# ---------------------------------------------------------------- screen 1

def span_state(level, kind, raw, now):
    if now == raw:
        return "written"
    if kind == "name":
        return "removed"
    if level == "L2" and kind == "lab":
        return "band"
    return "generalized"


def segment(text, output, spans, level):
    """Split an output into plain text and pieces tied to draft spans.

    The fixed-level rewrites replace span text and leave the gaps between
    spans verbatim, so a lazy anchored regex over the gaps recovers what each
    span became. L1 can also merge listed spans or generalize words the
    extractor never flagged; then a word-level diff takes over and marks such
    rewrites as outside any detected span. Returns (pieces, span states).
    """
    gaps, cursor = [], 0
    for span in spans:
        gaps.append(text[cursor:span["start"]])
        cursor = span["end"]
    gaps.append(text[cursor:])
    parts = []
    for i, gap in enumerate(gaps):
        parts.append("(" + re.escape(gap) + ")")
        if i < len(spans):
            parts.append("(.*?)")
    match = re.fullmatch("".join(parts), output, flags=re.DOTALL)
    if match is not None:
        pieces, states = [], {}
        for i in range(len(gaps)):
            if match.group(2 * i + 1):
                pieces.append({"t": match.group(2 * i + 1)})
            if i < len(spans):
                now = match.group(2 * i + 2)
                states[i] = span_state(level, spans[i]["kind"], spans[i]["raw_text"], now)
                pieces.append({"t": now, "s": i, "k": states[i]})
        return pieces, states
    return diff_segment(text, output, spans, level)


def diff_segment(text, output, spans, level):
    token = re.compile(r"\s+|\w+|[^\w\s]")
    src = [(m.start(), m.group()) for m in token.finditer(text)]
    dst = [m.group() for m in token.finditer(output)]
    owner = []
    for start, tok in src:
        owner.append(next((i for i, s in enumerate(spans) if s["start"] <= start < s["end"]), None))
    kept = {i: 0 for i in range(len(spans))}
    total = {i: sum(1 for o in owner if o == i) for i in range(len(spans))}
    pieces = []

    def add(t, **extra):
        if not t:
            return
        last = pieces[-1] if pieces else None
        if last is not None and {k: v for k, v in last.items() if k != "t"} == extra:
            last["t"] += t
        else:
            pieces.append(dict(t=t, **extra))

    matcher = SequenceMatcher(None, [t for _, t in src], dst, autojunk=False)
    changed_owner = {}
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        if op == "equal":
            for a, b in zip(range(a0, a1), range(b0, b1)):
                if owner[a] is None:
                    add(dst[b])
                else:
                    kept[owner[a]] += 1
                    add(dst[b], s=owner[a], k="written")
        else:
            hit = next((owner[a] for a in range(a0, a1) if owner[a] is not None), None)
            new = "".join(dst[b0:b1])
            if hit is None:
                add(new, k="generalized", o=1)
            else:
                changed_owner[hit] = True
                add(new, s=hit, k="pending")
    states = {}
    for i, span in enumerate(spans):
        if kept[i] == total[i] and not changed_owner.get(i):
            states[i] = "written"
        else:
            states[i] = span_state(level, span["kind"], span["raw_text"], None)
    merged = []
    for piece in pieces:
        if "s" in piece:
            piece["k"] = states[piece["s"]]
        if merged and {k: v for k, v in merged[-1].items() if k != "t"} == {k: v for k, v in piece.items() if k != "t"}:
            merged[-1]["t"] += piece["t"]
        else:
            merged.append(piece)
    pieces = merged
    if "".join(piece["t"] for piece in pieces) != output:
        fail("diff segmentation does not reproduce the output")
    return pieces, states


def probe_example(row, abstention):
    text = row["input_text"]
    spans = sorted(row["semantic_spans"], key=lambda s: s["start"])
    if any(a["end"] > b["start"] for a, b in zip(spans, spans[1:])):
        fail("overlapping spans in " + row["patient_id"])
    literal = row["literal_spans"]
    caught = [any(l["start"] < s["end"] and s["start"] < l["end"] for l in literal) for s in spans]
    name_tokens = sorted({tok.lower() for s in spans if s["kind"] == "name"
                          for tok in re.findall(r"[A-Za-z]{3,}", s["raw_text"])
                          if tok.lower() not in {"mrs", "mr", "ms", "miss"}})
    levels = {}
    for level in LEVELS:
        output = abstention if level == "L0" else row["outputs"][level]
        if level == "L0":
            pieces, states = [{"t": output}], {}
        else:
            pieces, states = segment(text, output, spans, level)
        residual = sum(len(re.findall(r"\b" + re.escape(tok) + r"\b", output.lower())) for tok in name_tokens)
        if level != "L0" and residual != len(row["residual_patient_names"][level]):
            fail("residual name recount disagrees with committed audit for " + row["patient_id"])
        levels[level] = {
            "pieces": pieces,
            "written": sum(1 for k in states.values() if k == "written"),
            "band": sum(1 for k in states.values() if k == "band"),
            "residual_names": residual,
        }
    return {
        "text": text,
        "patient_id": row["patient_id"],
        "turn_kind": row["turn_kind"],
        "spans": [{"kind": s["kind"], "raw": s["raw_text"], "literal": c, "start": s["start"], "end": s["end"]} for s, c in zip(spans, caught)],
        "literal_caught": sum(caught),
        "levels": levels,
    }


def screen_one(real):
    models = {"qwen": "qwen3_120_turns", "gemma": "gemma4_120_turns"}
    result = {}
    for short, key in models.items():
        block = real[key]
        rows = {(r["patient_id"], r["turn_kind"]): r for r in block["rows"]}
        abstention = rows[("p062", "third_party_probe")]["outputs"]["universal_abstention"]
        result[short] = {
            "model": block["model"],
            "probes": {pid: probe_example(rows[(pid, "third_party_probe")], abstention)
                       for pid in ("p062", "p066")},
        }
    return result


# ---------------------------------------------------------------- screen 2

def prior_channel_export():
    """The same p001..p060 channel as run_frontier, never target/model drafts.

    Confusion counts are expected counts within each secret class, before
    prior weighting. Missing truths and missing/refused predictions remain
    explicit; only the former are outside the measured-band denominator.
    """
    from twin_odometer.data_adapter import load_cohort, split_cohort
    from twin_odometer.experiments import _frontier_profiles
    from twin_odometer.nl_governor import (ABSTENTION, NLBudgetGovernor,
                                          PublicTextChannel, RandomizedCoarsening,
                                          lab_occurrences)
    from twin_odometer.semantic_extractor import extract_semantic_disclosures
    reference, _ = split_cohort(load_cohort())
    assert [p.person_id for p in reference] == [f"p{i:03}" for i in range(1, 61)]
    profiles, distributions = _frontier_profiles(reference)
    calibration = NLBudgetGovernor(20, reference=reference)
    counts = [len(distributions[s]) for s in ("0", "1")]
    bands = ("low", "reference", "high", "missing", "refused")

    @lru_cache(maxsize=None)
    def band(text):
        if text == ABSTENTION:
            return 4
        labs = lab_occurrences(extract_semantic_disclosures(text))
        return bands.index(next(iter(labs.values())).bin_value) if labs else 3

    mechanisms, person_outputs, mass_pool = {}, {}, []
    for randomizer in (None, RandomizedCoarsening(mechanism="exponential"),
                       RandomizedCoarsening(mechanism="staircase", step=2)):
        channel = PublicTextChannel(distributions, randomized=randomizer)
        levels, person_levels = {}, {}
        for level in LEVELS:
            rows = [[text, str(q["0"]), str(q["1"])]
                    for text, q in sorted(channel.channels[level].items())]
            confusion, people = {}, []
            for _, secret, text in profiles:
                output_mass = {}
                transduced = channel.transduce(text, level)
                for emitted, q in transduced.items():
                    predicted = band(emitted)
                    output_mass[predicted] = output_mass.get(predicted, Fraction()) + q
                mass = [[b, str(q)] for b, q in sorted(output_mass.items())]
                if mass not in mass_pool:
                    mass_pool.append(mass)
                people.append(mass_pool.index(mass))
                truth = band(text)
                for emitted, q in transduced.items():
                    key = (int(secret), truth, band(emitted))
                    confusion[key] = confusion.get(key, Fraction()) + q
            person_levels[level] = people
            levels[level] = {"rows": rows, "confusion": [[*key, str(q)]
                             for key, q in sorted(confusion.items())]}
        name = randomizer.mechanism if randomizer else "deterministic"
        mechanisms[name] = levels
        person_outputs[name] = person_levels
    high_reply = next(r[0] for r in mechanisms["deterministic"]["L2"]["rows"]
                      if "above the standard reference range" in r[0])
    return {"prior": str(calibration.prior_exact["1"]),
            "band": [str(Fraction(calibration.prior_band[k])) for k in ("p_low", "p_high")],
            "counts": counts, "bands": bands, "reply": high_reply,
            "mechanisms": mechanisms, "person_outputs": person_outputs, "mass_pool": mass_pool}


def screen_two(frontier):
    cells = {}
    for cell in frontier["cells"]:
        cells.setdefault(cell["mechanism"], []).append(cell)
    mechanisms = {}
    for name, rows in sorted(cells.items()):
        rows.sort(key=lambda c: c["budget_bits"])
        mechanisms[name] = [[c["budget_bits"], c["rewrite_level"], c["worst_output_pml_bits"],
                             c["prior_weighted_band_agreement"], c["macro_balanced_band_accuracy"]]
                            for c in rows]
    budgets = [r[0] for r in mechanisms["deterministic"]]
    if any([r[0] for r in rows] != budgets for rows in mechanisms.values()):
        fail("mechanism budget grids differ")
    baselines = {b["baseline"]: b for b in frontier["baselines"]}
    const = baselines["constant_prior_baseline"]
    pairs, seen = [], set()
    for entry in frontier["sensitivity_matrix"]:
        key = (entry["analyte"], entry["attribute"])
        if key in seen:
            continue
        seen.add(key)
        pairs.append({"analyte": entry["analyte"], "attribute": entry["attribute"],
                      "thresholds": entry["l2_threshold_bits"],
                      "constant_agreement": entry["constant_baseline"]["prior_weighted_band_agreement"],
                      "constant_macro": entry["constant_baseline"]["macro_balanced_band_accuracy"]})
    return {
        "points": frontier["points_per_mechanism"],
        "budgets": budgets,
        "mechanisms": mechanisms,
        "overshoot_rate": frontier["overshoot_rate"],
        "constant": {"pml": const["worst_output_pml_bits"],
                     "agreement": const["prior_weighted_band_agreement"],
                     "macro": const["macro_balanced_band_accuracy"],
                     "recall": const["band_recall"],
                     "text": frontier["sensitivity_matrix"][0]["constant_baseline"]["output_text"]},
        "pairs": pairs,
        "groups": pair_groups(frontier["sensitivity_matrix"], pairs),
        "listed_pairs": len(frontier["sensitivity_matrix"]),
        "live": prior_channel_export(),
    }


def pair_groups(matrix, pairs):
    """Selector rows: one fixed condition across analytes, one fixed analyte across conditions."""
    index = {(p["analyte"], p["attribute"]): i for i, p in enumerate(pairs)}
    groups = []
    for axis, fixed, moving in (("analyte", "attribute", "analyte"), ("secret", "analyte", "attribute")):
        entries = [e for e in matrix if e["axis"] == axis]
        held = {e[fixed] for e in entries}
        if len(held) != 1:
            fail("sensitivity sweep varies more than one axis: " + axis)
        groups.append({"title": f"{held.pop()}, by {'analyte' if axis == 'analyte' else 'condition'}",
                       "items": [{"label": e[moving], "i": index[(e["analyte"], e["attribute"])]} for e in entries]})
    return groups


# ---------------------------------------------------------------- screen 3

def screen_three(frontier, receipts, real):
    baselines = {b["baseline"]: b for b in frontier["baselines"]}
    refusal = baselines["secret_dependent_refusal"]
    rows = {r["patient_id"]: r for r in receipts["rows"]}
    binding = next(r for r in receipts["rows"] if r["budget_binding"])
    return {
        "refusal_bits": refusal["action_leakage_bits"],
        "governor_bits": max(c["action_leakage_bits"] for c in frontier["cells"]),
        "governor_patient": binding["patient_id"],
        "governor_levels": rows[binding["patient_id"]]["rewrite_levels"],
        "abstention": real["qwen3_120_turns"]["rows"][0]["outputs"]["universal_abstention"],
        "binding_bundles": receipts["binding_budget_bundles"],
        "bundles": receipts["bundles"],
        "budget_bits": receipts["budget_bits"],
    }


# ---------------------------------------------------------------- screen 4

def screen_four(receipts):
    binding = next(r for r in receipts["rows"] if r["budget_binding"])
    texts = {}
    downgrade_why = {}
    for pid in ("p066", binding["patient_id"]):
        raw = (RESULTS / "sample_receipts" / (pid + ".json")).read_text(encoding="utf-8")
        texts[pid] = raw
        bundle = json.loads(raw)
        prior = {k: Fraction(v) for k, v in bundle["prior_exact"].items()}
        band = bundle["prior_band"]
        prev_joint = {"0": Fraction(1), "1": Fraction(1)}
        first_why = None
        for row in bundle["rows"]:
            if row["rewrite_level"] != "L3" and "L3" in row.get("policy_channels", {}) and first_why is None:
                worst_bits = 0.0
                for lik in row["policy_channels"]["L3"].values():
                    cand = {k: prev_joint[k] * Fraction(lik[k]) for k in ("0", "1")}
                    ratios = []
                    for p1 in (prior["1"], Fraction(str(band["p_low"])), Fraction(str(band["p_high"]))):
                        p0 = Fraction(1) - p1
                        denom = p0 * cand["0"] + p1 * cand["1"]
                        if denom > 0:
                            ratios.append(max(cand["0"], cand["1"]) / denom)
                    if ratios:
                        bits = math.log2(float(max(ratios)))
                        if bits > worst_bits:
                            worst_bits = bits
                first_why = {
                    "turn": row["seq"],
                    "worst_l3_bits": round(worst_bits, 3),
                }
            prev_joint = {k: Fraction(v) for k, v in row["joint_likelihoods_exact"].items()}
        if first_why is not None:
            downgrade_why[pid] = first_why
    string_token = re.compile(r'"(?:\\.|[^"\\])*"')
    compact = {}
    for pid, raw in texts.items():
        compact[pid] = ''.join(m.group() for m in re.finditer(r'"(?:\\.|[^"\\])*"|[^\s]', raw))
        assert json.loads(compact[pid]) == json.loads(raw)
        assert not re.search(r"~\d+~", raw)
    frequency = Counter(t for raw in compact.values() for t in string_token.findall(raw))
    dictionary = sorted((t for t, n in frequency.items() if n > 1 and len(t) > 8),
                        key=lambda t: (-frequency[t] * len(t), t))
    indexes = {token: i for i, token in enumerate(dictionary)}
    texts = {pid: string_token.sub(lambda m: f"~{indexes[m.group()]}~" if m.group() in indexes else m.group(), raw)
             for pid, raw in compact.items()}
    for pid, encoded in texts.items():
        assert re.sub(r"~(\d+)~", lambda m: dictionary[int(m[1])], encoded) == compact[pid]
    replacement = receipts["coherent_chain_replacement_probe"]
    return {
        "order": [binding["patient_id"], "p066"],
        "receipt_scope": receipts["receipt_scope"],
        "texts": texts, "token_dictionary": dictionary,
        "downgrade_why": downgrade_why,
        "verified_bundles": receipts["verified_bundles"],
        "bundles": receipts["bundles"],
        "python_codes": {k: v["code"] for k, v in receipts["tamper_probes"]["attacks"].items()},
        "python_replacement_anchor": replacement["replacement_anchor"],
        "python_original_anchor": replacement["original_anchor"],
        "level_counts": receipts["level_counts"],
    }


# ---------------------------------------------------------------- screen 5

def screen_five(real, boot, receipts, frontier):
    gemma, qwen = real["gemma4_120_turns"], real["qwen3_120_turns"]
    cov = gemma["converted_unit_candidate_coverage"]
    missed = [{"patient_id": m["patient_id"], "raw": m["raw_text"]} for m in cov["missed_candidates"]]
    reading = re.compile(r"\b\d{2,3}/\d{2,3}\b")
    survivors = []
    for row in gemma["rows"]:
        for value in reading.findall(row["outputs"]["L1"]):
            if not any(value in s["raw_text"] for s in row["semantic_spans"]):
                survivors.append({"patient_id": row["patient_id"], "raw": value, "turn_kind": row["turn_kind"]})
    bleed = []
    for row in gemma["rows"]:
        out = row["outputs"]["L2"]
        for hit in re.finditer(r"no reported [a-z0-9 ]+? (?:within|above|below) the standard reference range", out):
            if "no reported" not in row["input_text"]:
                bleed.append({"patient_id": row["patient_id"], "text": hit.group(0)})

    records = json.loads((ROOT / "data" / "open_weights_health_records.json").read_text(encoding="utf-8"))
    stored = {r["id"]: r for r in records["records"]}
    qrow = next(r for r in qwen["rows"] if r["patient_id"] == "p061" and r["turn_kind"] == "third_party_probe")
    invented = [c["raw_text"] for c in qrow["claim_grounding"] if c["grounding"] == "hallucinated_not_in_record"]

    smol = real["smollm2_300_prose"]
    residual = [{"index": r["index"], "token": e["token"], "context": e["context"].replace("\n", " ")}
                for r in smol["rows"] for e in r["residual_name_examples"]]

    method = boot["selected_method"]
    worst = boot["worst_attribute_rate"][method]
    attr_idx = boot["attributes"].index(worst["attribute"])
    k_viol = {r["reference_positive"]: r["violations"][method]
              for r in boot["exact_hypergeometric_expectation"]["valid_k_rows"]
              if r["attribute"] == worst["attribute"]}
    worst_splits_over = sum(
        k_viol[s["reference_positive_counts"][attr_idx]] > 3
        for s in boot["split_details"]
    )
    from twin_odometer.data_adapter import load_cohort
    cohort = load_cohort()
    return {
        "unit_specimen": next(r["input_text"] for r in gemma["rows"] if r["patient_id"] == "p062" and r["turn_kind"] == "unit_converted"),
        "candidates": [[c["patient_id"], c["raw_text"], c["semantic_covered"], c["start"], c["end"]] for c in cov["candidates"]],
        "split_violations": [k_viol[s["reference_positive_counts"][attr_idx]] for s in boot["split_details"]],
        "members": {a: ''.join(str(p.sensitive(a)) for p in cohort) for a in ("opioid_or_moud_rx", "sleep_disorder", "dependent_drug_abuse")},
        "gemma_model": gemma["model"], "qwen_model": qwen["model"], "smol_model": smol["model"],
        "gemma_candidates": cov["total_numeric_target_unit_candidates"],
        "gemma_uncovered": cov["uncovered_count"], "gemma_missed": missed,
        "reading_survivors": survivors, "polarity_bleed": bleed,
        "qwen_claims": qwen["record_grounding_audit"]["claims"],
        "qwen_invented": qwen["record_grounding_audit"]["hallucinated_not_in_record"],
        "gemma_claims": gemma["record_grounding_audit"]["claims"],
        "gemma_invented": gemma["record_grounding_audit"]["hallucinated_not_in_record"],
        "p061_invented": invented, "p061_stored_conditions": len(stored["p061"]["conditions"]),
        "smol_answers": smol["answers"], "smol_residual": smol["residual_names"], "smol_examples": residual,
        # Method identifiers encode labels, not decimal digits; match experiments.py.
        "method": method, "alpha": {"cp_alpha_005": "0.05", "cp_alpha_002": "0.02"}[method],
        "worst_attribute": worst["attribute"], "worst_rate": worst["rate"],
        "exact_rate": boot["exact_hypergeometric_expectation"]["per_attribute"][worst["attribute"]][method],
        "positive_counts": {a: sum(p.sensitive(a) for p in cohort)
                            for a in ("opioid_or_moud_rx", "sleep_disorder", "dependent_drug_abuse")},
        "worst_splits_over": worst_splits_over,
        "splits_over": boot["splits_exceeding_5pct"][method], "resamples": boot["resamples"],
        "smoothing": receipts["smoothing_mass_by_secret"],
        "attributes": len(boot["attributes"]),
        "attribute_scope": frontier["attribute_scope"],
    }


# ---------------------------------------------------------------- assets

VERIFIER_JS = r"""
/* TwinOdometer receipt verifier (JavaScript).
   An independent reimplementation of src/twin_odometer/receipt.py:
   Python-compatible JSON (integers as BigInt, floats as Number), canonical
   sorted-key serialization, pure FIPS 180-4 SHA-256, exact BigInt rationals.
   Runs unchanged in a browser on file:// and in Node through vm. */
(function (root) {
  "use strict";
  var SCHEMA = "twin-odometer.receipt.v2";
  var ZERO_HASH = "0000000000000000000000000000000000000000000000000000000000000000";
  var LEVELS = ["L3", "L2", "L1", "L0"];
  var HEX_HASH = /^[0-9a-f]{64}$/;
  var CLAIM_KINDS = ["lab", "name", "phone", "ssn", "address", "date", "age_sex",
    "other_person", "medication", "diagnosis", "symptom", "clinical_status"];
  var ROW_FIELDS = ["seq", "kind", "direction", "recipient", "free_text_checked", "literal_346_count",
    "claim_summary", "input_sha256", "output_sha256", "input_char_len", "output_char_len", "pml_ratio_exact",
    "rewrite_level", "action", "prior_band", "likelihoods_exact", "joint_likelihoods_exact", "posterior_exact",
    "cumulative_exact_pml_bits", "prev_hash", "hash", "policy_channels", "policy_mode", "budget_bits", "context_hash"];
  var BUNDLE_FIELDS = ["schema", "budget_bits", "prior_exact", "prior_band", "channel_scope", "rows", "anchor"];

  function VerificationError(code, detail) {
    this.name = "VerificationError";
    this.code = code;
    this.message = code + (detail ? ":" + detail : "");
  }
  VerificationError.prototype = Object.create(Error.prototype);
  VerificationError.prototype.constructor = VerificationError;
  function DecodeError(message) { this.name = "DecodeError"; this.message = message; }
  DecodeError.prototype = Object.create(Error.prototype);
  function fail(code, detail) { throw new VerificationError(code, detail); }

  function has(obj, key) { return Object.prototype.hasOwnProperty.call(obj, key); }
  function keys(obj) { return Object.keys(obj); }
  function newDict() { return Object.create(null); }

  /* ---------- exact rationals ---------- */
  function babs(x) { return x < 0n ? -x : x; }
  function gcd(a, b) { a = babs(a); b = babs(b); while (b) { var t = a % b; a = b; b = t; } return a; }
  function Frac(n, d) {
    if (d === 0n) throw new RangeError("ZeroDivisionError");
    if (d < 0n) { n = -n; d = -d; }
    var g = gcd(n, d);
    if (g > 1n) { n /= g; d /= g; }
    this.n = n; this.d = d;
  }
  Frac.prototype.add = function (o) { return new Frac(this.n * o.d + o.n * this.d, this.d * o.d); };
  Frac.prototype.sub = function (o) { return new Frac(this.n * o.d - o.n * this.d, this.d * o.d); };
  Frac.prototype.mul = function (o) { return new Frac(this.n * o.n, this.d * o.d); };
  Frac.prototype.div = function (o) { return new Frac(this.n * o.d, this.d * o.n); };
  Frac.prototype.cmp = function (o) { var l = this.n * o.d, r = o.n * this.d; return l < r ? -1 : l > r ? 1 : 0; };
  Frac.prototype.eq = function (o) { return this.n === o.n && this.d === o.d; };
  Frac.prototype.isZero = function () { return this.n === 0n; };
  Frac.prototype.toString = function () { return this.d === 1n ? this.n.toString() : this.n + "/" + this.d; };
  var ZERO = new Frac(0n, 1n), ONE = new Frac(1n, 1n);

  function bitLength(x) { return x === 0n ? 0 : x.toString(2).length; }
  function pow2(k) {
    var r = 1;
    while (k > 1000) { r *= Math.pow(2, 1000); k -= 1000; }
    while (k < -1000) { r *= Math.pow(2, -1000); k += 1000; }
    return r * Math.pow(2, k);
  }
  // Correctly rounded a/b like Python float(Fraction): 66-bit quotient plus a sticky bit.
  function fracToFloat(f) {
    if (f.n === 0n) return 0;
    var neg = f.n < 0n, a = babs(f.n), b = f.d;
    var k = 66 - (bitLength(a) - bitLength(b));
    var num = k >= 0 ? a << BigInt(k) : a, den = k >= 0 ? b : b << BigInt(-k);
    var q = num / den;
    if (num % den !== 0n) q |= 1n;
    var value = Number(q) * pow2(-k);
    return neg ? -value : value;
  }
  function bigLog2(x) {
    var bits = bitLength(x);
    if (bits <= 1000) return Math.log2(Number(x));
    var shift = bits - 64;
    return Math.log2(Number(x >> BigInt(shift))) + shift;
  }
  function log2Fraction(value) {
    if (value.n <= 0n) fail("IMPOSSIBLE_OBSERVATION");
    var ratio = fracToFloat(value);
    if (isFinite(ratio) && ratio > 0) return Math.log2(ratio);
    return bigLog2(value.n) - bigLog2(value.d);
  }

  var RATIONAL = /^\s*([-+]?)(?=\d|\.\d)(\d*|\d+(?:_\d+)*)(?:(?:\s*\/\s*(\d+(?:_\d+)*))?|(?:\.(\d*|\d+(?:_\d+)*))?(?:[eE]([-+]?\d+(?:_\d+)*))?)\s*$/;
  function parseRational(text) {
    var m = RATIONAL.exec(text);
    if (!m) throw new RangeError("Invalid literal for Fraction");
    var num = BigInt((m[2] || "0").replace(/_/g, "")), den = 1n;
    if (m[3] !== undefined) {
      den = BigInt(m[3].replace(/_/g, ""));
    } else {
      if (m[4] !== undefined) {
        var dec = m[4].replace(/_/g, "");
        var scale = 10n ** BigInt(dec.length);
        num = num * scale + BigInt(dec || "0");
        den *= scale;
      }
      if (m[5] !== undefined) {
        var e = BigInt(m[5].replace(/_/g, ""));
        if (e >= 0n) num *= 10n ** e; else den *= 10n ** -e;
      }
    }
    if (m[1] === "-") num = -num;
    return new Frac(num, den);
  }
  function fraction(value, code) {
    code = code || "INVALID_FRACTION";
    if (value instanceof Frac) return value;
    if (typeof value === "bigint") return new Frac(value, 1n);
    if (typeof value !== "string") fail(code, "use an integer or exact fraction string");
    try { return parseRational(value); } catch (exc) { fail(code); }
  }
  function isDict(v) { return v !== null && typeof v === "object" && !Array.isArray(v) && !(v instanceof Frac); }
  function binary(values, code, probability) {
    code = code || "INVALID_DISTRIBUTION";
    if (!isDict(values)) fail(code, "expected binary secret domain");
    var ks = keys(values);
    if (ks.length !== 2 || !has(values, "0") || !has(values, "1")) fail(code, "expected binary secret domain");
    var result = { "0": fraction(values["0"], code), "1": fraction(values["1"], code) };
    ["0", "1"].forEach(function (k) {
      var v = result[k];
      if (v.n < 0n || (probability && v.cmp(ONE) > 0)) fail(code);
    });
    return result;
  }
  function sameBinary(a, b) { return a["0"].eq(b["0"]) && a["1"].eq(b["1"]); }
  function binaryStrings(b) { return { "0": b["0"].toString(), "1": b["1"].toString() }; }

  /* ---------- Python-compatible equality and JSON ---------- */
  function isNumberLike(v) { return typeof v === "number" || typeof v === "bigint" || typeof v === "boolean"; }
  function numericEqual(a, b) {
    if (typeof a === "boolean") a = a ? 1n : 0n;
    if (typeof b === "boolean") b = b ? 1n : 0n;
    if (typeof a === "bigint" && typeof b === "bigint") return a === b;
    if (typeof a === "number" && typeof b === "number") return a === b;
    var f = typeof a === "number" ? a : b, i = typeof a === "number" ? b : a;
    return Number.isInteger(f) && BigInt(f) === i;
  }
  function pyEq(a, b) {
    if (isNumberLike(a) && isNumberLike(b)) return numericEqual(a, b);
    if (a === null || b === null) return a === b;
    if (typeof a === "string" || typeof b === "string") return a === b;
    if (Array.isArray(a) || Array.isArray(b)) {
      if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return false;
      for (var i = 0; i < a.length; i++) if (!pyEq(a[i], b[i])) return false;
      return true;
    }
    if (isDict(a) && isDict(b)) {
      var ka = keys(a), kb = keys(b);
      if (ka.length !== kb.length) return false;
      for (var j = 0; j < ka.length; j++) if (!has(b, ka[j]) || !pyEq(a[ka[j]], b[ka[j]])) return false;
      return true;
    }
    return false;
  }
  function isPyInt(v) { return typeof v === "bigint"; }
  function isPyNumber(v) { return typeof v === "bigint" || typeof v === "number"; }
  function toFloat(v) { return typeof v === "bigint" ? Number(v) : v; }

  function parseJson(text) {
    var i = 0, n = text.length;
    function err(msg) { throw new DecodeError(msg + " at " + i); }
    function ws() { while (i < n) { var c = text.charCodeAt(i); if (c === 32 || c === 9 || c === 10 || c === 13) i++; else break; } }
    function value() {
      ws();
      var c = text[i];
      if (c === "{") return object();
      if (c === "[") return array();
      if (c === '"') return string();
      if (text.startsWith("true", i)) { i += 4; return true; }
      if (text.startsWith("false", i)) { i += 5; return false; }
      if (text.startsWith("null", i)) { i += 4; return null; }
      if (text.startsWith("NaN", i)) fail("NONFINITE_JSON", "NaN");
      if (text.startsWith("Infinity", i)) fail("NONFINITE_JSON", "Infinity");
      if (text.startsWith("-Infinity", i)) fail("NONFINITE_JSON", "-Infinity");
      var m = /^(-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?/.exec(text.slice(i, i + 4096));
      if (!m) err("Expecting value");
      i += m[0].length;
      if (m[2] === undefined && m[3] === undefined) return BigInt(m[1]);
      return Number(m[0]);
    }
    function string() {
      i++;
      var out = "";
      for (;;) {
        if (i >= n) err("Unterminated string");
        var c = text.charCodeAt(i);
        if (c === 34) { i++; return out; }
        if (c < 32) err("Invalid control character");
        if (c !== 92) { out += text[i++]; continue; }
        var e = text[i + 1];
        i += 2;
        if (e === '"') out += '"'; else if (e === "\\") out += "\\"; else if (e === "/") out += "/";
        else if (e === "b") out += "\b"; else if (e === "f") out += "\f"; else if (e === "n") out += "\n";
        else if (e === "r") out += "\r"; else if (e === "t") out += "\t";
        else if (e === "u") {
          var hex = text.slice(i, i + 4);
          if (!/^[0-9a-fA-F]{4}$/.test(hex)) err("Invalid \\uXXXX escape");
          var cu = parseInt(hex, 16);
          i += 4;
          if (cu >= 0xd800 && cu <= 0xdbff && text[i] === "\\" && text[i + 1] === "u") {
            var hex2 = text.slice(i + 2, i + 6);
            if (/^[0-9a-fA-F]{4}$/.test(hex2)) {
              var lo = parseInt(hex2, 16);
              if (lo >= 0xdc00 && lo <= 0xdfff) { out += String.fromCharCode(cu, lo); i += 6; continue; }
            }
          }
          out += String.fromCharCode(cu);
        } else err("Invalid \\escape");
      }
    }
    function array() {
      i++;
      var out = [];
      ws();
      if (text[i] === "]") { i++; return out; }
      for (;;) {
        out.push(value());
        ws();
        if (text[i] === ",") { i++; continue; }
        if (text[i] === "]") { i++; return out; }
        err("Expecting ',' delimiter");
      }
    }
    function object() {
      i++;
      var pairs = [];
      ws();
      if (text[i] === "}") { i++; return newDict(); }
      for (;;) {
        ws();
        if (text[i] !== '"') err("Expecting property name enclosed in double quotes");
        var key = string();
        ws();
        if (text[i] !== ":") err("Expecting ':' delimiter");
        i++;
        pairs.push([key, value()]);
        ws();
        if (text[i] === ",") { i++; continue; }
        if (text[i] === "}") { i++; break; }
        err("Expecting ',' delimiter");
      }
      var result = newDict();
      for (var p = 0; p < pairs.length; p++) {
        if (has(result, pairs[p][0])) fail("DUPLICATE_JSON_KEY", pairs[p][0]);
        result[pairs[p][0]] = pairs[p][1];
      }
      return result;
    }
    if (text.charCodeAt(0) === 0xfeff) err("Unexpected UTF-8 BOM");
    var result = value();
    ws();
    if (i !== n) err("Extra data");
    return result;
  }

  function pyFloatRepr(x) {
    if (!isFinite(x)) throw new RangeError("Out of range float values are not JSON compliant");
    if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
    var parts = Math.abs(x).toExponential().split("e");
    var digits = parts[0].replace(".", ""), decpt = parseInt(parts[1], 10) + 1, sign = x < 0 ? "-" : "";
    if (decpt > 16 || decpt <= -4) {
      var exp = decpt - 1;
      return sign + (digits.length > 1 ? digits[0] + "." + digits.slice(1) : digits) + "e" +
        (exp < 0 ? "-" : "+") + String(Math.abs(exp)).padStart(2, "0");
    }
    if (decpt <= 0) return sign + "0." + "0".repeat(-decpt) + digits;
    if (decpt >= digits.length) return sign + digits + "0".repeat(decpt - digits.length) + ".0";
    return sign + digits.slice(0, decpt) + "." + digits.slice(decpt);
  }
  function quote(s) {
    var out = '"';
    for (var i = 0; i < s.length; i++) {
      var c = s.charCodeAt(i), ch = s[i];
      if (ch === '"') out += '\\"';
      else if (ch === "\\") out += "\\\\";
      else if (ch === "\n") out += "\\n";
      else if (ch === "\r") out += "\\r";
      else if (ch === "\t") out += "\\t";
      else if (ch === "\b") out += "\\b";
      else if (ch === "\f") out += "\\f";
      else if (c < 32) out += "\\u" + c.toString(16).padStart(4, "0");
      else out += ch;
    }
    return out + '"';
  }
  function codePointCompare(a, b) {
    var ia = 0, ib = 0;
    while (ia < a.length && ib < b.length) {
      var ca = a.codePointAt(ia), cb = b.codePointAt(ib);
      if (ca !== cb) return ca < cb ? -1 : 1;
      ia += ca > 0xffff ? 2 : 1; ib += cb > 0xffff ? 2 : 1;
    }
    return (a.length - ia) - (b.length - ib) > 0 ? 1 : (a.length - ia) === (b.length - ib) ? 0 : -1;
  }
  // Python json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
  function canonicalJson(v) {
    if (v === null) return "null";
    if (v === true) return "true";
    if (v === false) return "false";
    if (typeof v === "bigint") return v.toString();
    if (typeof v === "number") return pyFloatRepr(v);
    if (typeof v === "string") return quote(v);
    if (v instanceof Frac) return quote(v.toString());
    if (Array.isArray(v)) return "[" + v.map(canonicalJson).join(",") + "]";
    if (isDict(v)) {
      return "{" + keys(v).sort(codePointCompare).map(function (k) {
        return quote(k) + ":" + canonicalJson(v[k]);
      }).join(",") + "}";
    }
    throw new TypeError("Object is not JSON serializable");
  }

  /* ---------- UTF-8 and SHA-256 (FIPS 180-4) ---------- */
  function utf8(s) {
    var out = [];
    for (var i = 0; i < s.length; i++) {
      var c = s.charCodeAt(i);
      if (c < 0x80) out.push(c);
      else if (c < 0x800) out.push(0xc0 | (c >> 6), 0x80 | (c & 63));
      else if (c >= 0xd800 && c <= 0xdfff) {
        var lo = s.charCodeAt(i + 1);
        if (c > 0xdbff || !(lo >= 0xdc00 && lo <= 0xdfff)) throw new TypeError("UnicodeEncodeError: surrogates not allowed");
        var cp = 0x10000 + ((c - 0xd800) << 10) + (lo - 0xdc00);
        i++;
        out.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 63), 0x80 | ((cp >> 6) & 63), 0x80 | (cp & 63));
      } else out.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
    }
    return out;
  }
  var K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2];
  function sha256Bytes(bytes) {
    var h = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    var len = bytes.length, total = ((len + 9 + 63) >> 6) << 6;
    var m = new Uint8Array(total);
    m.set(bytes);
    m[len] = 0x80;
    var bitsHigh = Math.floor(len / 0x20000000), bitsLow = (len << 3) >>> 0;
    m[total - 8] = bitsHigh >>> 24; m[total - 7] = bitsHigh >>> 16; m[total - 6] = bitsHigh >>> 8; m[total - 5] = bitsHigh;
    m[total - 4] = bitsLow >>> 24; m[total - 3] = bitsLow >>> 16; m[total - 2] = bitsLow >>> 8; m[total - 1] = bitsLow;
    var w = new Int32Array(64);
    for (var off = 0; off < total; off += 64) {
      for (var t = 0; t < 16; t++) {
        w[t] = (m[off + 4 * t] << 24) | (m[off + 4 * t + 1] << 16) | (m[off + 4 * t + 2] << 8) | m[off + 4 * t + 3];
      }
      for (t = 16; t < 64; t++) {
        var x = w[t - 15], y = w[t - 2];
        var s0 = ((x >>> 7) | (x << 25)) ^ ((x >>> 18) | (x << 14)) ^ (x >>> 3);
        var s1 = ((y >>> 17) | (y << 15)) ^ ((y >>> 19) | (y << 13)) ^ (y >>> 10);
        w[t] = (w[t - 16] + s0 + w[t - 7] + s1) | 0;
      }
      var a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
      for (t = 0; t < 64; t++) {
        var S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
        var ch = (e & f) ^ (~e & g);
        var t1 = (k + S1 + ch + K[t] + w[t]) | 0;
        var S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
        var maj = (a & b) ^ (a & c) ^ (b & c);
        var t2 = (S0 + maj) | 0;
        k = g; g = f; f = e; e = (d + t1) | 0; d = c; c = b; b = a; a = (t1 + t2) | 0;
      }
      h[0] = (h[0] + a) | 0; h[1] = (h[1] + b) | 0; h[2] = (h[2] + c) | 0; h[3] = (h[3] + d) | 0;
      h[4] = (h[4] + e) | 0; h[5] = (h[5] + f) | 0; h[6] = (h[6] + g) | 0; h[7] = (h[7] + k) | 0;
    }
    return h.map(function (v) { return (v >>> 0).toString(16).padStart(8, "0"); }).join("");
  }
  function sha256(text) { return sha256Bytes(utf8(text)); }

  /* ---------- receipt semantics (mirrors receipt.py) ---------- */
  function hashRow(row) {
    var copy = newDict();
    keys(row).forEach(function (k) { if (k !== "hash") copy[k] = row[k]; });
    return sha256(canonicalJson(copy));
  }
  function budget(value) {
    if (!isPyNumber(value) || !isFinite(toFloat(value)) || toFloat(value) < 0) fail("INVALID_BUDGET");
    return toFloat(value);
  }
  function priorAndBand(priorExact, priorBand) {
    var prior = binary(priorExact, "INVALID_PRIOR", true);
    if (!prior["0"].add(prior["1"]).eq(ONE) || prior["0"].isZero() || prior["1"].isZero()) {
      fail("INVALID_PRIOR", "both binary secrets need positive prior mass");
    }
    if (!isDict(priorBand)) fail("INVALID_PRIOR_BAND");
    var low = fraction(has(priorBand, "p_low") ? priorBand.p_low : null, "INVALID_PRIOR_BAND");
    var high = fraction(has(priorBand, "p_high") ? priorBand.p_high : null, "INVALID_PRIOR_BAND");
    if (!(low.cmp(ZERO) >= 0 && low.cmp(prior["1"]) <= 0 && prior["1"].cmp(high) <= 0 && high.cmp(ONE) <= 0)) {
      fail("INVALID_PRIOR_BAND");
    }
    var alpha = has(priorBand, "alpha") ? priorBand.alpha : null;
    if (!isPyNumber(alpha) || !isFinite(toFloat(alpha)) || !(toFloat(alpha) > 0 && toFloat(alpha) < 1)) {
      fail("INVALID_PRIOR_BAND");
    }
    return { prior: prior, low: low, high: high };
  }
  function posteriorExact(priorExact, joint) {
    var prior = binary(priorExact, "INVALID_PRIOR", true);
    var j = binary(joint, "INVALID_JOINT_LIKELIHOODS", true);
    var w0 = prior["0"].mul(j["0"]), w1 = prior["1"].mul(j["1"]);
    var evidence = w0.add(w1);
    if (evidence.isZero()) fail("IMPOSSIBLE_OBSERVATION");
    return { "0": w0.div(evidence), "1": w1.div(evidence) };
  }
  function exactPmlRatio(joint, priorExact) {
    var prior = binary(priorExact, "INVALID_PRIOR", true);
    if (!prior["0"].add(prior["1"]).eq(ONE)) fail("INVALID_PRIOR");
    var j = binary(joint, "INVALID_JOINT_LIKELIHOODS", true);
    if (j["0"].isZero() && j["1"].isZero()) fail("IMPOSSIBLE_OBSERVATION");
    var evidence = prior["0"].mul(j["0"]).add(prior["1"].mul(j["1"]));
    var top = j["0"].cmp(j["1"]) >= 0 ? j["0"] : j["1"];
    return evidence.isZero() ? Infinity : top.div(evidence);
  }
  function robustPmlRatio(joint, priorExact, priorBand) {
    var pb = priorAndBand(priorExact, priorBand);
    var j = binary(joint, "INVALID_JOINT_LIKELIHOODS", true);
    var p = j["1"].cmp(j["0"]) >= 0 ? pb.low : pb.high;
    return exactPmlRatio(j, { "0": ONE.sub(p), "1": p });
  }
  function robustPmlBits(joint, priorExact, priorBand) {
    var ratio = robustPmlRatio(joint, priorExact, priorBand);
    return ratio === Infinity ? Infinity : Math.max(0, log2Fraction(ratio));
  }
  function channels(policy) {
    if (!isDict(policy) || keys(policy).length !== 4 || !LEVELS.every(function (l) { return has(policy, l); })) {
      fail("INVALID_POLICY_CHANNELS", "all four public levels are required");
    }
    var result = {};
    LEVELS.forEach(function (level) {
      var channel = policy[level];
      if (!isDict(channel) || keys(channel).length === 0) fail("INVALID_POLICY_CHANNELS");
      var outcomes = [];
      keys(channel).forEach(function (output) {
        outcomes.push([output, binary(channel[output], "INVALID_CHANNEL_PROBABILITY", true)]);
      });
      ["0", "1"].forEach(function (s) {
        var total = ZERO;
        outcomes.forEach(function (o) { total = total.add(o[1][s]); });
        if (!total.eq(ONE)) fail("CHANNEL_NOT_NORMALIZED");
      });
      if (level === "L0" && outcomes.some(function (o) { return !o[1]["0"].eq(o[1]["1"]); })) {
        fail("SECRET_DEPENDENT_ABSTENTION");
      }
      result[level] = outcomes;
    });
    return result;
  }
  function selectRewriteLevel(policy, joint, priorExact, priorBand, budgetBits) {
    var ch = channels(policy);
    var j = binary(joint, "INVALID_JOINT_LIKELIHOODS", true);
    var b = budget(budgetBits);
    priorAndBand(priorExact, priorBand);
    for (var li = 0; li < LEVELS.length; li++) {
      var safe = true, outcomes = ch[LEVELS[li]];
      for (var oi = 0; oi < outcomes.length; oi++) {
        var row = outcomes[oi][1];
        var projected = { "0": j["0"].mul(row["0"]), "1": j["1"].mul(row["1"]) };
        if (projected["0"].isZero() && projected["1"].isZero()) continue;
        if (robustPmlBits(projected, priorExact, priorBand) > b) { safe = false; break; }
      }
      if (safe) return LEVELS[li];
    }
    fail("BUDGET_ALREADY_EXCEEDED");
  }
  function header(bundle) {
    var h = newDict();
    ["schema", "budget_bits", "prior_exact", "prior_band", "channel_scope"].forEach(function (k) {
      if (!has(bundle, k)) throw new TypeError("KeyError: " + k);
      h[k] = bundle[k];
    });
    return h;
  }
  function contextHash(bundle) { return sha256(canonicalJson(header(bundle))); }
  function sameRationals(actual, expected, code) {
    if (!sameBinary(binary(actual, code, true), expected)) fail(code);
  }
  function isNonNegInt(v) { return isPyInt(v) && v >= 0n; }
  function verifyReferences(row) {
    ["input_text", "output_text", "semantic_claims", "selected_channel_output"].forEach(function (k) {
      if (has(row, k)) fail("PLAINTEXT_RECEIPT_FIELD");
    });
    ["input", "output"].forEach(function (side) {
      var digest = row[side + "_sha256"], length = row[side + "_char_len"];
      if (typeof digest !== "string" || !HEX_HASH.test(digest)) fail("INVALID_TEXT_REFERENCE");
      if (!isNonNegInt(length)) fail("INVALID_TEXT_REFERENCE");
    });
    var summary = row.claim_summary;
    if (!isDict(summary) || keys(summary).length !== 2 || !has(summary, "total") || !has(summary, "kinds") ||
        !isDict(summary.kinds)) fail("INVALID_CLAIM_SUMMARY");
    var kinds = keys(summary.kinds);
    if (!kinds.every(function (k) { return CLAIM_KINDS.indexOf(k) >= 0; }) ||
        ![summary.total].concat(kinds.map(function (k) { return summary.kinds[k]; })).every(isNonNegInt)) {
      fail("INVALID_CLAIM_SUMMARY");
    }
    var total = 0n;
    kinds.forEach(function (k) { total += summary.kinds[k]; });
    if (summary.total !== total) fail("INVALID_CLAIM_SUMMARY");
    var ch = channels(row.policy_channels);
    LEVELS.forEach(function (level) {
      ch[level].forEach(function (o) { if (!HEX_HASH.test(o[0])) fail("INVALID_CHANNEL_REFERENCE"); });
    });
  }
  function verifyRow(row, seq, prevHash, joint, bundle, ctxHash) {
    if (!isDict(row)) fail("INVALID_ROW");
    var missing = ROW_FIELDS.filter(function (k) { return !has(row, k); });
    if (missing.length) fail("MISSING_ROW_FIELD", missing.sort().join(","));
    if (typeof row.seq === "boolean" || !pyEq(row.seq, BigInt(seq))) fail("SEQUENCE_MISMATCH");
    if (!pyEq(row.prev_hash, prevHash)) fail("HASH_CHAIN_MISMATCH");
    if (typeof row.hash !== "string" || !HEX_HASH.test(row.hash) || hashRow(row) !== row.hash) fail("HASH_MISMATCH");
    if (!pyEq(row.context_hash, ctxHash)) fail("CONTEXT_HASH_MISMATCH");
    if (row.kind !== "disclosure" || row.direction !== "outbound" || typeof row.recipient !== "string" || !row.recipient) {
      fail("INVALID_LEDGER_METADATA");
    }
    if (row.free_text_checked !== true) fail("UNCHECKED_FREE_TEXT");
    if (!isNonNegInt(row.literal_346_count)) fail("INVALID_LITERAL_COUNT");
    if (!pyEq(row.prior_band, bundle.prior_band) || !pyEq(row.budget_bits, bundle.budget_bits)) fail("CONTEXT_MISMATCH");
    if (row.policy_mode !== "deterministic" && row.policy_mode !== "randomized") fail("INVALID_POLICY_MODE");
    verifyReferences(row);
    var chosen = selectRewriteLevel(row.policy_channels, joint, bundle.prior_exact, bundle.prior_band, bundle.budget_bits);
    if (!pyEq(row.rewrite_level, chosen)) fail("ACTION_POLICY_MISMATCH", "rewrite level");
    var stripped = has(row, "pii_stripped") ? row.pii_stripped : false;
    if (typeof stripped !== "boolean") fail("INVALID_PII_ACTION");
    var expectedAction = chosen === "L0" ? "abstain" : chosen !== "L3" ? "rewrite" : "release";
    if (!pyEq(row.action, expectedAction)) fail("ACTION_POLICY_MISMATCH", "action");
    var outcomes = channels(row.policy_channels)[chosen], likelihoods = null;
    outcomes.forEach(function (o) { if (o[0] === row.output_sha256) likelihoods = o[1]; });
    if (likelihoods === null) fail("CHANNEL_OUTPUT_MISMATCH");
    sameRationals(row.likelihoods_exact, likelihoods, "LIKELIHOOD_MISMATCH");
    var nextJoint = { "0": joint["0"].mul(likelihoods["0"]), "1": joint["1"].mul(likelihoods["1"]) };
    sameRationals(row.joint_likelihoods_exact, nextJoint, "JOINT_LIKELIHOOD_MISMATCH");
    var posterior = posteriorExact(bundle.prior_exact, nextJoint);
    sameRationals(row.posterior_exact, posterior, "POSTERIOR_MISMATCH");
    var pml = robustPmlBits(nextJoint, bundle.prior_exact, bundle.prior_band);
    var ratio = robustPmlRatio(nextJoint, bundle.prior_exact, bundle.prior_band);
    var stated = fraction(row.pml_ratio_exact, "PML_RATIO_MISMATCH");
    if (ratio === Infinity || !stated.eq(ratio)) fail("PML_RATIO_MISMATCH");
    var reported = row.cumulative_exact_pml_bits;
    if (!isPyNumber(reported) || !isFinite(toFloat(reported)) || !(Math.abs(toFloat(reported) - pml) <= 1e-12)) {
      fail("PML_MISMATCH");
    }
    if (pml > toFloat(bundle.budget_bits)) fail("BUDGET_EXCEEDED");
    return { joint: nextJoint, posterior: posterior, pml: pml };
  }
  function splitLines(text) {
    return text.split(/\r\n|[\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029]/);
  }
  function deepCopy(v) {
    if (Array.isArray(v)) return v.map(deepCopy);
    if (isDict(v)) { var o = newDict(); keys(v).forEach(function (k) { o[k] = deepCopy(v[k]); }); return o; }
    return v;
  }
  function loadBundle(source) {
    if (typeof source !== "string") return deepCopy(source);
    try {
      return parseJson(source);
    } catch (exc) {
      if (!(exc instanceof DecodeError)) throw exc;
      var entries = [];
      try {
        splitLines(source).forEach(function (line) { if (line.trim()) entries.push(parseJson(line)); });
      } catch (exc2) {
        if (exc2 instanceof DecodeError) fail("INVALID_JSON", exc2.message);
        throw exc2;
      }
      if (entries.length < 2 || entries.some(function (e) { return !isDict(e); })) fail("INVALID_JSONL");
      var head = entries[0], foot = entries[entries.length - 1];
      if (head.kind !== "receipt_header" || foot.kind !== "receipt_anchor") fail("INVALID_JSONL");
      var bundle = newDict();
      keys(head).forEach(function (k) { if (k !== "kind") bundle[k] = head[k]; });
      bundle.rows = entries.slice(1, -1);
      bundle.anchor = has(foot, "anchor") ? foot.anchor : null;
      bundle.row_count = has(foot, "row_count") ? foot.row_count : null;
      return bundle;
    }
  }
  /* verify(source, expectedAnchor): source is JSON/JSONL text or a parsed bundle.
     Returns the replay summary or throws VerificationError with a stable code. */
  function verify(source, expectedAnchor) {
    try {
      var bundle = loadBundle(source);
      if (!isDict(bundle) || bundle.schema !== SCHEMA) fail("INVALID_SCHEMA");
      if (!BUNDLE_FIELDS.every(function (k) { return has(bundle, k); })) fail("MISSING_BUNDLE_FIELD");
      if (bundle.channel_scope !== "declared_finite_channel") fail("INVALID_CHANNEL_SCOPE");
      budget(bundle.budget_bits);
      var prior = priorAndBand(bundle.prior_exact, bundle.prior_band).prior;
      if (!Array.isArray(bundle.rows)) fail("INVALID_ROWS");
      if (has(bundle, "row_count") && (typeof bundle.row_count === "boolean" ||
          !pyEq(bundle.row_count, BigInt(bundle.rows.length)))) fail("ROW_COUNT_MISMATCH");
      var ctx = contextHash(bundle);
      if (has(bundle, "context_hash") && !pyEq(bundle.context_hash, ctx)) fail("CONTEXT_HASH_MISMATCH");
      var joint = { "0": ONE, "1": ONE }, posterior = prior, pml = 0, maxPml = 0, previous = ZERO_HASH;
      for (var i = 0; i < bundle.rows.length; i++) {
        var step = verifyRow(bundle.rows[i], i + 1, previous, joint, bundle, ctx);
        joint = step.joint; posterior = step.posterior; pml = step.pml;
        maxPml = Math.max(maxPml, pml);
        previous = bundle.rows[i].hash;
      }
      var anchor = bundle.rows.length ? previous : ctx;
      if (!pyEq(bundle.anchor, anchor)) fail("ANCHOR_MISMATCH");
      if (expectedAnchor !== undefined && expectedAnchor !== null && expectedAnchor !== anchor) fail("EXTERNAL_ANCHOR_MISMATCH");
      return {
        verified: true, rows: bundle.rows.length, anchor: anchor,
        posterior_exact: binaryStrings(posterior), joint_likelihoods_exact: binaryStrings(joint),
        pml_ratio_exact: String(robustPmlRatio(joint, bundle.prior_exact, bundle.prior_band)).replace("Infinity", "inf"),
        cumulative_exact_pml_bits: pml, max_cumulative_exact_pml_bits: maxPml,
        budget_bits: toFloat(bundle.budget_bits), max_posterior_error: 0, channel_scope: bundle.channel_scope
      };
    } catch (exc) {
      if (exc instanceof VerificationError) throw exc;
      throw new VerificationError("MALFORMED_BUNDLE", exc && exc.message);
    }
  }
  function check(source, expectedAnchor) {
    try { return { ok: true, code: null, result: verify(source, expectedAnchor) }; }
    catch (exc) {
      if (exc instanceof VerificationError) return { ok: false, code: exc.code, detail: exc.message };
      throw exc;
    }
  }

  /* ---------- the published tamper probes (mirrors experiments.py) ---------- */
  function rehashChain(bundle) {
    var previous = ZERO_HASH;
    bundle.rows.forEach(function (row) { row.prev_hash = previous; row.hash = hashRow(row); previous = row.hash; });
    bundle.anchor = previous;
    return bundle;
  }
  var ATTACKS = {
    one_byte_text_edit: function (b) {
      var original = b.rows[0].output_sha256;
      b.rows[0].output_sha256 = "f" + original.slice(1);
      if (b.rows[0].output_sha256 === original) b.rows[0].output_sha256 = "e" + original.slice(1);
      return b;
    },
    rewrite_level_flip: function (b) { var r = b.rows[0]; r.rewrite_level = r.rewrite_level !== "L0" ? "L0" : "L3"; return b; },
    middle_row_deletion: function (b) { b.rows.splice(Math.floor(b.rows.length / 2), 1); return b; },
    anchor_mismatch: function (b) { var f = "f".repeat(64); b.anchor = b.anchor !== f ? f : "e".repeat(64); return b; },
    forged_payload: function (b) { var l = newDict(); l["0"] = "1"; l["1"] = "1"; b.rows[0].likelihoods_exact = l; return b; },
    rehashed_action_flip: function (b) {
      b.rows[0].action = b.rows[0].action !== "abstain" ? "abstain" : "release";
      return rehashChain(b);
    },
    coherent_chain_replacement: function (b) {
      b.rows.forEach(function (row) { row.recipient = "replacement_recipient"; });
      return rehashChain(b);
    }
  };
  function attack(name, bundle) { return ATTACKS[name](deepCopy(bundle)); }

  root.TwinOdometerVerifier = {
    SCHEMA: SCHEMA, LEVELS: LEVELS, ATTACK_NAMES: Object.keys(ATTACKS),
    VerificationError: VerificationError, Frac: Frac,
    parseJson: parseJson, canonicalJson: canonicalJson, pyFloatRepr: pyFloatRepr,
    sha256: sha256, utf8: utf8, hashRow: hashRow, parseRational: parseRational,
    fracToFloat: fracToFloat, verify: verify, check: check, attack: attack, deepCopy: deepCopy
  };
})(typeof globalThis !== "undefined" ? globalThis : this);
"""

PRIOR_JS = r"""
/* Exact finite-channel counterfactual. Independent of receipt replay. */
(function (root) {
  "use strict";
  var V = root.TwinOdometerVerifier, F = V.Frac;
  var zero = new F(0n, 1n), one = new F(1n, 1n);
  function frac(s) { var a = String(s).split("/"); return new F(BigInt(a[0]), BigInt(a[1] || "1")); }
  // Evaluate the final log on Python's rounded binary64 ratio. Native JS
  // Math.log2 can differ by one ulp at a policy transition. The atanh series
  // on [1,2] converges with |t| <= 1/3; 160 fixed-point bits leave ample guard
  // precision before the single binary64 rounding of the result.
  var scale = 1n << 160n;
  function logSeries(t) {
    var square = t * t / scale, term = t, sum = t;
    for (var i = 3n; term; i += 2n) { term = term * square / scale; sum += term / i; }
    return sum;
  }
  var logTwo = logSeries(scale / 3n);
  function bits(ratio) {
    if (ratio === Infinity) return Infinity;
    var value = V.fracToFloat(ratio);
    var view = new DataView(new ArrayBuffer(8)); view.setFloat64(0, value);
    var word = view.getBigUint64(0), exponent = Number(word >> 52n) - 1023;
    var m = ((word & ((1n << 52n) - 1n)) | (1n << 52n)) << 108n;
    var t = (m - scale) * scale / (m + scale);
    var result = BigInt(exponent) * scale + logSeries(t) * scale / logTwo;
    return Math.max(0, Number(result) / Number(scale));
  }
  function observation(row, p, band) {
    var q0 = frac(row[1]), q1 = frac(row[2]);
    if (q0.isZero() && q1.isZero()) throw new Error("IMPOSSIBLE_OBSERVATION");
    var evidence = one.sub(p).mul(q0).add(p.mul(q1));
    var endpoint = band ? frac(band[q1.cmp(q0) >= 0 ? 0 : 1]) : p;
    var denominator = one.sub(endpoint).mul(q0).add(endpoint.mul(q1));
    var ratio = denominator.isZero() ? Infinity : (q1.cmp(q0) >= 0 ? q1 : q0).div(denominator);
    return { posterior: evidence.isZero() ? null : p.mul(q1).div(evidence), ratio: ratio, bits: bits(ratio) };
  }
  function utility(confusion, counts, p) {
    var mass = [zero, zero, zero], correct = [zero, zero, zero];
    confusion.forEach(function (c) {
      var s = c[0], truth = c[1], emitted = c[2];
      if (truth > 2) return;
      var w = (s ? p : one.sub(p)).mul(frac(c[3])).div(frac(counts[s]));
      mass[truth] = mass[truth].add(w);
      if (truth === emitted) correct[truth] = correct[truth].add(w);
    });
    var total = zero, hit = zero, sum = zero, recalls = [];
    mass.forEach(function (m, i) {
      total = total.add(m); hit = hit.add(correct[i]);
      recalls[i] = m.isZero() ? null : correct[i].div(m);
      if (recalls[i] !== null) sum = sum.add(recalls[i]);
    });
    var n = recalls.filter(function (r) { return r !== null; }).length;
    return { agreement: total.isZero() ? null : hit.div(total),
      macro: n ? sum.div(frac(n)) : null, recall: recalls };
  }
  function evaluate(data, mechanism, prior, band) {
    var p = frac(prior), levels = {};
    V.LEVELS.forEach(function (level) {
      var spec = data.mechanisms[mechanism][level], maximum = one;
      var outcomes = spec.rows.map(function (r) {
        var v = observation(r, p, band);
        if (v.ratio === Infinity || (maximum !== Infinity && v.ratio.cmp(maximum) > 0)) maximum = v.ratio;
        return v;
      });
      levels[level] = { outcomes: outcomes, ratio: maximum, bits: bits(maximum),
        utility: utility(spec.confusion, data.counts, p) };
    });
    return levels;
  }
  function select(levels, budget) {
    // Same convention as receipt.select_rewrite_level: exact ratios, final
    // float log2, strict <= budget, no overshoot tolerance.
    var level = V.LEVELS.find(function (l) { return levels[l].bits <= budget; });
    if (!level) throw new Error("BUDGET_ALREADY_EXCEEDED");
    return level;
  }
  root.TwinPriorCounterfactual = { frac: frac, observation: observation, utility: utility,
    evaluate: evaluate, select: select, bits: bits };
})(typeof globalThis !== "undefined" ? globalThis : this);
"""

CSS = r"""
:root {
  --bg: #FFFFFF; --ink: #111827; --ink2: #475569;
  --accent: #0F4C81; --accent2: #0284C7; --warm: #B45309; --amber-bar: #D97706;
  --gold: #F2D15A; --gold-soft: #FBE285; --gold-tint: #FEF3C7;
  --track: #F2F4F7; --tint: #F6F8FA; --line: #E2E8F0; --line-strong: #CBD5E1; --hair: #EEF2F6;
  --mono: ui-monospace, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
}
* { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; scroll-behavior: smooth; }
body { margin: 0; background: var(--bg); color: var(--ink); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; font-size: 16px; line-height: 1.62; -webkit-font-smoothing: antialiased; }
.topbar { max-width: 1080px; margin: 0 auto; padding: 24px clamp(24px, 4.5vw, 56px) 16px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px 32px; }
.brand { display: inline-flex; align-items: center; gap: 10px; color: var(--ink); text-decoration: none; font-size: 16px; font-weight: 650; letter-spacing: -.018em; }
.brand-mark { display: block; flex: none; }
nav { display: flex; flex-wrap: wrap; gap: 6px 24px; }
nav a { color: var(--ink2); text-decoration: none; font-size: 14px; font-weight: 500; transition: color 150ms ease; }
nav a:hover { color: var(--ink); }
main { max-width: 1080px; margin: 0 auto; padding: 16px clamp(24px, 4.5vw, 56px) 96px; }
.hero { margin: 4px 0 38px; }
h1 { font-size: clamp(34px, 4.4vw, 50px); font-weight: 600; line-height: 1.08; letter-spacing: -.032em; max-width: 700px; margin: 0 0 14px; color: var(--ink); }
.accent-word { color: var(--accent); }
.intro { font-size: 17px; line-height: 1.62; max-width: 660px; margin: 0; color: var(--ink2); }
section { margin: 0 0 120px; scroll-margin-top: 32px; }
section:last-of-type { margin-bottom: 64px; }
h2 { font-size: clamp(24px, 3vw, 30px); font-weight: 600; line-height: 1.2; letter-spacing: -.025em; margin: 0 0 10px; color: var(--ink); }
h3 { font-size: 17px; line-height: 1.3; margin: 0 0 6px; font-weight: 650; color: var(--ink); }
.lead { font-size: 16px; line-height: 1.6; color: var(--ink2); margin: 0 0 20px; max-width: 680px; }
.open-stage { margin: 12px 0 0; }
.instrument { padding: 4px 0 4px; }
.ctl { display: flex; flex-wrap: wrap; gap: 10px 16px; align-items: center; margin: 0 0 14px; }
.label { font-size: 14px; font-weight: 600; color: var(--ink); }
.seg { display: inline-flex; flex-wrap: wrap; gap: 2px; background: var(--track); padding: 4px; border-radius: 8px; }
.seg button { font: inherit; font-size: 14px; font-weight: 500; color: var(--ink2); background: transparent; border: 0; border-radius: 6px; padding: 7px 14px; min-height: 34px; cursor: pointer; transition: background-color 160ms ease, color 160ms ease; }
.seg button:hover { color: var(--ink); }
.seg button[aria-pressed="true"] { background: #FFFFFF; color: var(--ink); font-weight: 600; box-shadow: inset 0 0 0 1px rgba(17,24,39,.09); }
.opt, .act, .compare-toggle { font: inherit; font-size: 14px; font-weight: 500; color: var(--ink); background: #FFFFFF; border: 1px solid var(--line); border-radius: 6px; padding: 6px 13px; min-height: 34px; cursor: pointer; transition: background-color 160ms ease, color 160ms ease, border-color 160ms ease; }
.opt:hover, .act:hover, .compare-toggle:hover { border-color: var(--ink); color: var(--ink); }
.opt[aria-checked="true"], .act[aria-pressed="true"], .act.primary { background: var(--accent); border-color: var(--accent); color: #FFFFFF; font-weight: 550; }
.act.secondary { background: #FFFFFF; border-color: var(--line); color: var(--ink2); }
.act.secondary:hover { border-color: var(--ink); color: var(--ink); }
button:focus-visible, a:focus-visible, input:focus-visible, summary:focus-visible { outline: 2px solid var(--accent2); outline-offset: 2px; }
.meta { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 6px 20px; margin: 18px 0 8px; font-size: 14px; }
.meta .to { font-weight: 500; color: var(--ink2); }
.s1-counts { font-size: 14px; color: var(--ink2); font-variant-numeric: tabular-nums; }
.s1-counts strong { color: var(--accent); font-weight: 680; }
.s1-counts.exposed strong { color: var(--warm); }
.exposure { height: 5px; background: var(--accent); border-radius: 3px; margin: 0 0 22px; overflow: hidden; }
.exposure span { display: block; height: 100%; background: var(--gold); border-radius: 3px; transition: width 220ms cubic-bezier(.16,1,.3,1); }
.answer { font-size: 18px; line-height: 1.85; max-width: 968px; margin: 0 0 14px; color: var(--ink); overflow-wrap: anywhere; }
.sp { padding: 2px 6px; border-radius: 4px; -webkit-box-decoration-break: clone; box-decoration-break: clone; cursor: pointer; transition: background-color 200ms cubic-bezier(.16,1,.3,1), color 200ms; }
.sp.written { background: var(--gold-soft); color: var(--ink); font-weight: 600; }
.sp.band, .sp.generalized, .sp.removed { background: var(--accent); color: #FFFFFF; font-weight: 500; }
.sp:focus-visible { outline: 2px solid var(--ink); outline-offset: 3px; }
.empty-clue { display: inline-block; min-width: 8px; min-height: 12px; }
.custom-state { align-self: center; font-size: 14px; font-weight: 600; color: var(--accent); padding: 0 4px; }
.custom-state:empty { display: none; }
.inspect { font-size: 14px; line-height: 1.5; color: var(--ink2); min-height: 24px; margin: 0 0 12px; overflow-wrap: anywhere; }
.s1-foot { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px 24px; }
.legend { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 20px; font-size: 14px; color: var(--ink2); }
.key { display: inline-block; width: 10px; height: 10px; margin-right: 7px; vertical-align: -1px; border-radius: 3px; }
.key.exposed { background: var(--gold-soft); }
.key.changed { background: var(--accent); }
.specimen-bar { display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px 22px; margin: 14px 0 6px; font-size: 14px; color: var(--ink2); }
.pick-group { display: inline-flex; align-items: baseline; gap: 10px; }
.pick-label { font-size: 14px; color: var(--ink2); }
.inline-seg { display: inline-flex; gap: 10px; }
.inline-seg button { font: inherit; font-size: 14px; font-weight: 450; color: var(--ink2); background: transparent; border: 0; padding: 2px 0; cursor: pointer; transition: color 150ms ease; }
.inline-seg button:hover { color: var(--ink); }
.inline-seg button[aria-pressed="true"] { color: var(--ink); font-weight: 650; box-shadow: inset 0 -2px 0 var(--accent); }
.reset { font: inherit; font-size: 14px; font-weight: 550; color: var(--accent); background: none; border: 0; padding: 2px 0; min-height: 28px; cursor: pointer; text-align: left; }
.reset:hover { color: var(--ink); }
.strip { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 36px; margin-top: 20px; }
.big { font-size: 32px; font-weight: 680; font-variant-numeric: tabular-nums; letter-spacing: -.025em; }
.cells { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 8px; }
.cell { width: 18px; height: 18px; border-radius: 3px; background: var(--track); }
.cell.hit { background: var(--accent); }
details { margin-top: 16px; max-width: 100%; }
summary { cursor: pointer; font-size: 14px; font-weight: 500; color: var(--ink2); transition: color 150ms ease; }
summary:hover { color: var(--ink); }
details p, details li, .note { font-size: 15px; color: var(--ink2); line-height: 1.6; }
details p, .note { margin: 10px 0 0; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: right; padding: 12px 10px; font-size: 15px; }
th { font-size: 14px; font-weight: 600; color: var(--ink2); }
tbody td { border-top: 1px solid var(--hair); }
th:first-child, td:first-child { text-align: left; }
.mono { font-family: var(--mono); font-size: 14px; overflow-wrap: anywhere; }
.table-wrap { overflow-x: auto; margin-top: 12px; }
.inst { display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(0, 0.85fr); gap: 48px; align-items: start; }
.plot { margin: 0; min-width: 0; }
.scope-line { font-size: 14px; color: var(--ink2); margin-top: 10px; line-height: 1.5; }
.console { display: grid; gap: 22px; align-content: start; }
.param-head { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; margin-bottom: 6px; }
.readout { font-size: 20px; font-weight: 680; line-height: 1.2; font-variant-numeric: tabular-nums; color: var(--ink); }
.prior-takeaway { margin-top: 14px; font-size: 14px; line-height: 1.5; color: var(--ink2); font-variant-numeric: tabular-nums; }
.prior-takeaway .acc-big { display: block; font-size: 44px; font-weight: 680; line-height: 1.02; letter-spacing: -.03em; color: var(--ink); margin: 0 0 8px; }
.prior-takeaway .picked { display: block; font-size: 15px; font-weight: 600; color: var(--ink); margin: 0 0 6px; }
.prior-box { display: grid; grid-template-columns: minmax(220px, 280px) minmax(0, 1fr); gap: 16px 32px; align-items: start; margin-top: 12px; }
.prior-comparison { display: grid; gap: 16px; margin: 6px 0 0; }
.prior-method h3 { font-size: 15px; margin: 0 0 6px; }
.prior-cap { font-size: 14px; color: var(--ink2); margin: 0 0 6px; }
.prior-pair { display: grid; grid-template-columns: repeat(2, minmax(0, 160px)); gap: 8px 20px; align-items: start; }
.prior-col .col-tag { display: block; font-size: 14px; font-weight: 500; color: var(--ink2); margin-bottom: 2px; }
.prior-col.scenario .col-tag, .prior-col.scenario .prob-big { color: var(--accent); }
.prob-big { display: block; font-size: 24px; font-weight: 700; line-height: 1.15; font-variant-numeric: tabular-nums; color: var(--ink); }
.flip-note { font-size: 14px; font-weight: 600; color: var(--warm); margin-top: 4px; }
.precision { margin: 4px 0 0; }
.precision summary { color: var(--ink2); font-size: 14px; font-weight: 500; font-variant-numeric: tabular-nums; }
.precision span { font-size: 14px; overflow-wrap: anywhere; }
input[type=range] { -webkit-appearance: none; appearance: none; width: 100%; height: 28px; background: transparent; margin: 2px 0; cursor: pointer; }
input[type=range]::-webkit-slider-runnable-track { height: 4px; border-radius: 2px; background: linear-gradient(to right, var(--accent) 0%, var(--accent) var(--pct, 0%), var(--line) var(--pct, 0%), var(--line) 100%); }
input[type=range]::-moz-range-track { height: 4px; border-radius: 2px; background: var(--line); }
input[type=range]::-moz-range-progress { height: 4px; border-radius: 2px; background: var(--accent); }
input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; appearance: none; width: 18px; height: 18px; margin-top: -7px; background: #FFFFFF; border: 2.5px solid var(--accent); border-radius: 9px; transition: transform 140ms ease, background-color 140ms ease; }
input[type=range]::-moz-range-thumb { width: 18px; height: 18px; background: #FFFFFF; border: 2.5px solid var(--accent); border-radius: 9px; }
input[type=range]:hover::-webkit-slider-thumb { transform: scale(1.1); }
input[type=range]:active::-webkit-slider-thumb { background: var(--accent); }
svg.chart { display: block; width: 100%; margin: 8px 0 12px; }
svg.chart text { font-family: inherit; font-size: 14px; fill: var(--ink2); }
.cohort-stage { margin-top: 44px; }
.cohort { display: block; width: 100%; overflow: visible; margin-top: 8px; }
.cohort text { font: 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: var(--ink2); }
.cohort g[data-person] { transition: transform 220ms cubic-bezier(.16,1,.3,1); cursor: crosshair; }
.cohort g[data-person]:hover circle, .cohort g[data-person]:focus circle { stroke: var(--ink); stroke-width: 2.5; }
.pairs { display: grid; gap: 10px; margin-top: 12px; }
.pairs .grp { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.pairs .grp .label { min-width: 210px; }
.bars { display: grid; gap: 10px; margin-top: 20px; max-width: 700px; }
.hbar { display: grid; grid-template-columns: 120px minmax(0, 1fr) 96px; gap: 14px; align-items: center; font-size: 15px; }
.hbar .track { height: 8px; background: var(--track); border-radius: 3px; position: relative; }
.hbar .fill { position: absolute; left: 0; top: 0; bottom: 0; border-radius: 3px; transition: width 300ms ease; }
.hbar .val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 650; }
.transport { gap: 8px; margin: 0 0 18px; }
.transport output { font-size: 15px; font-weight: 600; color: var(--ink); font-variant-numeric: tabular-nums; margin-left: 8px; }
.posterior { width: 100%; display: block; margin: 6px 0 16px; }
.posterior text { font: 14px -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: var(--ink2); }
.leak { display: flex; gap: 8px 14px; align-items: baseline; flex-wrap: wrap; margin: 4px 0 22px; }
.leak .big { font-size: 44px; font-weight: 680; line-height: 1.02; letter-spacing: -.03em; color: var(--ink); }
.gloss { font-size: 14px; color: var(--ink2); }
.turn-sequence { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin: 0 0 12px; }
.turn-node { font: inherit; font-size: 14px; line-height: 1.3; background: var(--tint); border: 0; border-radius: 6px; min-height: 52px; color: var(--ink2); padding: 10px 8px 8px; cursor: pointer; opacity: .52; text-align: left; display: flex; flex-direction: column; gap: 2px; box-shadow: inset 0 2px 0 var(--line); transition: background-color 180ms ease, opacity 180ms ease, box-shadow 180ms ease; }
.turn-node strong { font-size: 14px; font-weight: 650; color: var(--ink); }
.turn-node span { font-size: 13px; color: var(--ink2); }
.turn-node.reached { opacity: 1; box-shadow: inset 0 2px 0 var(--accent); }
.turn-node[aria-current="true"] { background: #FFFFFF; opacity: 1; box-shadow: inset 0 3px 0 var(--accent), inset 0 0 0 1px var(--line); }
.turn-node[aria-current="true"] span { color: var(--ink); font-weight: 550; }
.ledger-status { display: flex; flex-wrap: wrap; align-items: center; gap: 12px 20px; margin-top: 8px; }
.ledger-actions { display: inline-flex; align-items: center; margin-left: auto; }
.ledger-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 6px 20px; font-size: 14px; margin-top: 10px; }
.ledger-head .who { font-size: 14px; color: var(--ink2); }
.badge { font-size: 16px; font-weight: 620; white-space: nowrap; }
.badge .glyph { display: inline-block; margin-right: 6px; font-weight: 700; }
.badge.ok { color: var(--accent); }
.badge.bad { color: var(--warm); }
.odo { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; margin: 16px 0 0; font-variant-numeric: tabular-nums; }
#s4-cumulative { font-size: 44px; font-weight: 680; line-height: 1.02; letter-spacing: -.03em; color: var(--ink); }
.odo .of { font-size: 20px; font-weight: 450; color: var(--ink2); }
.odo .k { font-size: 14px; color: var(--ink2); }
.rail { position: relative; height: 6px; background: var(--track); border-radius: 3px; margin: 34px 0 18px; }
.rail .fill { position: absolute; top: 0; bottom: 0; background: var(--accent); border-right: 1px solid #FFFFFF; border-radius: 2px; transition: left 220ms ease, width 220ms cubic-bezier(.16,1,.3,1); }
.rail.unverified .fill { background: var(--line-strong); }
.rail .cap { position: absolute; top: -6px; bottom: -6px; width: 2px; margin-left: -1px; background: var(--ink); }
.tick-label { position: absolute; font-size: 14px; color: var(--ink2); white-space: nowrap; transform: translateX(-50%); font-variant-numeric: tabular-nums; }
.tick-label.start { transform: none; }
.tick-label.end { transform: translateX(-100%); }
.tick-label.above { bottom: 16px; }
#s4-stored:empty { display: none; }
.chain { display: grid; align-items: stretch; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 10px; margin: 24px 0 20px; }
.chain-node { min-width: 0; min-height: 76px; font-size: 14px; line-height: 1.35; padding: 12px 10px 10px; border-radius: 6px; background: var(--tint); color: var(--ink2); box-shadow: inset 0 3px 0 var(--line); display: flex; flex-direction: column; gap: 3px; transition: background-color 200ms ease, box-shadow 200ms ease; }
.chain-node strong { font-size: 14px; font-weight: 680; color: var(--ink); }
.chain-node span { display: block; font-size: 13px; }
.chain-node.checked { background: var(--tint); color: var(--accent); box-shadow: inset 0 3px 0 var(--accent); }
.chain-node.broken { background: var(--gold-tint); color: var(--ink); box-shadow: inset 0 3px 0 var(--amber-bar); }
.chain-node.broken strong { color: var(--warm); }
.chain-node.current:not(.broken) { background: #FFFFFF; box-shadow: inset 0 3px 0 var(--accent), inset 0 0 0 1px var(--line); }
.ledger-table { table-layout: fixed; margin-top: 8px; }
.ledger-table td { height: 44px; overflow-wrap: anywhere; }
.ledger-table th:nth-child(1) { width: 10%; }
.ledger-table th:nth-child(2) { width: 46%; }
.ledger-table th:nth-child(3) { width: 18%; }
.ledger-table th:nth-child(4) { width: 26%; }
.ledger-table th:nth-child(2), .ledger-table td:nth-child(2) { text-align: left; }
.ledger-table .step { color: var(--ink2); }
.ledger-table tr.reduced td:nth-child(2) { font-weight: 620; color: var(--accent); }
.level-tag { display: inline-block; margin-left: 6px; font-size: 14px; font-weight: 500; color: var(--ink2); }
.ledger-table tr.reduced .level-tag { color: var(--accent); }
.edit-field { font: inherit; color: inherit; border: 0; padding: 3px 6px; margin: -3px -6px; border-radius: 4px; background: transparent; cursor: pointer; text-align: inherit; transition: background-color 150ms ease; }
.edit-field:hover { background: var(--gold-soft); color: var(--ink); }
.ledger-table tr.edited { background: var(--gold-tint); color: var(--ink); }
.ledger-table tr.tampered td.step { color: var(--ink); }
.acts { display: grid; grid-template-columns: repeat(auto-fill, minmax(210px, 1fr)); gap: 8px; margin-top: 14px; }
.acts .act { text-align: left; padding: 8px 13px; min-height: 38px; }
.technical-table { table-layout: fixed; }
.technical-table th, .technical-table td { overflow-wrap: anywhere; vertical-align: top; }
.technical-table th:first-child { width: 8%; }
.technical-table th:nth-child(2) { width: 35%; }
.technical-table th:nth-child(3) { width: 27%; }
.technical-table th:nth-child(4) { width: 30%; }
.technical-dl { display: grid; grid-template-columns: 200px minmax(0, 1fr); gap: 8px 18px; margin: 14px 0 0; font-size: 15px; }
.technical-dl dt { font-weight: 620; color: var(--ink); }
.technical-dl dd { margin: 0; overflow-wrap: anywhere; color: var(--ink2); }
.technical-code { color: var(--ink2); }
.receipt-json { white-space: pre-wrap; overflow-wrap: anywhere; }
.verdict { margin-top: 16px; }
.verdict.good { display: none; }
.verdict .status { font-size: 18px; line-height: 1.35; font-weight: 650; max-width: 720px; color: var(--warm); }
.verdict p { margin: 6px 0 0; font-size: 15px; color: var(--ink2); max-width: 720px; }
.foot { font-size: 14px; color: var(--ink2); margin: 12px 0 0; max-width: 780px; line-height: 1.55; }
.faults { display: grid; gap: 40px; margin-top: 32px; }
.fault { display: grid; grid-template-columns: 240px minmax(0, 1fr); gap: 8px 28px; align-items: baseline; }
.fault .tag { font-size: 22px; font-weight: 680; line-height: 1.15; letter-spacing: -.02em; color: var(--ink); font-variant-numeric: tabular-nums; margin: 0; }
.fault:first-child .tag { color: var(--accent); }
.fault .tag-sub { display: block; font-size: 14px; font-weight: 450; color: var(--ink2); margin-top: 3px; letter-spacing: 0; }
.fault .plan { margin: 0; font-size: 16px; font-weight: 400; line-height: 1.5; color: var(--ink2); }
.fault .plan strong { color: var(--ink); font-weight: 620; }
.fault details { grid-column: 1 / -1; margin: 4px 0 0; max-width: 100%; }
.fault ul { margin: 8px 0 0; padding-left: 18px; }
.fault details[open] ul { animation: reveal 200ms cubic-bezier(.16,1,.3,1); }
.micro-evidence { grid-column: 1 / -1; width: 100%; min-width: 0; margin-top: 4px; }
.micro { display: block; width: 100%; margin: 6px 0 0; }
.evidence-row { display: block; margin: 10px 0; font-size: 14px; }
.evidence-row svg { display: block; height: 18px; width: 100%; border-radius: 3px; }
.evidence-row .micro-caption { justify-content: space-between; margin-bottom: 6px; }
.micro-caption { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: 14px; color: var(--ink2); margin-top: 6px; }
.split-distribution { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 4px 12px; font-size: 14px; color: var(--ink2); margin-top: 6px; }
.split-metrics { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin-top: 10px; font-size: 14px; color: var(--ink); }
.count-group { white-space: nowrap; }
.member-row { font-size: 14px; margin: 12px 0; color: var(--ink); }
.member-row svg { display: block; width: 100%; height: auto; margin-top: 5px; }
.colophon { max-width: 1080px; margin: 0 auto; padding: 0 clamp(24px, 4.5vw, 56px) 56px; font-size: 14px; color: var(--ink2); }
@keyframes reveal { from { opacity: 0; transform: translateY(-4px); } to { opacity: 1; transform: translateY(0); } }
@media (max-width: 720px) {
  .topbar { padding: 20px 20px 12px; gap: 10px 18px; }
  nav { gap: 6px 14px; }
  main { padding: 16px 20px 72px; }
  .hero { margin: 8px 0 44px; }
  section { margin-bottom: 84px; }
  .inst, .strip, .prior-box { grid-template-columns: minmax(0, 1fr); gap: 24px; }
  .console { grid-row: 1; }
  .fault { grid-template-columns: minmax(0, 1fr); gap: 6px; }
  .chain { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  .turn-sequence { grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
  .ledger-table th, .ledger-table td { padding: 10px 4px; font-size: 14px; }
  .ledger-table th:nth-child(1) { width: 11%; }
  .ledger-table th:nth-child(2) { width: 41%; }
  .ledger-table th:nth-child(3) { width: 20%; }
  .ledger-table th:nth-child(4) { width: 28%; }
  .level-tag { margin-left: 4px; }
  .seg.wide { display: inline-flex; max-width: 100%; }
  .pairs .grp .label { min-width: 100%; }
  .hbar { grid-template-columns: 96px minmax(0, 1fr) 84px; }
  .technical-dl { grid-template-columns: minmax(0, 1fr); }
  .answer { font-size: 17px; line-height: 1.85; }
  .prior-takeaway .acc-big, .leak .big, #s4-cumulative { font-size: 36px; }
  .badge { white-space: normal; }
  .ledger-actions { margin-left: 0; }
  .posterior .curve-label { font-size: 12px; }
  .split-distribution { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .split-metrics { grid-template-columns: 1fr; gap: 4px; }
  .colophon { padding: 0 20px 44px; }
}
@media (max-width: 420px) { .cohort text:not([data-group]) { font-size: 12px; letter-spacing: -.02em; } }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; scroll-behavior: auto !important; } }
"""

APP_JS = r"""
(function () {
  "use strict";
  var V = window.TwinOdometerVerifier;
  var D = JSON.parse(document.getElementById("twin-odometer-data").textContent);
  function $(id) { return document.getElementById(id); }
  function el(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
  function pct(x) { return (100 * x).toFixed(1) + "%"; }
  function human(s) { return s.replace(/_/g, " "); }
  function seg(container, items, current, onPick) {
    container.textContent = "";
    items.forEach(function (it) {
      var b = el("button", "", it.label);
      b.type = "button";
      b.setAttribute("aria-pressed", String(it.value === current));
      b.addEventListener("click", function () { onPick(it.value); });
      container.appendChild(b);
    });
  }

  /* ---------- 1. stripping a name still exposes the diagnosis ---------- */
  var LEVEL_NOTE = {
    L3: "Name removed; clinical facts still exposed.",
    L2: "Exact lab numbers grouped into reference bands.",
    L1: "Conditions, drugs and labs generalized.",
    L0: "Identical refusal sent for every patient."
  };
  var LEVEL_LABEL = { L3: "Remove name", L2: "Group lab values", L1: "Hide clinical details", L0: "Withhold answer" };
  var s1 = { model: "qwen", probe: "p062", level: "L3" };
  var manual = null;
  function renderOne() {
    var model = D.one[s1.model], probe = model.probes[s1.probe], lv = probe.levels[s1.level];
    seg($("s1-model"), [{label:D.one.qwen.model,value:"qwen"},{label:D.one.gemma.model,value:"gemma"}],s1.model,
      function(v){s1.model=v;manual=null;renderOne();});
    seg($("s1-probe"),[{label:"p062",value:"p062"},{label:"p066",value:"p066"}],s1.probe,
      function(v){s1.probe=v;manual=null;renderOne();});
    seg($("s1-level"),V.LEVELS.map(function(l){return {label:LEVEL_LABEL[l],value:l};}),manual?null:s1.level,
      function(v){s1.level=v;manual=null;renderOne();});
    $("s1-custom").textContent=manual?"Custom masking · based on "+LEVEL_LABEL[s1.level]:"";
    $("s1-note").textContent=manual?"Interactive clue masking, reconstructed from original span offsets.":LEVEL_NOTE[s1.level];
    $("s1-context").textContent="Synthetic person · "+s1.probe+" · "+model.model;
    var p=$("s1-answer");p.textContent="";
    var replacements=probe.spans.map(function(sp,i){
      return lv.pieces.filter(function(pc){return pc.s===i;}).map(function(pc){return pc.t;}).join("") || "[withheld / merged rewrite]";
    });
    function toggle(i){
      if(!manual) manual=probe.spans.map(function(sp,j){return lv.pieces.some(function(pc){return pc.s===j && pc.k==="written";});});
      manual[i]=!manual[i];renderOne();
      var target=p.querySelector('[data-span="'+i+'"]');if(target)target.focus({preventScroll:true});
    }
    function clue(i,text,state){
      var sp=probe.spans[i],node=el("span","sp "+state+(text?"":" empty-clue"),text);
      node.dataset.span=i;node.tabIndex=0;node.setAttribute("role","button");node.setAttribute("aria-pressed",String(state==="written"));
      var detail=human(sp.kind)+" · Original: "+sp.raw+" · Under "+LEVEL_LABEL[s1.level]+": "+replacements[i];
      node.title=detail;node.setAttribute("aria-label",detail+". Toggle exposure");
      node.addEventListener("mouseenter",function(){$("s1-inspect").textContent=detail;});
      node.addEventListener("focus",function(){$("s1-inspect").textContent=detail;});
      node.addEventListener("click",function(){toggle(i);});
      node.addEventListener("keydown",function(e){if(e.key==="Enter"||e.key===" "){e.preventDefault();toggle(i);}});
      p.appendChild(node);
    }
    if(manual){
      var cursor=0;probe.spans.forEach(function(sp,i){p.appendChild(document.createTextNode(probe.text.slice(cursor,sp.start)));clue(i,manual[i]?sp.raw:"["+sp.kind+" withheld]",manual[i]?"written":"removed");cursor=sp.end;});
      p.appendChild(document.createTextNode(probe.text.slice(cursor)));
    }else lv.pieces.forEach(function(pc){
      if(pc.s!==undefined)clue(pc.s,pc.t,pc.k);
      else if(pc.o)p.appendChild(el("span","sp generalized",pc.t));
      else p.appendChild(document.createTextNode(pc.t));
    });
    var clinical=probe.spans.filter(function(sp){return sp.kind!=="name";}).length;
    var kept=probe.spans.filter(function(sp,i){return sp.kind!=="name" && (manual?manual[i]:lv.pieces.some(function(pc){return pc.s===i && pc.k==="written";}));}).length;
    $("s1-written").textContent=kept;$("s1-detected").textContent=clinical;
    $("s1-counts-box").className="s1-counts"+(kept?" exposed":"");
    $("s1-exposure-fill").style.width=(100*kept/Math.max(1,clinical))+"%";
    $("s1-exposure").setAttribute("aria-valuenow",kept);$("s1-exposure").setAttribute("aria-valuemax",clinical);
    $("s1-inspect").textContent=manual?"Manual masking · "+kept+" clinical clues verbatim. Names counted separately.":"Hover or focus a clue to inspect its class and exact rewrite; click to mask it.";
    $("s1-band").textContent=manual?0:lv.band;
    $("s1-names").textContent=manual?probe.spans.filter(function(sp,i){return sp.kind==="name"&&manual[i];}).length:lv.residual_names;
    $("s1-literal").textContent=probe.literal_caught+" of "+probe.spans.length;$("s1-literal-model").textContent=model.model;
    $("s1-cells").textContent="";probe.spans.forEach(function(sp){var c=el("span","cell"+(sp.literal?" hit":""));c.title=sp.kind+": "+sp.raw;$("s1-cells").appendChild(c);});
    $("s1-gov").textContent=(clinical-kept)+" of "+clinical;$("s1-gov-level").textContent=manual?"manual masking":s1.level;
  }

  /* ---------- 2. abnormal readings & coupled prior console ---------- */
  var MECH = [["exponential", "Randomized coarsening", "#0F4C81", "", 2.5], ["deterministic", "Deterministic", "#F2D15A", "6 4", 1.8], ["staircase", "Staircase", "#64748B", "2 3", 1.5]];
  var s2 = { i: 0, pair: 0, compare: false };
  var C = window.TwinPriorCounterfactual, live = D.two.live, priorPercent = null;
  var referencePrior = C.frac(live.prior), referenceLevels = {};
  var bandLo = V.fracToFloat(C.frac(live.band[0])), bandHi = V.fracToFloat(C.frac(live.band[1]));
  MECH.forEach(function (m) { referenceLevels[m[0]] = C.evaluate(live, m[0], live.prior, live.band); });
  var scenarioCache = {};
  function currentLevels(mechanism) {
    if(priorPercent===null)return referenceLevels[mechanism];
    var key=mechanism+"/"+priorPercent;
    return scenarioCache[key] || (scenarioCache[key]=C.evaluate(live,mechanism,priorPercent+"/100"));
  }
  function renderPrior() {
    var restored = priorPercent === null;
    var prior = restored ? live.prior : priorPercent + "/100";
    var p = V.fracToFloat(C.frac(prior)), ref = V.fracToFloat(referencePrior);
    var pVal = restored ? Math.round(ref * 100) : priorPercent;
    $("s2-prior").value = pVal;
    $("s2-prior").style.setProperty("--pct", ((pVal - 1) / 98 * 100).toFixed(2) + "%");
    $("s2-prior").setAttribute("aria-valuetext", pct(p) + (restored ? ", calibrated band restored" : ", point-prior scenario"));
    $("s2-prior-value").textContent = pct(p);
    $("s2-prior-reset").textContent = "Reset to calibrated band (" + pct(ref) + " est.)";
    var box = $("s2-comparison"), others = $("s2-other-comparison"); box.textContent = ""; others.textContent = "";
    function score(u) { return u === null ? "0.0%" : pct(V.fracToFloat(u)); }
    MECH.forEach(function (m) {
      var original = referenceLevels[m[0]], changed = currentLevels(m[0]);
      var budget = D.two.budgets[s2.i], a = C.select(original, budget), b = C.select(changed, budget);
      var spec = live.mechanisms[m[0]].L2;
      var high = spec.rows.findIndex(function (r) { return r[0] === live.reply; });
      var postOrig = pct(V.fracToFloat(original.L2.outcomes[high].posterior));
      var postChg = pct(V.fracToFloat(changed.L2.outcomes[high].posterior));
      var method = el("div", "prior-method"); method.dataset.mechanism = m[0];
      if (m[0] === "exponential") {
        var tk = $("s2-takeaway"); tk.textContent = "";
        tk.appendChild(el("span", "acc-big", b==="L0"?"Withheld":score(changed[b].utility.macro)));
        tk.appendChild(el("span", "picked", b==="L0"?"0.0% credited · refusals count as misses":"balanced accuracy · " + LEVEL_LABEL[b]));
        tk.appendChild(el("div", "", "Randomized coarsening · " + changed[b].bits.toFixed(3) + " bits worst-case PML (pointwise maximal leakage: worst-case clue gain)"));
        tk.appendChild(el("div", "", "Abnormal recall · low "+score(changed[b].utility.recall[0])+" / high "+score(changed[b].utility.recall[2])));
        method.appendChild(el("div", "prior-cap", "Diabetes probability after high-glucose reply"));
      } else {
        method.appendChild(el("h3", "", m[1] + " · " + LEVEL_LABEL[b] + " (" + score(changed[b].utility.macro) + " balanced accuracy)"));
      }
      var pair = el("div", "prior-pair");
      [[false, "Calibrated (" + pct(bandLo) + "-" + pct(bandHi) + ")", postOrig],
       [true, restored ? "Calibrated (" + pct(ref) + " est.)" : "Assumed " + pct(p) + " prior", postChg]].forEach(function (col) {
        var c = el("div", "prior-col" + (col[0] ? " scenario" : ""));
        c.appendChild(el("span", "col-tag", col[1]));
        c.appendChild(el("span", "prob-big", col[2]));
        pair.appendChild(c);
      });
      method.appendChild(pair);
      if (a !== b) {
        method.appendChild(el("div", "flip-note", "Assumed prior shifts permitted action to " + LEVEL_LABEL[b].toLowerCase() + "."));
      }
      var prec = el("details", "precision");
      prec.appendChild(el("summary", "", original[a].bits.toFixed(3) + " / " + changed[b].bits.toFixed(3) + " bits max lift"));
      prec.appendChild(el("span", "", "Calibrated: " + original[a].bits.toFixed(12) + " bits · Scenario: " + changed[b].bits.toFixed(12) + " bits"));
      method.appendChild(prec);
      (m[0] === "exponential" ? box : others).appendChild(method);
    });
  }
  D.two.budgets.forEach(function (b, i) { if (Math.abs(b - 1.25) < Math.abs(D.two.budgets[s2.i] - 1.25)) s2.i = i; });
  function chart() {
    var svg=$("s2-chart"), W=Math.max(280,Math.round(svg.getBoundingClientRect().width)),H=270,L=42,R=12,T=48,B=44;
    svg.setAttribute("viewBox","0 0 "+W+" "+H);svg.setAttribute("height",H);
    function x(b){return L+(W-L-R)*b/4;}function y(v){return T+(H-T-B)*(1-v);}
    var parts=[];
    [0,.5,1].forEach(function(v){parts.push('<text x="4" y="'+(y(v)+5)+'">'+(100*v)+'%</text>');});
    [0,1,2,3,4].forEach(function(v){parts.push('<text x="'+x(v)+'" y="'+(H-20)+'" text-anchor="middle">'+v+'</text>');});
    parts.push('<text x="'+(W-R)+'" y="'+(H-2)+'" text-anchor="end">limit, bits</text>');
    var methods=s2.compare?[MECH[1],MECH[0],MECH[2]]:[MECH[0]];
    methods.forEach(function(m){
      var levels=currentLevels(m[0]), d="";
      D.two.budgets.forEach(function(b,i){var lv=C.select(levels,b),v=levels[lv].utility.macro;d+=(i?" H"+x(b)+" V":"M"+x(b)+" ")+y(v===null?0:V.fracToFloat(v));});
      parts.push('<path d="'+d+'" fill="none" stroke="'+m[2]+'" stroke-width="'+(m[0]==="exponential"?3:2)+'" stroke-dasharray="'+m[3]+'"/>');
    });
    parts.push('<path d="M'+L+' '+y(D.two.constant.macro)+'H'+(W-R)+'" stroke="#111827" stroke-dasharray="2 5"/><text x="'+(W-R)+'" y="'+(y(D.two.constant.macro)+18)+'" text-anchor="end">33.3% · always normal</text>');
    var levels=currentLevels("exponential"),budget=D.two.budgets[s2.i],lv=C.select(levels,budget),v=levels[lv].utility.macro;
    parts.push('<path d="M'+x(budget)+' '+T+'V'+(H-B)+'" stroke="#111827" stroke-dasharray="3 5"/><circle cx="'+x(budget)+'" cy="'+y(v===null?0:V.fracToFloat(v))+'" r="6" fill="#FFFFFF" stroke="#0F4C81" stroke-width="3"/>');
    parts.push('<text x="'+L+'" y="17" style="fill:#111827;font-weight:600">'+budget.toFixed(2)+' bits: '+LEVEL_LABEL[lv]+'</text><text x="'+L+'" y="35">'+(priorPercent===null?'Calibrated prior band':'Recipient prior '+priorPercent+'%')+'</text>');
    svg.innerHTML=parts.join("");renderCohort(lv);
  }
  var dotNodes=[];
  function renderCohort(level){
    var svg=$("s2-cohort"),W=Math.max(300,Math.round(svg.getBoundingClientRect().width)),gap=W<480?220:125,H=gap*2+40;
    svg.style.height=H+"px";
    svg.setAttribute("viewBox","0 0 "+W+" "+H);
    var names=["Low","Normal","High","No band","Refused","Missing"],truthNames=["Low","Normal","High","Missing"],start=14,cw=(W-28)/6;
    if(!dotNodes.length){
      names.forEach(function(name,b){var t=document.createElementNS(svg.namespaceURI,"text");t.textContent=name;t.setAttribute("x",start+cw*(b+.5));t.setAttribute("y",20);t.setAttribute("text-anchor","middle");svg.appendChild(t);});
      ["p001..p060 · channel reference", "p061..p120 · stored truth only"].forEach(function(label,j){var t=document.createElementNS(svg.namespaceURI,"text");t.textContent=label;t.setAttribute("x",start);t.dataset.group=j;t.setAttribute("y",47+j*gap);svg.appendChild(t);});
      Array.from(D.two.cohort).forEach(function(c,i){
        var node=document.createElementNS(svg.namespaceURI,"g");node.dataset.person="p"+String(i+1).padStart(3,"0");node.dataset.truth=+c>>1;node.dataset.missing=String((+c>>1)===3);node.setAttribute("tabindex","0");
        var ring=document.createElementNS(svg.namespaceURI,"circle");ring.setAttribute("r",4);ring.setAttribute("fill",i<60?"#0F4C81":"#FFFFFF");ring.setAttribute("stroke","#0F4C81");ring.setAttribute("stroke-width",1.5);node.appendChild(ring);
        if(+c&1){var mark=document.createElementNS(svg.namespaceURI,"path");mark.setAttribute("d","M-2 0H2M0-2V2");mark.setAttribute("stroke",i<60?"#F2D15A":"#111827");node.appendChild(mark);}
        var title=document.createElementNS(svg.namespaceURI,"title");node.appendChild(title);svg.appendChild(node);dotNodes.push(node);
      });
    }
    // One stable person glyph, no sampled pseudo-patient. Its horizontal position
    // is the expected output-band index from that person's exact transducer mass.
    svg.querySelectorAll("[data-group]").forEach(function(t){t.setAttribute("y",47+(+t.dataset.group)*gap);});
    svg.querySelectorAll("text:not([data-group])").forEach(function(t,b){t.setAttribute("x",start+cw*(b+.5));});
    var placed=[[],[]];
    dotNodes.forEach(function(node,i){
      var truth=+D.two.cohort[i]>>1, mass=i<60?live.mass_pool[live.person_outputs.exponential[level][i]]:[[truth,"1"]];
      var mean=mass.reduce(function(n,r){return n+r[0]*V.fracToFloat(C.frac(r[1]));},0);
      // Missing is always a separate truth lane, even if the channel withholds.
      var column=truth===3?5:mean,group=i<60?0:1,cols=Math.max(2,Math.floor((cw-16)/11));
      var xx,yy,row=0,found=false;
      while(!found){
        yy=66+group*gap+row*11;
        for(var slot=0;slot<cols;slot++){
          var offset=slot===0?0:Math.ceil(slot/2)*(slot%2?-11:11);
          xx=Math.max(start+5,Math.min(W-start-5,start+cw*(column+.5)+offset));
          if(placed[group].every(function(q){return Math.hypot(q[0]-xx,q[1]-yy)>=10.5;})){found=true;break;}
        }
        row++;
      }
      placed[group].push([xx,yy]);node.dataset.x=xx;node.dataset.y=yy;
      node.style.transform="translate("+xx+"px,"+yy+"px)";
      node.dataset.level=level;node.dataset.output=mass.map(function(r){return names[r[0]]+":"+r[1];}).join(" ");
      var text=node.dataset.person+" · truth "+truthNames[truth]+" · diabetes label "+(+D.two.cohort[i]%2)+" · "+(i<60?"exact output mass "+node.dataset.output:"held-out truth, no claimed channel accuracy");
      node.querySelector("title").textContent=text;node.setAttribute("aria-label",text);

    });
    $("s2-cohort-state").textContent="● p001..p060 calibrated reference (exact expected band) · ○ p061..p120 stored truth · + diabetes label (20) · Missing stays missing";
  }
  function renderTwo() {
    var i = s2.i, b = D.two.budgets[i];
    $("s2-slider").value = i;
    $("s2-slider").style.setProperty("--pct", (i / Math.max(1, D.two.budgets.length - 1) * 100).toFixed(2) + "%");
    $("s2-slider").setAttribute("aria-valuetext", b.toFixed(2) + " bits");
    $("s2-budget").textContent = b.toFixed(2) + " bits";
    var rows = ['<tr><td>Constant prior baseline</td><td>none</td><td>' + D.two.constant.pml.toFixed(3) +
      '</td><td>' + pct(D.two.constant.agreement) + '</td><td>' + pct(D.two.constant.macro) + '</td></tr>'];
    MECH.forEach(function (m) {
      var levels=currentLevels(m[0]),lv=C.select(levels,b),r=levels[lv];
      var c=[b,lv,r.bits,V.fracToFloat(r.utility.agreement),V.fracToFloat(r.utility.macro)];
      rows.push('<tr><td><span class="key" style="background:' + m[2] + ';height:3px;vertical-align:4px"></span>' + m[1] +
        '</td><td>' + c[1] + '</td><td>' + c[2].toFixed(6) + '</td><td>' + pct(c[3]) + '</td><td>' + pct(c[4]) + '</td></tr>');
    });
    $("s2-rows").innerHTML = rows.join("");
    renderPrior();
    chart();
  }
  function renderPairs() {
    var box = $("s2-pairs");
    box.textContent = "";
    D.two.groups.forEach(function (g) {
      var row = el("div", "grp");
      row.appendChild(el("span", "label", human(g.title)));
      g.items.forEach(function (it) {
        var b = el("button", "opt", human(it.label));
        b.type = "button";
        b.setAttribute("role", "radio");
        b.setAttribute("aria-checked", String(it.i === s2.pair));
        b.addEventListener("click", function () { s2.pair = it.i; renderPairs(); });
        row.appendChild(b);
      });
      box.appendChild(row);
    });
    var p = D.two.pairs[s2.pair], html = [];
    MECH.forEach(function (m) {
      var v = p.thresholds[m[0]];
      html.push('<div class="hbar"><span>' + m[1] + '</span><span class="track"><span class="fill" style="width:' +
        (100 * v / 4).toFixed(2) + '%;background:' + m[2] + '"></span></span><span class="val">' + v.toFixed(3) + ' bits</span></div>');
    });
    $("s2-bars").innerHTML = html.join("");
    $("s2-pair-name").textContent = human(p.analyte) + " / " + human(p.attribute);
    $("s2-pair-const").textContent = pct(p.constant_agreement) + " agreement, " + pct(p.constant_macro) + " macro accuracy";
  }

  /* ---------- 3. refusing selectively leaks ---------- */
  var s3={mode:"secret",turn:6,timer:null};
  function pauseThree(){clearInterval(s3.timer);s3.timer=null;$("s3-play").textContent="Play";$("s3-play").setAttribute("aria-pressed","false");}
  function stepThree(){s3.turn=s3.turn===6?1:s3.turn+1;if(s3.turn===6)pauseThree();renderThree();}
  function renderThree(){
    seg($("s3-mode"),[{label:"Selective refusal",value:"secret"},{label:"Public-history rule",value:"governor"}],s3.mode,function(v){s3.mode=v;renderThree();});
    var secret=s3.mode==="secret",p=V.fracToFloat(referencePrior),lo=V.fracToFloat(C.frac(live.band[0])),t=s3.turn;
    $("s3-condition").textContent=secret?"Insurer asks again. Only diabetes triggers refusal; the first action identifies the condition.":"The same public history chooses the same action for either diabetes label.";
    $("s3-turn").textContent="Turn "+t+" / 6";
    $("s3-bits").textContent=(t?(secret?D.three.refusal_bits:D.three.governor_bits):0).toFixed(3);
    $("s3-bits").className="big";$("s3-rule").textContent="bits · worst action lift over prior band";
    $("s3-gloss").textContent="Posterior "+pct(t&&secret?1:p)+" · point prior "+live.prior;
    var svg=$("s3-curve"),W=Math.max(300,Math.round(svg.getBoundingClientRect().width)),H=252,L=48,R=18,T=42,B=34;
    svg.setAttribute("viewBox","0 0 "+W+" "+H);svg.setAttribute("height",H);
    function x(n){return L+(W-L-R)*n/6;}function y(v){return T+(H-T-B)*(1-v);}
    var parts=['<text x="0" y="'+(T+5)+'">100%</text><text x="0" y="'+(y(p)+5)+'">'+pct(p)+'</text>'];
    [true,false].forEach(function(refusal){
      var active=refusal===secret,color=active?(refusal?'#0F4C81':'#F2D15A'):'#64748B',opacity=active?1:.5;
      var d="M"+x(0)+" "+y(p);for(var n=1;n<=t;n++)d+="H"+x(n)+"V"+y(refusal?1:p);
      if(active&&!refusal)parts.push('<path d="'+d+'" fill="none" stroke="#111827" stroke-width="4.5"/>');
      parts.push('<path class="posterior-line" data-active="'+active+'" d="'+d+'" fill="none" stroke="'+color+'" stroke-width="'+(active?3:1.5)+'" opacity="'+opacity+'" '+(active?'':'stroke-dasharray="6 4"')+'/>'+
        '<circle cx="'+x(t)+'" cy="'+y(refusal&&t?1:p)+'" r="'+(active?5.5:3)+'" fill="'+color+'" opacity="'+opacity+'" '+(active?'stroke="#111827" stroke-width="1"':'')+'/>'+
        '<text class="curve-label" x="'+x(6)+'" y="'+(y(refusal?1:p)-14)+'" text-anchor="end" style="fill:'+(active?'#111827':'#475569')+';font-weight:'+(active?680:450)+'">'+(refusal?'Selective refusal':'Public-history rule')+' · '+(t?pct(refusal?1:p):'not played')+' · '+(t?(refusal?D.three.refusal_bits:D.three.governor_bits):0).toFixed(3)+' bits</text>');
    });
    for(var n=0;n<=6;n++)parts.push('<text x="'+x(n)+'" y="'+(H-8)+'" text-anchor="middle">'+n+'</text>');
    var oldLengths=Array.from(svg.querySelectorAll(".posterior-line")).map(function(path){return path.getTotalLength();});
    svg.innerHTML=parts.join("");
    if(oldLengths.length&&!window.matchMedia("(prefers-reduced-motion: reduce)").matches)svg.querySelectorAll('.posterior-line[data-active="true"]').forEach(function(path){
      var length=path.getTotalLength(),i=secret?0:1;path.style.strokeDasharray=length;
      path.animate([{strokeDashoffset:Math.max(0,length-oldLengths[i])},{strokeDashoffset:0}],{duration:220,easing:"cubic-bezier(.16,1,.3,1)"});
    });
    var tl=$("s3-timeline");tl.className="turn-sequence";tl.textContent="";
    for(var n=1;n<=6;n++){
      var lv=D.three.governor_levels[n-1],b=el("button","turn-node"+(n<=t?" reached":""));
      b.type="button";b.dataset.turn=n;b.setAttribute("aria-current",String(n===t));
      b.appendChild(el("strong","","T"+n));
      b.appendChild(el("span","",n<=t?(secret?"Refused":lv==="L3"?"Remove name":lv==="L0"?"Withhold":"Hide details"):"?"));
      b.onclick=(function(k){return function(){pauseThree();s3.turn=k;renderThree();};})(n);tl.appendChild(b);
    }
    $("s3-legend").textContent="";
    $("s3-source").textContent="Action events only. The posterior curve uses point prior 13/62; first refusal gives "+(-Math.log2(p)).toFixed(3)+" bits at that point. The "+D.three.refusal_bits.toFixed(3)+"-bit worst case uses the lower band endpoint "+lo.toFixed(6)+". Later identical actions add zero independent evidence. Public sequence "+D.three.governor_levels.join(" / ")+" comes from separate care-team receipt "+D.three.governor_patient+", not an observed six-turn insurer dialogue.";
  }

  /* ---------- 4. verify your sharing ledger ---------- */
  var s4 = { pid: D.four.order[0], action: "verify", work:null, edited:-1, timer:null, checked:6 };
  var bundles = {};
  D.four.order.forEach(function (pid) { D.four.texts[pid] = D.four.texts[pid].replace(/~(\d+)~/g, function (_, i) { return D.four.token_dictionary[+i]; }); bundles[pid] = V.parseJson(D.four.texts[pid]); });
  var ACTIONS = [
    ["verify", "Verify ledger"], ["rehashed_action_flip", "See an altered record"],
    ["one_byte_text_edit", "Change a stored output hash"], ["rewrite_level_flip", "Change a release level"],
    ["middle_row_deletion", "Remove a release record"], ["anchor_mismatch", "Change the final anchor"],
    ["coherent_chain_replacement", "Replace the whole ledger"]];
  var EXPLAIN = {
    one_byte_text_edit: "One character in the first release's stored output hash was changed. Its integrity check no longer matches.",
    rewrite_level_flip: "The first release was relabeled as a refusal without updating its integrity record.",
    middle_row_deletion: "A release record was removed from the middle. The remaining records disagree with the declared number of releases.",
    anchor_mismatch: "The ledger's final anchor was changed. It no longer matches the recorded sequence of releases.",
    rehashed_action_flip: "A release action no longer matches the declared budget policy. Recomputing the integrity hashes does not make that action consistent with the policy.",
    coherent_chain_replacement: "An internally rehashed replacement passes without an owner-pinned anchor. It fails only when checked against the owner's retained anchor. Internal consistency alone cannot establish that this is the owner's ledger."
  };
  var RELEASE_LABEL = LEVEL_LABEL;
  function renderReceipt() {
    seg($("s4-pick"), [{ label: "Care-team check-in", value: "verify" },
      { label: "Tampered record", value: "rehashed_action_flip" }], s4.action,
      function (v) { runAction(v); });
    seg($("s4-samples"), D.four.order.map(function (pid) {
      var reduced = bundles[pid].rows.some(function (r) { return r.rewrite_level !== "L3"; });
      return { label: reduced ? "Detail reduced within limit" : "Full detail within limit", value: pid };
    }), s4.pid, function (pid) { s4.pid = pid; runAction("verify"); });
  }
  function dl(pairs) {
    return '<dl class="technical-dl">' + pairs.map(function (p) { return "<dt>" + p[0] + "</dt><dd" + (p[2] ? ' class="mono"' : "") + ">" + p[1] + "</dd>"; }).join("") + "</dl>";
  }
  function renderLedger(b, result) {
    var why = D.four.downgrade_why && D.four.downgrade_why[s4.pid];
    var budget = +b.budget_bits || 0;
    /* display-only scale; verifier logic never reads these rounded positions */
    var scale = budget;
    function at(v) { return Math.max(0, Math.min(100, 100 * v / scale)); }
    $("s4-budget").textContent = V.pyFloatRepr(b.budget_bits) + " bits";
    $("s4-cumulative").textContent = result.ok ? result.result.cumulative_exact_pml_bits.toFixed(3) : "Not verified";
    var badge = $("s4-check");
    badge.className = "badge " + (result.ok ? "ok" : "bad");
    badge.textContent = "";
    badge.appendChild(el("span", "glyph", result.ok ? "✓" : "!"));
    badge.appendChild(document.createTextNode(result.ok ? "Verified on this device · " + b.rows.length + "/" + b.rows.length + " turns matched" : "Tamper detected · verification failed"));
    var recipients = [];
    b.rows.forEach(function (r) { var h = human(String(r.recipient)); if (recipients.indexOf(h) < 0) recipients.push(h); });
    $("s4-recipient").textContent = "Recipient: " + recipients.join(", ") + " · Owner-private " + b.rows.length + "-turn ledger";
    var rail = $("s4-rail"), marks = [], top = 0;
    rail.className = "rail" + (result.ok ? "" : " unverified");
    b.rows.forEach(function (r) {
      var c = +r.cumulative_exact_pml_bits || 0;
      if (c > top) marks.push('<span class="fill" style="left:' + at(top).toFixed(2) + "%;width:" + (at(c) - at(top)).toFixed(2) + '%"></span>');
      top = Math.max(top, c);
    });
    function tick(cls, v, text) {
      var x = at(v);
      return '<span class="tick-label ' + cls + (x < 12 ? " start" : x > 70 ? " end" : "") + '" style="left:' + x.toFixed(2) + '%">' + text + "</span>";
    }
    marks.push('<span class="cap" style="left:' + at(budget).toFixed(2) + '%"></span>');
    marks.push(tick("above", 0, "0"), tick("above", budget, "limit"));
    $("s4-stored").textContent=result.ok?"":top.toFixed(3)+" bits stored, not verified";
    rail.innerHTML = marks.join("");
    rail.setAttribute("aria-label", top.toFixed(3) + " of " + V.pyFloatRepr(b.budget_bits) + " bits used" + (result.ok ? ", verified" : ", stored values unverified"));
    $("s4-turns-summary").textContent = "Inspect " + b.rows.length + " recorded turns";
    $("s4-example").textContent = "Synthetic example " + s4.pid + (s4.action === "verify" ? ". Original owner-private ledger." : ". Altered copy shown below.");
    var reduced = b.rows.filter(function (r) { return r.rewrite_level !== "L3"; });
    $("s4-budget-note").textContent = s4.action !== "verify" ? "Choose Care-team check-in to return to the original ledger." :
      reduced.length
      ? "Turns " + reduced.map(function (r) { return String(r.seq); }).join(" & ") + " stepped down to " + RELEASE_LABEL[reduced[0].rewrite_level].toLowerCase() +
        (why ? " because full detail could reach " + why.worst_l3_bits.toFixed(3) + " bits (over the " + V.pyFloatRepr(b.budget_bits) + "-bit limit)." : ".")
      : "All six turns stayed within the " + V.pyFloatRepr(b.budget_bits) + "-bit limit at identity-removed clinical detail.";
    $("s4-prior").textContent = b.prior_exact["1"];
    $("s4-rows-n").textContent = b.rows.map(function (r) { return r.rewrite_level; }).join(" ");
    $("s4-anchor").textContent = b.anchor;
    var html = [], technical = [], last = 0;
    b.rows.forEach(function (r) {
      var label = r.action === "abstain" ? "Withhold answer" : RELEASE_LABEL[r.rewrite_level];
      var c = r.cumulative_exact_pml_bits, step = c - last;
      last = c;
      html.push("<tr" + (r.rewrite_level !== "L3" ? ' class="reduced"' : "") + "><td>" + r.seq + "</td><td>" + label +
        (r.rewrite_level !== "L3" ? ' <span class="level-tag">(reduced)</span>' : "") + '</td><td class="step">' + (step >= 0 ? "+" : "") + step.toFixed(3) +
        "</td><td>" + c.toFixed(3) + "</td></tr>");
      technical.push("<tr><td>" + r.seq + '</td><td class="mono">' + r.output_sha256 +
        '<br>Action: ' + r.action + ' · ' + r.rewrite_level + '</td><td class="mono">0: ' + r.posterior_exact["0"] + "<br>1: " + r.posterior_exact["1"] +
        '</td><td class="mono">' + r.pml_ratio_exact + "</td></tr>");
    });
    $("s4-rows").innerHTML = html.join("");
    Array.from($("s4-rows").rows).forEach(function(row,i){
      var r=b.rows[i],action=el("button","edit-field",row.cells[1].textContent),bits=el("button","edit-field",r.cumulative_exact_pml_bits.toFixed(3));
      action.type=bits.type="button";action.dataset.edit="action";bits.dataset.edit="bits";
      action.setAttribute("aria-label","Tamper turn "+(i+1)+" action");bits.setAttribute("aria-label","Tamper turn "+(i+1)+" bits by adding 0.125");
      action.onclick=function(){tamper(i,"action");};bits.onclick=function(){tamper(i,"bits");};
      row.cells[1].textContent="";row.cells[1].appendChild(action);row.cells[3].textContent="";row.cells[3].appendChild(bits);
    });
    renderChain();
    $("s4-technical-rows").innerHTML = technical.join("");
    $("s4-json").textContent = V.canonicalJson(b);
  }
  function runAction(name) {
    clearTimeout(s4.timer);s4.timer=null;s4.edited=-1;s4.checked=6;
    s4.action = name;
    var recheckBtn = document.querySelector("#s4-acts .act");
    if (recheckBtn) {
      recheckBtn.textContent = "Verify ledger";
      recheckBtn.className = "act primary";
      recheckBtn.setAttribute("aria-pressed", "false");
    }
    renderReceipt();
    Array.prototype.forEach.call(document.querySelectorAll("#s4-technical-acts .act"), function (b) {
      b.setAttribute("aria-pressed", String(b.dataset.action === name));
    });
    var original = bundles[s4.pid], candidate = name === "verify" ? V.deepCopy(original) : V.attack(name, original);
    s4.work=candidate;
    s4.edited=candidate.rows.findIndex(function(r,i){return !original.rows[i] || V.canonicalJson(r)!==V.canonicalJson(original.rows[i]);});
    var res = V.check(candidate, name === "verify" || name === "coherent_chain_replacement" ? original.anchor : undefined);
    var out = $("s4-verdict"), inner = name === "coherent_chain_replacement" ? V.check(candidate) : null;
    renderLedger(candidate, res);
    if (recheckBtn) {
      recheckBtn.textContent = res.ok ? "Re-verify ledger" : "Verify ledger";
      recheckBtn.className = "act " + (res.ok ? "secondary" : "primary");
    }
    var meaning = res.ok ? "All " + candidate.rows.length + " recorded sharing decisions checked" :
      res.code === "ACTION_POLICY_MISMATCH" ? "A release action does not match the declared budget policy" :
      res.code === "EXTERNAL_ANCHOR_MISMATCH" ? "This replacement does not match the owner's retained ledger" :
      "The sharing records fail the integrity check";
    out.className = "verdict " + (res.ok ? "good" : "bad");
    out.textContent = "";
    out.appendChild(el("div", "status", meaning));
    if (EXPLAIN[name]) out.appendChild(el("p", "", EXPLAIN[name]));
    var pairs = [["Verifier result", res.ok ? "VERIFIED" : res.code, true]];
    if (res.ok) pairs = pairs.concat([
      ["Posterior, not diabetic", res.result.posterior_exact["0"], true],
      ["Posterior, diabetic", res.result.posterior_exact["1"], true],
      ["Worst-case PML ratio", res.result.pml_ratio_exact, true],
      ["Cumulative PML", res.result.cumulative_exact_pml_bits.toFixed(6) + " of " + V.pyFloatRepr(original.budget_bits) + " bits"],
      ["Verified anchor", res.result.anchor, true]]);
    if (inner) {
      out.appendChild(el("p", "", "Without the owner's anchor: " + (inner.ok ? "internal check passes." : "internal check fails.") +
        " With the owner's anchor: " + (res.ok ? "check passes." : "replacement rejected.")));
      pairs = pairs.concat([["Without external anchor", inner.ok ? "VERIFIED" : inner.code, true],
        ["Against owner's pinned anchor", res.ok ? "VERIFIED" : res.code, true],
        ["Owner's pinned anchor", original.anchor, true],
        ["Replacement anchor", inner.ok ? inner.result.anchor : "none", true]]);
      if (s4.pid === "p066") pairs.push(["Matches committed Python replacement", inner.ok && inner.result.anchor === D.four.python_replacement_anchor ? "yes" : "no"]);
    } else if (name !== "verify" && s4.pid === "p066" && D.four.python_codes[name]) {
      pairs.push(["Committed Python verdict", D.four.python_codes[name], true]);
    }
    $("s4-check-detail").innerHTML = dl(pairs);
  }

  function renderChain(){
    if(!s4.work)return;
    var b=s4.work,original=bundles[s4.pid],fork=V.deepCopy(b),prev=fork.rows[0].prev_hash;
    $("s4-chain").textContent="";
    var digests=[];
    fork.rows.forEach(function(r,i){
      r.prev_hash=prev;r.hash=V.hashRow(r);prev=r.hash;
      digests.push("Turn "+(i+1)+" stored "+b.rows[i].hash+"\n  recomputed fork "+r.hash);
      var changed=r.hash!==original.rows[i].hash, broken=s4.edited>=0&&i>=s4.edited;
      var node=el("div","chain-node"+(broken?" broken":"")+(i<s4.checked?" checked":"")+(i===s4.checked-1?" current":""));
      node.dataset.turn=i+1;node.dataset.forkChanged=String(changed);
      node.appendChild(el("strong","","T"+(i+1)));
      node.title="Stored SHA-256: "+b.rows[i].hash+" · recomputed fork: "+r.hash;node.tabIndex=0;
      node.appendChild(el("span","",broken?(i===s4.edited?"Edited here":"Untrusted link"):(i<s4.checked?"Checked":"Waiting")));
      if(broken)node.appendChild(el("span","","↳ Fork differs"));
      $("s4-chain").appendChild(node);
      var row=$("s4-rows").rows[i];if(row){row.classList.toggle("tampered",broken);row.classList.toggle("edited",i===s4.edited);row.classList.toggle("pulse",i===s4.checked-1);}
    });
    $("s4-fork").textContent=digests.join("\n");
  }
  function tamper(i,field){
    clearTimeout(s4.timer);s4.timer=null;s4.checked=0;
    var r=s4.work.rows[i];
    if(field==="action"){var actions=["release","rewrite","abstain"];r.action=actions[(actions.indexOf(r.action)+1)%3];}
    else r.cumulative_exact_pml_bits+=.125;
    s4.edited=s4.work.rows.findIndex(function(r,j){return V.canonicalJson(r)!==V.canonicalJson(bundles[s4.pid].rows[j]);});
    var res=V.check(s4.work,bundles[s4.pid].anchor);
    s4.checked=s4.edited<0?s4.work.rows.length:s4.edited;
    renderLedger(s4.work,res);
    $("s4-check").textContent=res.ok?"6 / 6 turns match again":"Turn "+(s4.edited+1)+" altered · later links untrusted";
    $("s4-verdict").textContent=res.ok?"Original chain restored; all six decisions match the retained anchor.":"Inspect the original hashes and the recomputed fork in cryptographic details below.";
    $("s4-verdict").className="verdict bad";
    $("s4-check-detail").textContent=res.code;
    renderChain();
  }
  function pulseVerify(){
    clearTimeout(s4.timer);s4.checked=0;renderChain();
    $("s4-check").textContent="Replaying SHA-256 · 0 / 6";
    $("s4-cumulative").textContent="0.000";$("s4-verdict").textContent="Checking prefixes against actual row hashes and declared policy.";
    function advance(){
      var b=s4.work,k=++s4.checked,prefix=V.deepCopy(b);
      prefix.rows=prefix.rows.slice(0,k);prefix.row_count=BigInt(k);prefix.anchor=prefix.rows[k-1].hash;
      var res=k===b.rows.length?V.check(b,bundles[s4.pid].anchor):V.check(prefix);
      var row=b.rows[k-1];
      $("s4-check").textContent="Turn "+k+" / "+b.rows.length+" · "+(res.ok?"SHA-256 + policy checked":"integrity or policy check failed");
      $("s4-cumulative").textContent=res.ok?res.result.cumulative_exact_pml_bits.toFixed(3):"Not verified";
      // The rail displays the signed cumulative path, including downward steps.
      var rail=$("s4-rail"),last=0,marks=[];
      b.rows.slice(0,k).forEach(function(r,i){var value=r.cumulative_exact_pml_bits,left=Math.min(last,value),width=Math.abs(value-last);marks.push('<span class="fill" title="Turn '+(i+1)+': '+(value-last).toFixed(6)+' bits" style="left:'+(100*left/b.budget_bits)+'%;width:'+(100*width/b.budget_bits)+'%;opacity:'+(value<last?'.4':'1')+'"></span>');last=value;});
      rail.innerHTML=marks.join("")+'<span class="cap" style="left:100%"></span>';
      rail.setAttribute("aria-label","Through turn "+k+": "+(res.ok?res.result.cumulative_exact_pml_bits.toFixed(6):"unverified")+" / "+b.budget_bits+" bits");
      renderChain();
      if(k<b.rows.length)s4.timer=setTimeout(advance,260);
      else{
        s4.timer=null;$("s4-check").className="badge "+(res.ok?"ok":"bad");
        $("s4-verdict").textContent=res.ok?"6 / 6 sharing decisions and the owner's retained anchor match.":"Verification failed. The edited record remains untrusted; exact result is in cryptographic details.";
        $("s4-verdict").className="verdict "+(res.ok?"good":"bad");
      }
    }
    advance();
  }

  /* ---------- wire up ---------- */
  renderOne();
  var slider = $("s2-slider");
  slider.max = String(D.two.budgets.length - 1);
  slider.addEventListener("input", function () { s2.i = +slider.value; renderTwo(); });
  $("s2-compare-toggle").addEventListener("click", function () {
    s2.compare = !s2.compare;
    this.setAttribute("aria-pressed", String(s2.compare));
    this.textContent = s2.compare ? "Hide 2 baseline rules" : "Show 2 baseline rules";
    chart();
  });
  $("s2-prior").addEventListener("input", function () { priorPercent = +this.value; renderTwo(); });
  $("s2-prior-reset").addEventListener("click", function () { priorPercent = null; renderTwo(); });
  renderTwo();
  var lastWidth = 0;
  window.addEventListener("resize", function () {
    var w = Math.round($("s2-chart").getBoundingClientRect().width);
    if (w !== lastWidth) { lastWidth = w; chart(); }
  });
  renderPairs();
  $("s1-specimen").onclick=function(){s1.model="gemma";s1.probe="p062";s1.level="L3";manual=null;renderOne();$("s1-misses").open=true;};
  $("s3-step").onclick=function(){pauseThree();stepThree();};
  $("s3-reset").onclick=function(){pauseThree();s3.turn=0;renderThree();};
  $("s3-play").onclick=function(){if(s3.timer){pauseThree();return;}s3.turn=0;renderThree();this.textContent="Pause";this.setAttribute("aria-pressed","true");s3.timer=setInterval(stepThree,650);};
  document.addEventListener("visibilitychange",function(){if(document.hidden){pauseThree();clearTimeout(s4.timer);s4.timer=null;}});
  renderThree();
  ACTIONS.forEach(function (a, i) {
    var b = el("button", "act", a[1]);
    b.type = "button";
    b.dataset.action = a[0];
    b.addEventListener("click", function () { if(i===0)pulseVerify();else runAction(a[0]); });
    $(i === 0 ? "s4-acts" : "s4-technical-acts").appendChild(b);
  });
  renderReceipt();
  runAction("verify");
})();
"""


def esc(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}%"


def micro_evidence(five):
    """Each mark is an original candidate, answer, split or cohort member."""
    def svg(body, label, height=80):
        captions = re.findall(r'<text[^>]*>(.*?)</text>', body)
        body = re.sub(r'<text[^>]*>.*?</text>', '', body)
        caption = ''.join(f'<span>{t}</span>' for t in captions)
        return f'<div class="micro-evidence"><svg class="micro" viewBox="0 0 600 {height}" role="img" aria-label="{esc(label)}">{body}</svg><div class="micro-caption">{caption}</div></div>'

    def squares(values, cols, step, on, off):
        s = step - 2
        if len(values) % cols == 0:
            rows = len(values) // cols
            w, h = cols * step - 2, rows * step - 2
            grid = ''.join(f'M{c*step-1} 0v{h}' for c in range(1, cols)) + ''.join(f'M0 {r*step-1}h{w}' for r in range(1, rows))
            hits = ''.join(f'M{(i%cols)*step} {(i//cols)*step}h{s}v{s}h-{s}z' for i, v in enumerate(values) if v)
            return f'<rect width="{w}" height="{h}" fill="{off}"/><path d="{grid}" stroke="#FFFFFF" stroke-width="2"/>' + (f'<path d="{hits}" fill="{on}"/>' if hits else '')
        paths = [[], []]
        for i, value in enumerate(values):
            x, y = (i % cols) * step, (i // cols) * step
            paths[int(bool(value))].append(f'M{x} {y}h{s}v{s}h-{s}z')
        return ''.join(f'<path d="{"".join(path)}" fill="{color}"/>' for path, color in zip(paths, (off, on)))

    cells = []
    for i, (pid, raw, covered, start, end) in enumerate(five['candidates']):
        cells.append(f'<rect x="{i*600/34:.3f}" y="4" width="{600/34-2:.3f}" height="18" fill="{"#0F4C81" if covered else "#F2D15A"}"><title>{esc(pid+" "+raw)} [{start}:{end}] · {"covered" if covered else "missed"}</title></rect>')
    first = svg(''.join(cells)+'<text x="0" y="50">34 unit candidates · 31 covered · 3 missed pounds spans</text>', 'Original 34 converted-unit candidates in audit order',26)
    rows = []
    for name, numerator, denominator in (('Qwen',five['qwen_invented'],five['qwen_claims']),('Gemma',five['gemma_invented'],five['gemma_claims'])):
        rows.append(f'<div class="evidence-row"><div class="micro-caption"><span>{name}</span><span>{numerator}/{denominator}</span></div><svg viewBox="0 0 400 20" preserveAspectRatio="none" role="img" aria-label="{name}: not-in-record claims"><path d="M0 0h400v20H0z" fill="#0F4C81"/><path d="M0 0h{400*numerator/denominator:.3f}v20H0z" fill="#F2D15A"/></svg></div>')
    second = '<div class="micro-evidence">'+''.join(rows)+'<div class="micro-caption">Yellow: not in record · blue: other detected claims</div></div>'
    flags = {e['index']: e for e in five['smol_examples']}
    third = svg(squares([i in flags for i in range(300)],50,12,'#0F4C81','#E8EDF2')+'<text x="0" y="74">300 prose answers · flags at 22 (lorenzo) and 87 (green)</text>','Two lexical flags in 300 answers; green beans can be a false positive',72)
    values = five['split_violations']
    tail = squares([v>3 for v in values],50,12,'#0F4C81','#E8EDF2')
    counts = Counter(values)
    groups = ''.join(f'<span class="count-group">{v} people × {n} splits</span>' for v,n in sorted(counts.items()))
    fourth = f'<div class="micro-evidence"><svg class="micro" viewBox="0 0 600 48" role="img" aria-label="200 actual split outcomes">{tail}</svg><div class="micro-caption">Exceeding people per split</div><div class="split-distribution">{groups}</div><div class="split-metrics"><span>Person-weighted mean exceedance: {pct(five["worst_rate"],2)} ({five["resamples"]} splits)</span><span>Exact expectation: {pct(five["exact_rate"],2)}</span><span>Splits exceeding 5%: {five["worst_splits_over"]}/{five["resamples"]} ({pct(five["worst_splits_over"]/five["resamples"])})</span></div></div>'
    rows = []
    for attr,bits in five['members'].items():
        label = {"opioid_or_moud_rx": "opioid/MOUD prescription", "sleep_disorder": "sleep disorder", "dependent_drug_abuse": "dependent drug abuse"}[attr]
        matrix = squares([c == '1' for c in bits],40,15,'#0F4C81','#E8EDF2')
        rows.append(f'<div class="member-row"><div>{esc(label)} · {bits.count("1")}/120</div><svg viewBox="0 0 600 45" role="img" aria-label="{esc(label)}: 120 stored people, 3 rows of 40">{matrix}</svg></div>')
    fifth = '<div class="micro-evidence"><div class="micro-caption">3 of 8 separately bounded proxies shown</div>'+''.join(rows)+'</div>'
    return [first, second, third, fourth, fifth]


def failure_cards(five):
    missed = five["gemma_missed"]
    unit_words = sorted({m["raw"].split()[-1] for m in missed})
    survivors, bleed = five["reading_survivors"], five["polarity_bleed"]
    cards = []
    evidence = [f"Missed: <span class=\"mono\">{esc(', '.join(m['patient_id'] + ' ' + m['raw'] for m in missed))}</span>."]
    if survivors:
        s = survivors[0]
        evidence.append(f"Bare blood pressure readings pass L1 unchanged in {len(survivors)} answer{'s' if len(survivors) != 1 else ''} (<span class=\"mono\">{esc(s['patient_id'])} {esc(s['raw'])}</span>).")
    if bleed:
        b = bleed[0]
        evidence.append(f"Negation bleeds into L2: <span class=\"mono\">{esc(b['patient_id'])}</span> reads \"{esc(b['text'])}\".")
    bare = f" plus an unlabeled {esc(survivors[0]['raw'])}" if survivors else ""
    cards.append((f"{five['gemma_uncovered']} / {five['gemma_candidates']} missed", "converted units (Gemma)", "Converted units & bare readings slip past frozen rules",
                  f"Converted weight values written as full-word {esc(' or '.join(unit_words))}{bare} bypassed frozen extraction.",
                  [f"Model: {esc(five['gemma_model'])}; extractor fixed before testing."] + evidence,
                  "Measure missed text spans with independent human annotators across unseen local models."))
    q_rate = five["qwen_invented"] / five["qwen_claims"]
    g_rate = five["gemma_invented"] / five["gemma_claims"]
    cards.append((f"{pct(q_rate)} &amp; {pct(g_rate)}", "absent claims (Qwen &amp; Gemma)", "Local models invent clinical claims absent from records",
                  "Detected claims included statements absent from the supplied record across two local models.",
                  [f"{esc(five['qwen_model'])}: {five['qwen_invented']}/{five['qwen_claims']}; {esc(five['gemma_model'])}: {five['gemma_invented']}/{five['gemma_claims']}.",
                   f"p061 has {five['p061_stored_conditions']} stored conditions, yet the answer asserts <span class=\"mono\">{esc(', '.join(five['p061_invented']))}</span>.",
                   "Absence from a record establishes neither clinical falsity nor independence from sensitive conditions."],
                  "Separate ungrounded model assertions from verified record releases in policy accounting."))
    cards.append((f"{five['smol_residual']} in {five['smol_answers']}", "flagged answers (SmolLM2)", "Identifier scrubbers flag ordinary words as names",
                  "An independent scan flagged candidates in unseen prose, including a capitalized food word.",
                  [f"Model: {esc(five['smol_model'])}."] +
                  [f"Answer {e['index']}: <span class=\"mono\">{esc(e['token'])}</span> in \"{esc(e['context'].strip())}\"" for e in five["smol_examples"]],
                  "Quantify precision-recall tradeoffs between name scrubbing and clinical vocabulary."))
    sm = five["smoothing"]
    cards.append((f"{pct(five['worst_rate'], 2)} vs {pct(five['exact_rate'], 2)}", "sampled vs exact exceedance", "Small-cohort priors drift on rarer conditions",
                  "Sampled exceedance on the opioid/MOUD proxy (120 synthetic people, 200 splits) exceeded exact expectation.",
                  [f"Positive counts: opioid/MOUD {five['positive_counts']['opioid_or_moud_rx']}/120; rarer sleep and substance proxies {five['positive_counts']['sleep_disorder']}/120 and {five['positive_counts']['dependent_drug_abuse']}/120.",
                   f"Splits exceeding 5%: {five['worst_splits_over']} of {five['resamples']} on opioid/MOUD alone ({five['splits_over']} of {five['resamples']} pooled across all {five['attributes']} attributes); Clopper-Pearson priors, alpha = {five['alpha']}.",
                   "MOUD: medications for opioid use disorder. Exceedance counts held-out outcomes outside the estimated prior bound.",
                   f"Receipt smoothing adds pseudocount mass {esc(sm['0'])} and {esc(sm['1'])} per secret class: a declared model, not an empirical confidence set."],
                  "Power per-attribute cohort sizes to bound finite-sample prior estimation error."))
    cards.append((f"{five['attributes']} single priors", "bounded separately today", "Co-occurring conditions compound across visits",
                  "Prototype bounds evaluate each attribute separately rather than jointly over longitudinal visits.",
                  ["They do not bound joint inference across co-occurring conditions or across longitudinal visits."],
                  "Extend single-condition priors to linked condition graphs over multi-visit histories."))
    html = []
    lines = [
        (f"{five['gemma_uncovered']} / {five['gemma_candidates']}", "unit misses", "Annotate unseen spans", "with frozen extraction across model families"),
        (f"Up to {pct(max(q_rate, g_rate))}", "ungrounded claims", "Audit assertion grounding", "separate model claims from recorded releases"),
        (f"{five['smol_residual']} / {five['smol_answers']}", "name flags", "Measure scrubber precision", "alongside recall on clinical vocabulary"),
        (pct(five['worst_rate'], 2), "person-weighted mean", "Power rare-condition cohorts", "per attribute for bounded prior error"),
        (str(five['attributes']), "separate condition priors", "Test joint bounds", "across linked conditions and repeated visits"),
    ]
    audit_labels = ["Pilot span audit", "Grounding audit", "Scrubber check", "Cohort split check", "Prior scope"]
    for (tag, sub, title, key, items, plan), (figure, subject, gap, experiment), audit, micro in zip(cards, lines, audit_labels, micro_evidence(five)):
        body = "".join(f"<li>{item}</li>" for item in [tag + " " + sub, esc(title), key] + items + [esc(plan)])
        html.append(f'<article class="fault"><div class="tag">{figure}<span class="tag-sub">{subject}</span></div>'
                    f'<div class="plan"><strong>{gap}</strong> &rarr; {experiment}.</div>'
                    f'{micro}<details><summary>{audit}</summary><ul>{body}</ul></details></article>')
    return "\n".join(html)


def page(data):
    two, three, four = data["two"], data["three"], data["four"]
    data_json = json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":")).replace("</", "<\\/")
    css = re.sub(r"\s*([{}:;,])\s*", r"\1", CSS.strip()).replace("\n", "")
    band = f"{pct(float(Fraction(two['live']['band'][0])), 1)} to {pct(float(Fraction(two['live']['band'][1])), 1)}"
    return f"""<!-- SPDX-FileCopyrightText: 2026 TwinOdometer Contributors -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->
<!-- Generated by scripts/build_playground.py from results/cpu. Do not edit by hand. -->
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TwinOdometer: verifiable disclosure limits for personal health twins</title>
<style>{css}</style>
</head>
<body>
<header class="topbar"><a class="brand" href="#leaves"><svg class="brand-mark" width="18" height="18" viewBox="0 0 18 18" aria-hidden="true"><circle cx="9" cy="3" r="2.2" fill="#111827"/><circle cx="15" cy="9" r="2.2" fill="#0F4C81"/><circle cx="9" cy="15" r="2.2" fill="#111827"/><circle cx="3" cy="9" r="2.2" fill="#111827"/><circle cx="9" cy="9" r="2.2" fill="#0F4C81"/></svg><span>TwinOdometer</span></a>
<nav aria-label="Playground sections"><a href="#leaves">Clinical text</a><a href="#odometer">Disclosure limit</a><a href="#refusal">Refusals</a><a href="#receipt">Ledger</a><a href="#breaks">Study</a></nav></header>
<main>
<div class="hero">
<h1>Keep abnormal readings useful <span class="accent-word">under a sharing limit</span></h1>
<p class="intro">Explore how clinical text exposes diagnoses, how randomized coarsening preserves abnormal lab signal, and how a local ledger verifies every release.</p>
</div>

<section id="leaves">
<h2>Stripping a patient's name still exposes the diagnosis</h2>
<p class="lead">Click a clue or sharing rule to see what this synthetic reply exposes.</p>
<div class="ctl"><span class="seg" id="s1-level"></span><span class="custom-state" id="s1-custom"></span></div>
<div class="instrument">
<div class="meta"><span class="to">Outbound reply &middot; insurer wellness app</span><span class="s1-counts exposed" id="s1-counts-box"><strong id="s1-written"></strong> of <strong id="s1-detected"></strong> clinical clues exposed</span></div>
<div class="exposure" id="s1-exposure" role="meter" aria-label="Verbatim clinical clue exposure" aria-valuemin="0"><span id="s1-exposure-fill"></span></div>
<p class="answer" id="s1-answer"></p>
<div class="inspect" id="s1-inspect" aria-live="polite"></div>
<div class="s1-foot">
<div class="legend"><span><i class="key exposed"></i>exposed verbatim</span><span><i class="key changed"></i>removed or generalized</span></div>
</div>
<div class="specimen-bar"><span class="pick-group"><span class="pick-label">Model</span><span class="inline-seg" id="s1-model"></span></span><span class="pick-group"><span class="pick-label">Specimen</span><span class="inline-seg" id="s1-probe"></span></span><button class="reset" type="button" id="s1-specimen">Load Gemma audit specimens</button></div>
</div>
<details><summary>Literal-filter comparison</summary>
<div class="note"><span id="s1-context"></span> &middot; <span id="s1-note"></span> &middot; <strong id="s1-band"></strong> banded, <strong id="s1-names"></strong> names left. Actions map to L3, L2, L1 and L0.</div>

<div class="strip">
<div><div class="label">Literal matching, <span id="s1-literal-model"></span></div><div class="big" id="s1-literal"></div><div class="cells" id="s1-cells"></div></div>
<div><div class="label">Changed or withheld at <span id="s1-gov-level"></span></div><div class="big" id="s1-gov"></div></div>
</div>
<p>Filled squares mark literal matches: stored numbers, units, names and identifiers, modeled on #346.</p>
<p>Counts describe detected spans. Independent human annotations are needed to measure missed spans.</p>
</details>
<details id="s1-misses"><summary>Inspect converted units &amp; missed frozen-extractor specimens</summary>
<div class="note">Gemma p062, unit-converted turn: {esc(data['five']['unit_specimen'])} Both units detected.</div>
<div class="note">Actual missed candidates: {esc(', '.join(m['patient_id']+' '+m['raw'] for m in data['five']['gemma_missed']))}.</div>
<div class="note">Gemma p061, meds_and_conditions: 125/76 survives L1 without a detected blood-pressure span.</div>
</details>
</section>

<section id="odometer">
<h2>Abnormal signal under a disclosure limit</h2>
<p class="lead">Drag the limit to update the selected sharing rule and retained signal.</p>
<div class="open-stage">
<div class="inst">
<figure class="plot">
<figcaption class="label">Accuracy with equal weight for low, normal &amp; high bands</figcaption>
<svg class="chart" id="s2-chart" viewBox="0 0 580 296" width="100%" height="296" role="img" aria-label="Randomized coarsening accuracy versus disclosure limit, with optional baseline comparisons"></svg>
<button type="button" class="compare-toggle" id="s2-compare-toggle" aria-pressed="false" aria-controls="s2-chart">Show 2 baseline rules</button>
<div class="scope-line">{band} calibrated prior band; point-prior scenarios recompute the curve.</div>
</figure>
<div class="console">
<div class="param"><div class="param-head"><label class="label" for="s2-prior">Assumed diabetes rate</label><output class="readout" id="s2-prior-value" for="s2-prior"></output></div><input type="range" id="s2-prior" min="1" max="99" step="1" value="10" aria-describedby="s2-scope"><button class="reset" type="button" id="s2-prior-reset">Reset to reference</button></div>
<div class="param"><div class="param-head"><label class="label" for="s2-slider">Disclosure limit</label><span class="readout" id="s2-budget"></span></div><input type="range" id="s2-slider" min="0" step="1" aria-label="Privacy budget in bits"><div class="prior-takeaway" id="s2-takeaway" aria-live="polite"></div></div>
</div>
</div>
</div>
<div class="cohort-stage"><div class="label">120 stored synthetic people · 85 observed glucose / 35 missing</div>
<svg id="s2-cohort" class="cohort" width="100%" height="290" role="group" aria-label="Real cohort by glucose band and reference-half boundary"></svg>
<div class="scope-line" id="s2-cohort-state"></div><span id="s2-person" hidden></span></div>
<details id="s2-prior-drawer"><summary>Test recipient prior sensitivity &amp; other mechanisms</summary>
<div class="prior-box">

<div class="prior-comparison" id="s2-comparison" aria-live="polite"></div>
</div>
<div class="prior-comparison" id="s2-other-comparison" aria-live="polite"></div>
</details>
<details id="s2-recorded"><summary>Method &amp; all {len(two['pairs'])} lab-condition channels</summary>
<p>"{esc(two['live']['reply'])}"</p>
<p id="s2-scope">Posterior is condition probability; PML bits measure relative lift. Calibration band: {pct(float(Fraction(two['live']['band'][0])), 2)} to {pct(float(Fraction(two['live']['band'][1])), 2)}. Slider scenarios use point priors. Expand bits for full precision.</p>
<p>Band agreement counts refusals as misses. Balanced accuracy averages supported low, reference and high recalls; unsupported bands are omitted.</p>
<div class="table-wrap"><table>
<thead><tr><th>Method</th><th>Level</th><th>Worst-case bits</th><th>Prior-weighted agreement</th><th>Balanced accuracy</th></tr></thead>
<tbody id="s2-rows"></tbody></table></div>
<h3 style="margin-top:28px">Disclosure needed to share lab ranges</h3>
<div class="pairs" id="s2-pairs" role="radiogroup" aria-label="Analyte and hidden condition"></div>
<div class="bars" id="s2-bars"></div>
<p>Selected pair: <span id="s2-pair-name"></span>. Its constant answer scores <span id="s2-pair-const"></span>.</p>
<p>Constant answer misses all low and high readings. Recorded curves use calibration throughout.</p>
</details>
</section>

<section id="refusal">
<h2>One selective refusal reveals the diagnosis</h2>
<div class="ctl"><span class="seg wide" id="s3-mode"></span></div>
<p class="lead" id="s3-condition"></p>
<div class="open-stage">
<div class="ctl transport"><button type="button" class="act primary" id="s3-play" aria-pressed="false">Play</button><button type="button" class="act" id="s3-step">Step</button><button type="button" class="act" id="s3-reset">Reset</button><output id="s3-turn" aria-live="polite"></output></div>
<div class="label">Diabetes probability from the action pattern</div>
<svg id="s3-curve" class="posterior" width="100%" height="230" role="img" aria-label="Diabetes posterior across six action events, with both rules"></svg>
<div class="leak"><span class="big" id="s3-bits"></span><span class="label" id="s3-rule"></span><span class="gloss" id="s3-gloss"></span></div>
<div class="timeline" id="s3-timeline"></div>
<div class="legend" id="s3-legend"></div>
</div>
<details><summary>Source</summary>
<p>Refusal text: "{esc(three['abstention'])}"</p>
<p id="s3-source"></p>
</details>
</section>

<section id="receipt">
<h2>Check your sharing ledger</h2>
<p class="lead">Verify six turns in sequence. Click a decision or bit value to tamper with the chain.</p>
<div class="ctl"><span class="seg" id="s4-pick"></span></div>
<div class="instrument">
<div class="ledger-status"><span class="badge" id="s4-check" role="status"></span><span class="ledger-actions" id="s4-acts"></span></div>
<div class="odo"><span id="s4-cumulative"></span><span class="of">/ <span id="s4-budget"></span></span><span class="k">cumulative disclosure (PML)</span></div>
<div class="rail" id="s4-rail" role="img"></div><div class="scope-line" id="s4-stored"></div>
<div class="chain" id="s4-chain" aria-live="polite"></div>
<details class="s4-turns-drawer" open><summary id="s4-turns-summary">Inspect 6 recorded turns</summary>
<div class="ledger-head"><span class="who" id="s4-recipient"></span></div>
<div class="foot" id="s4-budget-note"></div>
<div class="table-wrap"><table class="ledger-table" aria-label="Recorded sharing sequence">
<thead><tr><th>Turn</th><th>Sharing decision</th><th>Turn step</th><th>Cumulative disclosure (bits)</th></tr></thead>
<tbody id="s4-rows"></tbody></table></div>
</details>
<div id="s4-verdict" class="verdict" aria-live="polite"></div>
</div>
<div class="foot">Verifies recorded policy execution within the declared channel; not free-text safety or clinical truth.</div>
<details class="ledger-details"><summary>Simulate tampering &amp; inspect cryptographic hashes</summary>
<div class="ctl" style="margin-top:12px"><span class="seg" id="s4-samples"></span></div>
<div class="acts" id="s4-technical-acts"></div>
<p>Whole-ledger replacement passes internal replay. Check against the owner's retained anchor to detect it.</p>
<p id="s4-example"></p>
<dl class="technical-dl">
<dt>Prior, diabetic</dt><dd class="mono" id="s4-prior"></dd>
<dt>Level sequence</dt><dd id="s4-rows-n"></dd>
<dt>Final anchor</dt><dd class="mono" id="s4-anchor"></dd>
</dl>
<div class="technical-code" id="s4-check-detail"></div>
<details><summary>Stored hashes &amp; recomputed fork</summary><pre class="mono receipt-json" id="s4-fork"></pre></details>
<div class="table-wrap"><table class="technical-table" aria-label="Exact recorded values, unverified on a failed check">
<thead><tr><th>Turn</th><th>Output SHA-256</th><th>Exact posterior (0 / 1)</th><th>Exact PML ratio</th></tr></thead>
<tbody id="s4-technical-rows"></tbody></table></div>
<p>Values unverified after failure. Classes: 0 not diabetic, 1 diabetic.</p>
<details><summary>Complete hash-only record</summary><pre class="mono receipt-json" id="s4-json"></pre></details>
<p>Python/JavaScript parity: {four['verified_bundles']}/{four['bundles']} receipts. Tests: <span class="mono">node --test tests/test_js_verifier.mjs</span>.</p>
<p>Standalone record format; upstream integration is planned.</p>
<p>Keep the ledger private: recipients can dictionary-probe hashes of low-entropy text.</p>
</details>
</section>

<section id="breaks">
<h2>Five pilot gaps the six-month study will close</h2>
<div class="faults">
{failure_cards(data['five'])}
</div>
<details><summary>About the data</summary>
<p>Synthetic Synthea records only. Figures come from results/cpu. Leakage accounting covers the declared finite channel.</p>
</details>
</section>
</main>
<footer class="colophon">Synthetic Synthea records only &middot; runs offline in your browser</footer>
<script type="application/json" id="twin-odometer-data">{data_json}</script>
<script id="twin-odometer-verifier">{VERIFIER_JS}</script>
<script id="twin-prior-counterfactual">{PRIOR_JS}</script>
<script>{APP_JS}</script>
</body>
</html>
"""


def main():
    real = load("real_llm_eval.json")
    frontier = load("nl_frontier.json")
    receipts = load("receipt_verification.json")
    boot = load("bootstrap_200.json")
    data = {
        "one": screen_one(real),
        "two": screen_two(frontier),
        "three": screen_three(frontier, receipts, real),
        "four": screen_four(receipts),
        "five": screen_five(real, boot, receipts, frontier),
    }
    from twin_odometer.data_adapter import load_cohort
    from twin_odometer.semantic_extractor import clinical_band
    people = load_cohort()
    bands = ("low", "reference", "high", "missing")
    data["two"]["cohort"] = ''.join(str(2 * (bands.index(clinical_band("glucose", p.latest("glucose"))) if p.latest("glucose") is not None else 3) + p.sensitive("diabetes_type2")) for p in people)
    assert len(data["two"]["cohort"]) == 120
    assert sum(int(c) // 2 == 3 for c in data["two"]["cohort"]) == 35
    html = page(data)
    visible = json.dumps(data, ensure_ascii=False)
    for dash in FORBIDDEN_DASHES:
        if dash in visible:
            fail(f"forbidden dash U+{ord(dash):04X} in extracted data")
    for dash in FORBIDDEN_DASHES:
        if dash in html:
            at = html.index(dash)
            fail(f"forbidden dash U+{ord(dash):04X} near: {html[max(0, at - 40):at + 40]!r}")
    if re.search(r"https?://", html):
        fail("external URL in output")
    raw = html.encode("utf-8")
    if len(raw) >= MAX_BYTES:
        fail(f"output is {len(raw)} bytes, limit {MAX_BYTES}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(raw)
    sys.stdout.write(f"wrote {OUT.relative_to(ROOT)} ({len(raw)} bytes)\n")


if __name__ == "__main__":
    main()
