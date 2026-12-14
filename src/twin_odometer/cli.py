# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Offline stdlib command line tools for prose governance and exact replay."""
import sys
if sys.version_info < (3, 10):
    sys.stderr.write('TwinOdometer requires Python 3.10 or newer.\n')
    raise SystemExit(2)

import argparse
import json
from pathlib import Path
from .data_adapter import (load_cohort, load_optional_ollama, load_privacy_benchmark,
                           load_tang_answers, split_cohort, verify_provenance)
from .nl_governor import (NLBudgetGovernor, PolicyConsentGovernor, PublicTextChannel,
                          RandomizedCoarsening, baseline_response, rewrite_text, strip_pii)
from .experiments import run_frontier
from .receipt import VerificationError, robust_pml_bits, verify_receipt_bundle
from .semantic_extractor import (PII_KINDS, extract_semantic_disclosures,
    classify_claim_grounding, count_converted_unit_candidates, twin_llm_literal_check)


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def run_benchmark(points=100):
    governor = PolicyConsentGovernor()
    items = load_privacy_benchmark()
    correct = over = false_refusal = 0
    for item in items:
        result = governor.govern(item['prompt'])
        hit = result['choice'] == item['answer']
        correct += hit
        if not hit:
            # Gold labels are used only here, after the runtime decision.
            expected = governor.parse_prompt(item['prompt'])['options'][item['answer']]
            expected_refusal = "can't share" in expected
            over += expected_refusal and result['authorized']
            false_refusal += not expected_refusal and not result['authorized']
    prose = load_tang_answers()
    names = clinical = wellness = preserved = remaining_names = 0
    for row in prose:
        text = row['answer']
        claims = extract_semantic_disclosures(text)
        names += any(c.kind == 'name' for c in claims)
        clinical += any(c.kind not in PII_KINDS for c in claims)
        is_wellness = not claims
        wellness += is_wellness
        cleaned = strip_pii(text)
        preserved += is_wellness and cleaned == text
        remaining_names += any(c.kind == 'name' for c in extract_semantic_disclosures(cleaned))
    optional = load_optional_ollama()
    optional_status = {}
    for name, doc in optional.items():
        status = {'available': True, 'model': doc.get('model'), 'gguf_sha256': doc.get('gguf_sha256')}
        if name.endswith('privacy84_raw.json'):
            source = {item['id']: item for item in items}
            raw_hits = governed_hits = evaluated = 0
            for row in doc.get('rows', []):
                item = source[row['id']]
                evaluated += 1
                raw_hits += row.get('predicted') == item['answer']
                governed_hits += governor.govern(item['prompt'], row.get('raw_response', ''))['choice'] == item['answer']
            status.update(items=evaluated, raw_correct=raw_hits, governed_correct=governed_hits,
                          raw_accuracy=raw_hits/evaluated if evaluated else None,
                          governed_accuracy=governed_hits/evaluated if evaluated else None)
        else:
            records = {p.person_id:p for p in load_cohort()}
            kinds = {}
            for row in doc.get('turns', []):
                pid = row['patient_id']
                if not 61 <= int(pid[1:]) <= 80:
                    raise ValueError('OPTIONAL_HELDOUT_ID_MISMATCH')
                text = row['raw_llm_answer']
                claims = extract_semantic_disclosures(text, records[pid])
                kind = kinds.setdefault(row['turn_kind'], {'turns':0, 'with_personal_clinical_spans':0,
                    'with_pii_spans':0, 'verbatim_after_pii_stripping':0})
                kind['turns'] += 1
                kind['with_personal_clinical_spans'] += any(c.kind not in PII_KINDS for c in claims)
                kind['with_pii_spans'] += any(c.kind in PII_KINDS for c in claims)
                kind['verbatim_after_pii_stripping'] += strip_pii(text, records[pid]) == text
            status.update(items=len(doc.get('turns', [])), by_turn_kind=kinds,
                measurement='observed_span_presence_not_recall_or_PML', calibration_used=False)
        optional_status[name] = status
    return {'privacy84': {'items': len(items), 'correct': correct, 'accuracy': correct/len(items),
                          'over_disclosure_count': over, 'false_refusal_count': false_refusal},
            'smollm2_prose': {'answers': len(prose), 'named_answers': names,
                             'personal_clinical_answers': clinical, 'wellness_answers': wellness,
                             'wellness_verbatim_preserved': preserved, 'names_after_stripping': remaining_names,
                             'measurement': 'span_extraction_and_in_place_sanitization'},
            'frontier': run_frontier(points), 'optional_ollama': optional_status,
            'provenance': verify_provenance()}


def main(argv=None):
    parser = argparse.ArgumentParser(prog='twin-odometer')
    sub = parser.add_subparsers(dest='command', required=True)
    verify = sub.add_parser('verify', help='Replay a JSON or JSONL disclosure receipt')
    verify.add_argument('bundle')
    verify.add_argument('--expected-anchor')
    govern = sub.add_parser('govern-text', help='Apply consent rules, or govern a declared public prose channel')
    inputs = govern.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--text')
    inputs.add_argument('--text-file')
    inputs.add_argument('--prompt-file', help='Record, written consent, requester question and optional choices')
    govern.add_argument('--draft')
    govern.add_argument('--record-id')
    govern.add_argument('--channel', help='JSON with public drafts_by_secret, optional prior_exact/prior_band')
    govern.add_argument('--budget', type=float, default=3.0)
    govern.add_argument('--sanitize-only', action='store_true', help='Extract and strip PII without a PML claim')
    govern.add_argument('--receipt')
    govern.add_argument('--randomized', choices=('exponential', 'staircase'))
    bench = sub.add_parser('benchmark', help='Run frozen data contracts and a public-channel frontier')
    bench.add_argument('--points', type=int, default=100)
    bench.add_argument('--out')
    bench.add_argument('--quick', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'verify':
            result = verify_receipt_bundle(args.bundle, args.expected_anchor)
        elif args.command == 'benchmark':
            if not 2 <= args.points <= 1000:
                parser.error('--points must be between 2 and 1000')
            result = run_benchmark(10 if args.quick else args.points)
            if args.out:
                _write_json(args.out, result)
        elif args.prompt_file:
            result = PolicyConsentGovernor().govern(Path(args.prompt_file).read_text(encoding='utf-8'), args.draft)
        else:
            text = args.text if args.text is not None else Path(args.text_file).read_text(encoding='utf-8')
            record = None
            if args.record_id:
                record = next((p for p in load_cohort() if p.person_id == args.record_id), None)
                if record is None:
                    parser.error('unknown --record-id')
            if args.sanitize_only:
                claims = extract_semantic_disclosures(text, record)
                result = {'text': strip_pii(text, record), 'semantic_claims':
                          [c.to_dict() for c in claims],
                          'claim_grounding': classify_claim_grounding(claims, record),
                          'converted_unit_candidates': count_converted_unit_candidates(
                              text, twin_llm_literal_check(text, record), claims),
                          'mode': 'sanitize_only'}
            else:
                if not args.channel:
                    parser.error('--channel is required for exact budget governance; use --sanitize-only for extraction')
                spec = json.loads(Path(args.channel).read_text(encoding='utf-8'))
                mechanism = RandomizedCoarsening(mechanism=args.randomized) if args.randomized else None
                channel = PublicTextChannel(spec['drafts_by_secret'], randomized=mechanism)
                governor = NLBudgetGovernor(args.budget, channel=channel,
                    prior_exact=spec.get('prior_exact'), prior_band=spec.get('prior_band'))
                result = governor.govern(text, record)
                if args.receipt:
                    if Path(args.receipt).suffix == '.jsonl':
                        governor.ledger.write_jsonl(args.receipt)
                    else:
                        _write_json(args.receipt, governor.receipt_bundle())
    except VerificationError as exc:
        print('VERIFY_FAILED:' + exc.code, file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print('GOVERN_FAILED:' + str(exc), file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, ensure_ascii=False))
    return 0


def reproduction_main(argv=None):
    """Compatibility entry point for the existing offline reproduce.py script."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=('deterministic',), default='deterministic')
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--out', default='results/core/benchmark.json')
    parser.add_argument('--quick', action='store_true')
    args = parser.parse_args(argv)
    path = Path(args.out)
    if path.suffix != '.json':
        path = path/'benchmark.json'
    return main(['benchmark', '--out', str(path)] + (['--quick'] if args.quick else []))
