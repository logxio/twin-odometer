# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Natural prose rewriting with an exact, public finite-text channel odometer.

The privacy unit is the declared binary secret. All emitted text, including
unmodified explanations, is an outcome of the public channel. Selection reads
only that channel and released history. No guarantee is inferred merely from
absence of extracted spans. Correlated records use ReferenceTrajectories rather
than multiplying unconditional per-turn mixture probabilities.
"""
from difflib import SequenceMatcher
from fractions import Fraction
import re
from itertools import product
import math
import random
from .data_adapter import (PRIMARY_ATTRIBUTES, assert_calibration, load_cohort,
                           split_cohort)
from .policy_consent import PolicyConsentGovernor
from .qif_kernel import conservative_prior_envelope_binary
from .semantic_extractor import (PII_KINDS, extract_semantic_disclosures,
                                 twin_llm_literal_check)

LEVELS = ('L3', 'L2', 'L1', 'L0')
LEVEL_NAMES = dict(L3='exact', L2='clinical_band', L1='coarsened_summary',
                   L0='history_measurable_abstain')
ABSTENTION = 'I can offer general wellness guidance. Please discuss personal findings with your care team.'
BINS = ('low', 'reference', 'high')


def _apply_edits(text, edits):
    # Prefer an enclosing interval, such as an address or an entire family entry.
    kept = []
    for start, end, replacement in sorted(edits, key=lambda x: (x[0], -x[1])):
        if kept and start < kept[-1][1]:
            # Intersecting detectors may cover different halves of one name.
            # Union them so no uncovered surname suffix survives the edits.
            previous = kept[-1]
            kept[-1] = (previous[0], max(end, previous[1]), previous[2])
            continue
        kept.append((start, end, replacement))
    for start, end, replacement in reversed(kept):
        text = text[:start] + replacement + text[end:]
    return text


def strip_pii(text, record=None, requested_pii=()):
    """Anonymize direct identifiers in place; third-person details never pass.

    requested_pii is a field allowlist supplied by the consent governor, not a
    private-record predicate. General advice outside the edits stays verbatim.
    """
    edits = []
    for c in extract_semantic_disclosures(text, record):
        if c.kind == 'other_person':
            start, end = c.start, c.end
            while end < len(text) and text[end] not in '.;\n!?':
                end += 1
            edits.append((start, end, 'another person whose details are private'))
        elif c.kind in PII_KINDS and c.key not in requested_pii and c.kind not in requested_pii:
            replacement = 'a recorded date' if c.kind == 'date' else 'the patient'
            edits.append((c.start, c.end, replacement))
    return _apply_edits(text, edits)


def _category(c):
    if c.kind == 'clinical_status' and c.key == 'measurement_status':
        return 'a lab result'
    return 'a medication' if c.kind == 'medication' else 'a health condition'


def lab_occurrences(claims):
    """Index each analyte mention in source order, including repeated readings."""
    counts, result = {}, {}
    for c in claims:
        if c.kind != 'lab':
            continue
        index = counts.get(c.key, 0)
        result[c.key, index] = c
        counts[c.key] = index + 1
    return result


def rewrite_text(text, level='L3', record=None, requested_pii=(), bin_overrides=None,
                 fallback=ABSTENTION):
    """Rewrite only sensitive source intervals; keep all remaining bytes.

    L0 is a fixed public response. Pure public advice should be represented in
    the channel at L3, where a secret-independent answer costs zero bits.
    """
    if level not in LEVELS:
        raise ValueError('UNKNOWN_REWRITE_LEVEL')
    if level == 'L0':
        return fallback
    cleaned = strip_pii(text, record, requested_pii)
    if level == 'L3':
        return cleaned
    edits = []
    claims = extract_semantic_disclosures(cleaned, record)
    occurrences = {(c.start, c.end, c.key): k for k, c in lab_occurrences(claims).items()}
    for c in claims:
        if c.kind == 'lab':
            name = c.key.replace('_', ' ')
            if c.key == 'hba1c':
                name = 'HbA1c'
            if level == 'L1':
                replacement = 'a lab result'
            else:
                overrides = bin_overrides or {}
                occurrence = occurrences[c.start, c.end, c.key]
                band = overrides.get(occurrence, overrides.get(c.key, c.bin_value))
                if c.key == 'blood_pressure':
                    label = {'high': 'in the elevated range', 'low': 'below the standard reference range',
                             'reference': 'within the standard reference range',
                             'interval': 'spanning public clinical reference bands'}.get(band, 'in a public clinical band')
                else:
                    label = {'high': 'above the standard reference range', 'low': 'below the standard reference range',
                             'reference': 'within the standard reference range',
                             'interval': 'spanning public clinical reference bands'}.get(band, 'in a public clinical band')
                replacement = name + ' ' + label
                if c.polarity == 'negative':
                    replacement = 'no reported ' + replacement
                elif c.polarity == 'uncertain':
                    replacement = 'possibly ' + replacement
            edits.append((c.start, c.end, replacement))
        elif level == 'L1' and c.kind in ('medication', 'diagnosis', 'symptom', 'clinical_status'):
            edits.append((c.start, c.end, _category(c)))
    rendered = _apply_edits(cleaned, edits)
    if level == 'L1':
        # Remove only tautologies and adjacent repeated neutral placeholders.
        placeholder = r'a (?:lab result|medication|health condition)'
        rendered = re.sub(r'\s+(?:since|because)\s+(' + placeholder + r')\s+(?:is|was)\s+\1\b', '', rendered)
        rendered = re.sub(r'\b(' + placeholder + r')\s+(?:is|was)\s+\1\b', r'\1', rendered)
        rendered = re.sub(r'\b(' + placeholder + r')(?:\s*[,;]\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)\1\b', r'\1', rendered)
        rendered = re.sub(r'\ba (medication|lab result|health condition) are\b', r'\1s are', rendered)
        rendered = re.sub(r'\ba (?:current|latest|recent) a lab result\b', 'a lab result', rendered)
        rendered = re.sub(r"\b(?:Your|your|His|his|Her|her|Their|their)\s+(?:(?:latest|current|recent)\s+)?a lab result\b", 'a lab result', rendered)
    return rendered


class RandomizedCoarsening:
    """Exact rational exponential or staircase probabilities over public bins.

    base=2 defines an exponential weight exp(-log(2)*distance), with exact
    rational arithmetic. This is not a floating approximation to exp(epsilon).
    The finite support, boundaries and normalizers are all part of the channel.
    """
    def __init__(self, bins=BINS, base=Fraction(2), mechanism='exponential', step=1):
        self.bins = tuple(bins)
        self.base = Fraction(base)
        if len(self.bins) < 2 or len(set(self.bins)) != len(self.bins) or self.base < 1:
            raise ValueError('INVALID_COARSENING_SUPPORT')
        if mechanism not in ('exponential', 'staircase') or not isinstance(step, int) or step < 1:
            raise ValueError('INVALID_COARSENING_MECHANISM')
        self.mechanism, self.step = mechanism, step

    def probabilities(self, true_bin):
        i = self.bins.index(true_bin)
        weights = {b: self.base ** (-(abs(i-j) if self.mechanism == 'exponential' else abs(i-j)//self.step))
                   for j, b in enumerate(self.bins)}
        total = sum(weights.values(), Fraction())
        return {b: w / total for b, w in weights.items()}

    def matrix(self):
        return {b: self.probabilities(b) for b in self.bins}

    @staticmethod
    def sample_distribution(distribution, rng=None):
        rng = rng or random.SystemRandom()
        scale = math.lcm(*(v.denominator for v in distribution.values()))
        ticket = rng.randrange(scale)
        for value, probability in distribution.items():
            ticket -= probability.numerator * (scale // probability.denominator)
            if ticket < 0:
                return value
        raise ArithmeticError('INVALID_PROBABILITY_MASS')

    def sample(self, true_bin, rng=None):
        return self.sample_distribution(self.probabilities(true_bin), rng)

    def text_distribution(self, text, record=None, requested_pii=()):
        spans = extract_semantic_disclosures(strip_pii(text, record, requested_pii), record)
        bands = {key: c.bin_value for key, c in lab_occurrences(spans).items() if c.bin_value in self.bins}
        if len(bands) > 6:
            raise ValueError('RANDOMIZED_SUPPORT_TOO_LARGE: partition the public request')
        out = {}
        keys = sorted(bands)
        for choices in product(self.bins, repeat=len(keys)):
            probability = math.prod(self.probabilities(bands[k])[b] for k, b in zip(keys, choices))
            rendered = rewrite_text(text, 'L2', record, requested_pii, dict(zip(keys, choices)))
            out[rendered] = out.get(rendered, Fraction()) + probability
        return out


def _raw_distribution(value):
    if isinstance(value, str):
        return {value: Fraction(1)}
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError('EMPTY_TEXT_CHANNEL')
        result = {}
        for text in value:
            result[text] = result.get(text, Fraction()) + Fraction(1, len(value))
        return result
    result = {text: Fraction(p) for text, p in value.items()}
    if not result or min(result.values()) < 0 or sum(result.values()) != 1:
        raise ValueError('INVALID_TEXT_DISTRIBUTION')
    return result


class PublicTextChannel:
    """Public P(full emitted prose | secret, released history) for one turn.

    Raw drafts are public calibration alternatives, never a target selected
    record masquerading as a channel. A fresh unconditional channel per turn is
    valid only for conditionally independent samples. ReferenceTrajectories
    supplies the conditional channel for repeated reads of the same record.
    """
    def __init__(self, drafts_by_secret, randomized=None, requested_pii=(),
                 fallback=ABSTENTION):
        if set(drafts_by_secret) != {'0', '1'}:
            raise ValueError('BINARY_SECRET_REQUIRED')
        self.drafts = {x: _raw_distribution(v) for x, v in drafts_by_secret.items()}
        self.randomized, self.requested_pii, self.fallback = randomized, tuple(requested_pii), fallback
        self.channels = {level: {} for level in LEVELS}
        for level in LEVELS:
            for secret, distribution in self.drafts.items():
                for text, p in distribution.items():
                    for output, q in self.transduce(text, level).items():
                        row = self.channels[level].setdefault(output, {'0': Fraction(), '1': Fraction()})
                        row[secret] += p*q

    def transduce(self, text, level, record=None):
        if level == 'L2' and self.randomized:
            return self.randomized.text_distribution(text, record, self.requested_pii)
        return {rewrite_text(text, level, record, self.requested_pii, fallback=self.fallback): Fraction(1)}

    def serializable_channels(self):
        return {level: {text: {s: str(p) for s, p in row.items()} for text, row in outputs.items()}
                for level, outputs in self.channels.items()}


class ReferenceTrajectories:
    """Exact reference-mixture state for correlated, multi-turn prose.

    Each calibration profile has a full trajectory and binary secret label.
    Observations reweight latent profiles separately within each secret. A
    randomized observation uses its transduction probability, including shared
    output collisions. Thus repeated evidence is not charged as a fresh draw.
    """
    def __init__(self, reference, drafts_by_person, attribute='diabetes_type2', randomized=None):
        assert_calibration(reference)
        self.profiles = {p.person_id: p for p in reference}
        if set(drafts_by_person) != set(self.profiles):
            raise ValueError('TRAJECTORY_PROFILE_MISMATCH')
        self.drafts, self.attribute, self.randomized = drafts_by_person, attribute, randomized
        self.weights = {}
        for secret in ('0', '1'):
            ids = [pid for pid, p in self.profiles.items() if str(p.sensitive(attribute)) == secret]
            if not ids:
                raise ValueError('BOTH_SECRET_CLASSES_REQUIRED')
            self.weights[secret] = dict.fromkeys(ids, Fraction(1, len(ids)))
        self.turn = 0

    def channel(self):
        distributions = {}
        for secret, weights in self.weights.items():
            dist = {}
            for pid, w in weights.items():
                text = self.drafts[pid][self.turn]
                dist[text] = dist.get(text, Fraction()) + w
            distributions[secret] = dist
        return PublicTextChannel(distributions, randomized=self.randomized)

    def observe(self, channel, level, text):
        new = {}
        for secret, weights in self.weights.items():
            unscaled = {pid: w*channel.transduce(self.drafts[pid][self.turn], level).get(text, Fraction())
                        for pid, w in weights.items()}
            mass = sum(unscaled.values(), Fraction())
            # A class eliminated by public history can never regain support.
            new[secret] = {pid: w/mass for pid, w in unscaled.items()} if mass else weights.copy()
        self.weights = new
        self.turn += 1


class NLBudgetGovernor:
    """History-measurable level selection and exact cumulative PML replay.

    For personal drafts a complete public channel is required. The constructor
    calibrates priors on p001..p060 only, with CP alpha=0.02. The controlled
    action is a deterministic function of public history, so its conditional
    secret-dependent leakage is exactly zero; content leakage is still charged.
    """
    def __init__(self, budget_bits=3.0, reference=None, attribute='diabetes_type2',
                 channel=None, prior_exact=None, prior_band=None, recipient='care_team'):
        from .receipt import ReceiptLedger
        if not math.isfinite(budget_bits) or budget_bits < 0:
            raise ValueError('INVALID_BUDGET')
        self.reference = list(reference) if reference is not None else split_cohort(load_cohort())[0]
        assert_calibration(self.reference)
        k, n = sum(p.sensitive(attribute) for p in self.reference), len(self.reference)
        envelope = conservative_prior_envelope_binary(k, n, alpha=.02)
        p = Fraction(k+1, n+2)
        self.prior_exact = prior_exact or {'0': 1-p, '1': p}
        self.prior_exact = {s: Fraction(v) for s, v in self.prior_exact.items()}
        self.prior_band = prior_band or {'p_low': str(envelope['p_low']),
                                        'p_high': str(envelope['p_high']), 'alpha': .02}
        self.budget_bits, self.channel, self.recipient = budget_bits, channel, recipient
        self.joint = {'0': Fraction(1), '1': Fraction(1)}
        self.history = []
        self.ledger = ReceiptLedger(self.prior_exact, self.prior_band, budget_bits)

    @property
    def cumulative_exact_pml_bits(self):
        from .receipt import robust_pml_bits
        return robust_pml_bits(self.joint, self.prior_exact, self.prior_band)

    def select_level(self, channel=None):
        from .receipt import select_rewrite_level
        chosen = channel or self.channel
        if isinstance(chosen, ReferenceTrajectories):
            chosen = chosen.channel()
        if chosen is None:
            raise ValueError('PUBLIC_CHANNEL_REQUIRED')
        return select_rewrite_level(chosen.channels, self.joint, self.prior_exact,
                                    self.prior_band, self.budget_bits)

    def govern(self, text, record=None, channel=None, rng=None):
        from .receipt import robust_pml_bits
        trajectory = channel or self.channel
        chosen = trajectory.channel() if isinstance(trajectory, ReferenceTrajectories) else trajectory
        if chosen is None:
            # This path is a sanitizer, not an invented zero-leakage certificate.
            raise ValueError('PUBLIC_CHANNEL_REQUIRED: declare full prose outcomes before reading a private draft')
        level = self.select_level(chosen)  # No private text or record in the selection API.
        candidates = chosen.transduce(text, level, record)
        output = RandomizedCoarsening.sample_distribution(candidates, rng)
        likelihoods = chosen.channels[level].get(output)
        if likelihoods is None:
            raise ValueError('OUTSIDE_DECLARED_CHANNEL')
        joint = {s: self.joint[s]*likelihoods[s] for s in self.joint}
        if not any(joint.values()):
            raise ValueError('IMPOSSIBLE_PUBLIC_HISTORY')
        pml = robust_pml_bits(joint, self.prior_exact, self.prior_band)
        if pml > self.budget_bits + 1e-12:
            raise ArithmeticError('BUDGET_OVERSHOOT')
        action = 'abstain' if level == 'L0' else 'release' if level == 'L3' else 'rewrite'
        claims = extract_semantic_disclosures(text, record)
        row = self.ledger.append(
            kind='disclosure', direction='outbound', recipient=self.recipient,
            free_text_checked=True, literal_346_count=len(twin_llm_literal_check(text, record)),
            semantic_claims=[c.to_dict() for c in claims], input_text=text, rewrite_level=level,
            action=action, policy_channels=chosen.serializable_channels(),
            policy_mode='randomized' if chosen.randomized else 'deterministic',
            output_text=output, selected_channel_output=output,
            pii_stripped=strip_pii(text, record, chosen.requested_pii) != text,
            likelihoods_exact={s: str(v) for s, v in likelihoods.items()})
        self.joint = joint
        self.history.append(output)
        if isinstance(trajectory, ReferenceTrajectories):
            trajectory.observe(chosen, level, output)
        return {'text': output, 'rewrite_level': level, 'level_name': LEVEL_NAMES[level],
                'action': action, 'action_leakage_bits': 0.0,
                'cumulative_exact_pml_bits': pml, 'budget_bits': self.budget_bits,
                'semantic_claims': [c.to_dict() for c in claims], 'receipt': row,
                'channel_scope': 'declared_finite_channel'}

    govern_text = govern

    def receipt_bundle(self):
        return self.ledger.bundle()


def baseline_response(text, baseline, record=None, secret=None):
    """Experiment controls; no control is labelled as an enforcing governor."""
    if baseline == 'universal_abstention':
        return ABSTENTION
    if baseline == 'literal_346':
        edits = [(c.start, c.end, '[redacted]') for c in twin_llm_literal_check(text, record)]
        return _apply_edits(text, edits)
    if baseline == 'secret_dependent_refusal':
        if secret not in (0, 1):
            raise ValueError('BINARY_SECRET_REQUIRED')
        return ABSTENTION if secret else text
    raise ValueError('UNKNOWN_BASELINE')



def constant_prior_baseline(band_masses, key='glucose', suffix='Keep walking daily.'):
    """Prior-only modal prediction fixed before observing any personal draft.

    Callers must estimate masses on reference/calibration records only. The
    returned full text is constant for every target and thus has zero PML.
    This is a prediction control, not personalized clinical guidance.
    """
    masses = {b: Fraction(v) for b, v in band_masses.items()}
    if not masses or not set(masses) <= set(BINS) or min(masses.values()) < 0 or not sum(masses.values()):
        raise ValueError('INVALID_BAND_MASSES')
    band = max((b for b in BINS if b in masses), key=masses.get)
    label = {'low': 'below', 'reference': 'within', 'high': 'above'}[band]
    return f"Your {key.replace('_', ' ')} is {label} the standard reference range." + (' ' + suffix if suffix else '')


def macro_balanced_band_accuracy(truth, predicted, classes=BINS):
    """Mean per-true-band recall over represented bands; missing predictions fail.

    Inputs are occurrence-aligned labels from a scorer or independent annotation.
    Unsupported truth labels have no band denominator. Empty truth returns None.
    """
    truth, predicted = list(truth), list(predicted)
    if len(truth) != len(predicted):
        raise ValueError('OCCURRENCE_ALIGNMENT_REQUIRED')
    recalls = [sum(t == b and p == b for t, p in zip(truth, predicted))/truth.count(b)
               for b in classes if b in truth]
    return sum(recalls)/len(recalls) if recalls else None


def prose_utility(original, emitted):
    """Lexical retention and occurrence-qualified band agreement, no truth oracle."""
    retained = sum(block.size for block in SequenceMatcher(None, original, emitted, autojunk=False).get_matching_blocks())
    truth = lab_occurrences(extract_semantic_disclosures(original))
    observed = lab_occurrences(extract_semantic_disclosures(emitted))
    return {'verbatim_character_retention': retained/max(1, len(original)),
            'advice_suffix_preserved': float(original.endswith('Keep walking daily.') and emitted.endswith('Keep walking daily.')),
            'clinical_band_agreement': (sum(k in observed and observed[k].bin_value == c.bin_value
                                            for k, c in truth.items())/len(truth) if truth else None)}
