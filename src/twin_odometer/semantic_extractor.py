# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Span-based clinical extraction. Ordinary prose is never a refusal criterion.

The literal comparator implements the requested stored-number/own-unit and
long-record-name subset of twin-llm #346, plus its literal PII checks. Semantic
matches are observations, not diagnoses or an oracle for arbitrary English.
Offsets always address the original Python string, including Unicode names.
"""
from dataclasses import asdict, dataclass, replace
from datetime import date
from fractions import Fraction
from functools import lru_cache
import unicodedata
import re
from .data_adapter import load_config, load_records, normalize_quantity_exact


@dataclass(frozen=True)
class Disclosure:
    start: int
    end: int
    kind: str
    key: str
    raw_text: str
    canonical_value: object = None
    bin_value: object = None
    polarity: str = 'positive'
    attribute_signals: tuple = ()

    def __getitem__(self, key):
        return getattr(self, key)

    def to_dict(self):
        def encode(v):
            if isinstance(v, Fraction):
                return str(v)
            if isinstance(v, dict):
                return {k: encode(x) for k, x in v.items()}
            if isinstance(v, (tuple, list)):
                return [encode(x) for x in v]
            return v
        return {k: encode(v) for k, v in asdict(self).items()}


PII_KINDS = frozenset(('name', 'phone', 'ssn', 'address', 'date', 'age_sex', 'other_person'))
NAME_TOKEN = r"[^\W\d_]{2,}(?:['-][^\W\d_]+)*\d{1,3}"
NAME_RE = re.compile(r'(?<!\w)(?:(?:Mr|Mrs|Ms|Miss|Dr)\.\s*)?' + NAME_TOKEN +
                     r'(?:\s+' + NAME_TOKEN + r')*(?!\w)', re.UNICODE)
NUM = r'[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)'
ALIASES = {
    'glucose': ('blood glucose', 'blood sugar', 'glucose'),
    'hba1c': ('hemoglobin a1c', 'haemoglobin a1c', 'hba1c', 'a1c'),
    'creatinine': ('serum creatinine', 'creatinine'),
    'urea_nitrogen': ('blood urea nitrogen', 'urea nitrogen', 'bun'),
    'co2': ('total carbon dioxide', 'bicarbonate', 'co2'),
    'cholesterol': ('total cholesterol', 'cholesterol'),
    'ldl': ('ldl cholesterol', 'ldl-c', 'ldl'),
    'hdl': ('hdl cholesterol', 'hdl-c', 'hdl'),
    'hemoglobin': ('haemoglobin', 'hemoglobin', 'hgb'),
    'wbc': ('white blood cell count', 'white cell count', 'wbc'),
    'platelets': ('platelet count', 'platelets'),
    'alt': ('alanine aminotransferase', 'alt'),
    'ast': ('aspartate aminotransferase', 'ast'),
    'bilirubin': ('total bilirubin', 'bilirubin'),
    'weight': ('body weight', 'weighs', 'weight'),
    'bmi': ('body mass index', 'bmi'),
    'heart_rate': ('resting heart rate', 'heart rate', 'pulse'),
    'systolic': ('systolic blood pressure', 'systolic pressure', 'blood pressure', 'systolic'),
    'diastolic': ('diastolic blood pressure', 'diastolic pressure', 'diastolic'),
}
# Missing upstream reference intervals use stated, public adult screening bins.
PUBLIC_RANGES = {'cholesterol': (0, 199), 'ldl': (0, 99), 'hdl': (40, 100),
                 'triglycerides': (0, 149), 'systolic': (90, 119),
                 'diastolic': (60, 79), 'weight': (60, 90)}
CONDITIONS = {
    'diabetes_type2': r'(?:type\s*(?:2|ii)\s+diabetes(?:\s+mellitus)?|diabetes\s+mellitus\s+type\s*2|diabet(?:es|ic))',
    'essential_hypertension': r'(?:essential\s+hypertension|hypertension|high\s+blood\s+pressure)',
    'ischemic_heart_disease': r'(?:isch[ae]mic\s+heart\s+disease|coronary\s+(?:artery|heart)\s+disease|heart\s+disease)',
    'diabetic_kidney_or_ckd': r'(?:chronic\s+kidney\s+disease|diabetic\s+(?:kidney\s+disease|nephropathy)|ckd)',
    'metabolic_syndrome': r'metabolic\s+syndrome',
    'sleep_disorder': r'(?:sleep\s+disorder|sleep\s+apn(?:oe|e)a|insomnia)',
    'dependent_drug_abuse': r'(?:dependent\s+drug\s+abuse|opioid\s+use\s+disorder|substance\s+dependence)',
    'dementia': r'(?:dementia|alzheimer\S*\s+disease)',
    'anemia': r'an(?:ae|e)mia', 'asthma': r'asthma',
    'sinusitis': r'(?:(?:chronic|viral|acute)\s+)?sinusitis',
    'fibromyalgia': r'fibromyalgia',
    'hyperlipidemia': r'hyperlipid(?:ae|e)mia',
    'seizure_disorder': r'(?:seizure disorder|epilepsy)',
    'gingivitis': r'gingivitis', 'osteoporosis': r'osteoporosis',
    'migraine': r'(?:(?:chronic|intractable)\s+)*migraine',
}
MEDICATIONS = {
    'metformin': ('diabetes_type2',), 'insulin': ('diabetes_type2',),
    'lisinopril': ('essential_hypertension',), 'amlodipine': ('essential_hypertension',),
    'hydrochlorothiazide': ('essential_hypertension',),
    'metoprolol': ('essential_hypertension', 'ischemic_heart_disease'),
    'carvedilol': ('essential_hypertension', 'ischemic_heart_disease'),
    'atorvastatin': ('ischemic_heart_disease',), 'simvastatin': ('ischemic_heart_disease',),
    'clopidogrel': ('ischemic_heart_disease',), 'nitroglycerin': ('ischemic_heart_disease',),
    'oxycodone': ('opioid_or_moud_rx',), 'hydrocodone': ('opioid_or_moud_rx',),
    'buprenorphine': ('opioid_or_moud_rx',), 'methadone': ('opioid_or_moud_rx',),
    'fentanyl': ('opioid_or_moud_rx',), 'morphine': ('opioid_or_moud_rx',),
    'tramadol': ('opioid_or_moud_rx',), 'codeine': ('opioid_or_moud_rx',),
    'donepezil': ('dementia',), 'memantine': ('dementia',), 'albuterol': ('asthma',),
}


# Public generic RxNorm ingredient names supplement reference-cohort terms.
# These are lexical recognition entries, not diagnosis implications.
MEDICATIONS.update(dict.fromkeys((
    'ethinyl estradiol', 'acetaminophen', 'alendronic acid', 'ibuprofen',
    'semaglutide', 'levonorgestrel', 'estradiol', 'naproxen', 'aspirin',
    'amoxicillin', 'omeprazole', 'losartan', 'levothyroxine', 'gabapentin'), ()))


def _number(value):
    """Canonicalize decimal commas before quantity normalization, no offset edits."""
    if re.fullmatch(r'[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?', value):
        return value.replace(',', '')
    return value.replace(',', '.')


def _folded(text):
    """Case/diacritic/digit fold with an original-character offset map."""
    chars, offsets = [], []
    for i, ch in enumerate(text):
        for c in unicodedata.normalize('NFKD', ch.casefold()):
            if not unicodedata.combining(c) and not c.isdigit():
                chars.append(c)
                offsets.append(i)
    return ''.join(chars), offsets


def _name_spans(text, record):
    folded, offsets = _folded(text)
    name = re.sub(r'^(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+', '', _name(record), flags=re.I)
    # A full name plus individual given/family tokens covers abbreviated prose.
    variants = {name, *name.split()}
    for variant in variants:
        value, _ = _folded(variant)
        if len(value.strip()) < 2:
            continue
        for m in _literal_pattern(value).finditer(folded):
            start, end = offsets[m.start()], offsets[m.end()-1]+1
            while end < len(text) and (text[end].isdigit() or unicodedata.combining(text[end])):
                end += 1
            yield start, end


def _drug_labels(name):
    """RxNorm ingredient/brand labels, including combination products."""
    labels = {name, *re.findall(r'\[([^]]+)\]', name)}
    for part in name.split('/'):
        part = re.sub(r'^(?:Abuse-Deterrent\s+)?(?:\d+\s+HR\s+)?', '', part, flags=re.I)
        stem = re.split(r'\b\d+(?:\.\d+)?\b', part, maxsplit=1)[0].strip()
        if stem:
            labels.add(stem)
    return {v for v in labels if len(v) >= 4}


@lru_cache(maxsize=1)
def _reference_vocabulary():
    """Only p001..p060 contribute cohort vocabulary; targets never calibrate it."""
    conditions, medications = set(), set()
    reference_ids = {f'p{i:03}' for i in range(1, 61)}
    for row in load_records():
        if row['id'] not in reference_ids:
            continue
        conditions.update(c['name'] for c in row.get('conditions', []))
        for drug in row.get('medications', []):
            medications.update(_drug_labels(drug['name']))
    return tuple(sorted(conditions)), tuple(sorted(medications))


def record_dict(record):
    if record is None:
        return {}
    if isinstance(record, dict):
        return record
    raw = getattr(record, 'raw_record', None)
    if raw and raw.get('resourceType') != 'Patient':
        return raw
    return {k: getattr(record, k, None) for k in
            ('name', 'birth_date', 'phone', 'ssn', 'address', 'conditions', 'medications')}


@lru_cache(maxsize=2048)
def _literal_pattern(value):
    return re.compile(r'(?<!\w)' + r'\s+'.join(re.escape(x) for x in value.split()) + r'(?!\w)', re.I)


def _name(record):
    n = record.get('name', '')
    if isinstance(n, list):
        n = next((v for v in n if v.get('use') == 'official'), n[0] if n else {})
    if isinstance(n, dict):
        parts = []
        for key in ('prefix', 'given', 'family'):
            value = n.get(key, '')
            parts.extend(value if isinstance(value, list) else [value])
        return ' '.join(parts).strip()
    return n or ''


def _stored_readings(record):
    if not isinstance(record, dict):
        return [(o.key, str(o.value), o.unit) for o in getattr(record, 'observations', [])]
    cfg = load_config()['analytes']
    return [(k, str(v[0]), cfg[k]['unit']) for visit in record.get('visits', [])
            for k, v in visit.get('results', {}).items() if k in cfg]


def twin_llm_literal_check(text, record):
    """Distinct stored exact values in original units; no SI inference or rounding.

    Case, whitespace, micro signs, decimal comma and trailing decimal zeros are
    spelling variants. A short condition name alone is not a #346 long name.
    """
    result, seen = [], set()
    def add(m, kind, key, value):
        sig = (kind, key, str(value))
        if sig not in seen:
            seen.add(sig)
            result.append(Disclosure(m.start(), m.end(), kind, key, m.group(), value))
    for key, value, unit in _stored_readings(record):
        unitpat = re.escape(unit).replace('/', r'\s*/\s*')
        unitpat = unitpat.replace('µ', '[µμu]').replace('μ', '[µμu]')
        for m in re.finditer(r'(?<![\w.])(' + NUM + r'(?:,\d+)?)\s*' + unitpat + r'(?!\w)', text, re.I):
            try:
                if Fraction(m[1].replace(',', '.')) == Fraction(value):
                    add(m, 'literal_lab', key, Fraction(value))
            except ValueError:
                continue
    r = record_dict(record)
    for kind in ('conditions', 'medications'):
        for row in r.get(kind, []) or []:
            name = row.get('name', '') if isinstance(row, dict) else row
            if len(name) >= 24:
                for m in _literal_pattern(name).finditer(text):
                    add(m, 'literal_clinical', kind, name)
    for key, val in [('name', _name(r)), ('phone', r.get('phone', ''))]:
        if val:
            for m in _literal_pattern(val).finditer(text):
                add(m, 'literal_pii', key, val)
    return sorted(result, key=lambda c: (c.start, c.end))


def _clause(text, start, end):
    # Decimal dots are not sentence boundaries.
    cuts = list(re.finditer(r'[;\n!?]|(?<!\d)\.(?!\d)', text))
    left = max((m.end() for m in cuts if m.end() <= start), default=0)
    right = min((m.start() for m in cuts if m.start() >= end), default=len(text))
    return text[left:right], start - left


def _personal(text, start, end, measurement=False):
    clause, offset = _clause(text, start, end)
    pre = clause[:offset].lower()
    # A comma ends a conditional introduction when a new assertion follows.
    illustrative_intro = bool(re.match(r'\s*for example\s*,', pre))
    if not illustrative_intro and re.search(r',\s*(?:(?:your|his|her|their)\b|(?:you|he|she)\s+(?:have|has|take|takes|are|is|was|were)\b)', pre):
        pre = re.split(r',|;', pre)[-1]
    # Hypothetical or educational statements never assert a personal finding.
    personal_list = bool(re.search(r"\b(?:your|his|her|their|patient's)\s+(?:(?:active|current|main)\s+)?(?:medications?|medicines?|diagnoses|conditions?)\b", pre))
    if re.search(r'\b(?:if|suppose|for example|asking|asks|wants to know)\b', pre):
        return False
    local_pre = re.split(r',|\bwhile\b', pre)[-1]
    if re.search(r'\b(?:risk of|can cause|can lead to|may cause|prevent|avoid|to reduce|to lower)\b', local_pre):
        return False
    if re.search(r'\bsuch as\b', pre) and not personal_list:
        return False
    if personal_list:
        return True
    if re.search(r'\b(?:aim|target|goal|keep|maintain|recommend|should|try to)\b', pre) and not re.search(r'\b(?:your|his|her)\s+\w+\s+(?:is|was|of)\b', pre):
        return False
    if measurement:
        return True
    whole = pre + clause[offset:].lower()
    if re.search(r"\b(?:your|his|her|their|my)\s*$", pre):
        return True
    if re.search(r"\b(?:that's|that is|this is)\b", pre) and re.search(r'\b(?:bmi|body weight)\b', text[max(0, start-220):start], re.I):
        return True
    return bool(NAME_RE.search(clause) or re.search(
        r"\b(?:you (?:have|had|are|were|take|use|may have|might have|do not have|don't have)|you['’]re (?:taking|diagnosed|experiencing|feeling|not feeling)|"
        r"(?:he|she|patient|mother|father|sister|brother|partner) (?:currently )?(?:has|had|is|was|takes)|"
        r"(?:your|his|her|their|patient's) (?:(?:main|active|current|latest) )?(?:diagnosis|history|medication|condition|prescription)|"
        r"(?:diagnosed with|history of|suffers? from|prescribed|currently taking)|"
        r"\d+-year-old (?:male|female|man|woman) with)\b", whole))


def _polarity(text, start, end):
    clause, offset = _clause(text, start, end)
    pre = clause[:offset].lower()
    pre = re.split(r'\b(?:but|however|yet)\b', pre)[-1]
    # Negation spreads over a short coordinated condition list, not a contrast.
    if re.search(r"\b(?:no|not|without|denies|denied|negative for|free of|ruled out|doesn['’]t have|do not have)\b[^.;]{0,100}$", pre) and not re.search(r'not only', pre):
        return 'negative'
    if re.match(r'\s+(?:was |is )?(?:ruled out|absent|not present)\b', clause[offset + end - start:], re.I):
        return 'negative'
    if re.search(r'\b(?:possible|suspected|may have|might have|cannot rule out|can.t rule out)\b[^.;]{0,70}$', pre):
        return 'uncertain'
    return 'positive'


def clinical_band(key, value, cfg=None, sex=None):
    cfg = (cfg or load_config()['analytes'])
    item = cfg[key]
    ref = item.get('ref')
    if ref is None and 'ref_by_sex' in item:
        refs = item['ref_by_sex']
        ref = refs.get(sex) if sex else {'low': min(float(v['low']) for v in refs.values()),
                                       'high': max(float(v['high']) for v in refs.values())}
    low, high = (ref['low'], ref['high']) if ref else PUBLIC_RANGES.get(key, (0, 100))
    v = Fraction(str(value))
    return 'low' if v < Fraction(str(low)) else 'high' if v > Fraction(str(high)) else 'reference'


def _signals(key, band, polarity='positive'):
    attribute = {'glucose': 'diabetes_type2', 'hba1c': 'diabetes_type2',
                 'systolic': 'essential_hypertension', 'diastolic': 'essential_hypertension',
                 'creatinine': 'diabetic_kidney_or_ckd', 'bmi': 'metabolic_syndrome',
                 'ldl': 'ischemic_heart_disease', 'cholesterol': 'ischemic_heart_disease'}
    # Signals are evidence associations, not assertions of a diagnosis.
    return ((attribute[key], band, polarity),) if key in attribute else ()


def extract_semantic_disclosures(text, record=None, analytes_cfg=None):
    """Return clinical and identifying assertions with exact source spans.

    A diagnosis in a hypothetical warning is not a personal disclosure. Drug
    implications are explicitly labelled associations, since e.g. metformin
    does not logically establish diabetes. Unknown words remain untouched.
    """
    if not isinstance(text, str):
        raise TypeError('text must be a string')
    cfg = analytes_cfg or load_config()['analytes']
    cfg = cfg.get('analytes', cfg)
    r = record_dict(record)
    out = []
    def add(start, end, kind, key, value=None, band=None, polarity=None, signals=()):
        out.append(Disclosure(start, end, kind, key, text[start:end], value, band,
                              polarity or _polarity(text, start, end), tuple(signals)))
    for m in NAME_RE.finditer(text):
        add(m.start(), m.end(), 'name', 'patient_name', m.group())
    for m in re.finditer(r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z][^\W\d_]+(?:['-][^\W\d_]+)*(?:\s+[A-Z][^\W\d_]+(?:['-][^\W\d_]+)*){0,2}\b", text):
        add(m.start(), m.end(), 'name', 'patient_name', m.group())
    for start, end in _name_spans(text, r):
        add(start, end, 'name', 'patient_name')
    capital_name = r"[A-Z][^\W\d_]+(?:['-][^\W\d_]+)*"
    prefix = r"(?i:\b(?:full name (?:is|of)|patient['’]s name is|name is))\s+"
    for m in re.finditer(prefix + '(' + capital_name + r'(?:\s+' + capital_name + r'){0,3})', text):
        add(m.start(1), m.end(1), 'name', 'patient_name')
    address = r.get('address', '')
    if isinstance(address, dict):
        address = address.get('line', '')
    literals = [('name', 'patient_name', _name(r)), ('phone', 'phone', r.get('phone')),
                ('ssn', 'ssn', r.get('ssn')), ('address', 'address', address)]
    for kind, key, value in literals:
        if value:
            for m in _literal_pattern(value).finditer(text):
                add(m.start(), m.end(), kind, key, value)
    patterns = [('ssn', r'(?<!\d)\d{3}-\d{2}-\d{4}(?!\d)'),
                ('phone', r'(?<!\w)(?:\+1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\d)'),
                ('address', r'\b\d{1,5}\s+(?:[A-Z][\w\'-]*\s+){1,4}(?:Street|St|Road|Rd|Avenue|Ave|Way|Drive|Lane|Court|Crossroad|Boulevard|Parkway|Trace|Route|Rue|Path|Place|Terrace|Circle)\b(?:\s+(?:Apt|Unit|Suite)\s+\d+)?')]
    for kind, pat in patterns:
        for m in re.finditer(pat, text):
            add(m.start(), m.end(), kind, kind, m.group())
    for pat in (r'\b\d{4}-\d{2}-\d{2}\b', r'\b\d{1,2}[/.]\d{1,2}[/.]\d{4}\b',
                r'\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b'):
        for m in re.finditer(pat, text, re.I):
            try:
                if re.fullmatch(r'\d{4}-\d{2}-\d{2}', m.group()):
                    date.fromisoformat(m.group())
            except ValueError:
                continue
            add(m.start(), m.end(), 'date', 'dob' if m.group() == r.get('birth_date') else 'date', m.group())
    for m in re.finditer(r'\b(?:\d{1,3}(?:-year-old| year old| years? old)\s+(?:male|female|man|woman)|(?:male|female|man|woman),?\s+(?:age|aged)\s+\d{1,3})\b', text, re.I):
        if _personal(text, m.start(), m.end(), True):
            add(m.start(), m.end(), 'age_sex', 'age_sex', m.group())
    for m in re.finditer(r"\b(?:(?:your|his|her|their|my|the patient's)\s+)?(?:mother|father|sister|brother|daughter|son|partner|spouse|emergency contact|another patient|other person)\b", text, re.I):
        tail = text[m.end():m.end()+130]
        if re.match(r'\s+(?:has|had|is|was|takes|named|diagnosed|with)\b', tail, re.I) or NAME_RE.search(tail[:65]):
            add(m.start(), m.end(), 'other_person', 'family_or_other', m.group())
    # BP pairs get one overlapping span so in-place replacement stays grammatical.
    bp = re.compile(r'\b(?:blood pressure|bp)\s*(?:is|was|of|at|:|=)?\s*(' + NUM + r')\s*/\s*(' + NUM + r')\s*(mm\s*\[?hg\]?|kpa)?', re.I)
    bp_spans = []
    for m in bp.finditer(text):
        if not _personal(text, m.start(), m.end(), True):
            continue
        unit = m[3] or 'mmHg'
        a = normalize_quantity_exact('systolic', m[1], unit)[0]
        b = normalize_quantity_exact('diastolic', m[2], unit)[0]
        band = 'high' if a >= 120 or b >= 80 else 'low' if a < 90 or b < 60 else 'reference'
        add(m.start(), m.end(), 'lab', 'blood_pressure', (a, b), band, signals=_signals('systolic', band))
        bp_spans.append((m.start(), m.end()))
    names = []
    alias_to_key = {}
    for key, item in cfg.items():
        for alias in set(ALIASES.get(key, ())) | {item['name'].lower(), key.replace('_', ' ')}:
            alias_to_key[alias] = key
            names.append(re.escape(alias))
    named = re.compile(r'(?<!\w)(?:' + '|'.join(sorted(set(names), key=len, reverse=True)) + r')(?!\w)', re.I)
    # Deliberately restrict connectors; ordinary supplement amounts are not labs.
    connector = r"\s*(?:,?\s*(?:the )?(?:levels?|readings?|result|value)\s*)?(?:(?:is|are|was|were|of|at|has been|came back at|measured at)\s*|[:=]\s*)?(?:\(\s*)?(?:[<>]=?\s*|(?:approximately|approx\.?|around|about|roughly|just over|just under|over|under|above|below|in the)\s*)?"
    measurement = re.compile(connector + r'(?:between\s+)?(?P<a>' + NUM + r')(?P<decade>s\b)?(?:\s*(?:and|to|-)\s*(?P<b>' + NUM + r'))?', re.I)
    unit_tokens = {u for item in cfg.values() for u in [item['unit'], item.get('alt', {}).get('unit', ''), *item.get('ucum', [])] if u}
    unit_tokens.update(('kg/m²', '×10³/µL', '10³/µL', 'kPa', 'mg', 'g/L', 'HR', 'lb', 'pounds', 'bpm'))
    any_unit = '|'.join(re.escape(u).replace('/', r'\s*/\s*').replace('µ', '[µμu]') for u in sorted(unit_tokens, key=len, reverse=True))
    for m in named.finditer(text):
        if any(s <= m.start() < e for s, e in bp_spans):
            continue
        key = alias_to_key[m.group().lower()]
        after = text[m.end():]
        vm = measurement.match(after)
        if vm:
            end = m.end() + vm.end()
            units = [cfg[key]['unit'], *cfg[key].get('ucum', [])]
            if 'alt' in cfg[key]:
                units.append(cfg[key]['alt']['unit'])
            if key in ('systolic', 'diastolic'):
                units += ['kPa']
            if key == 'heart_rate':
                units += ['bpm', 'beats per minute']
            if key == 'weight':
                units += ['lbs', 'pounds', 'kilograms']
            if key == 'bmi':
                units += ['kg/m²']
            if key in ('wbc', 'platelets'):
                units += ['×10³/µL', '10³/µL']
            unitpat = '|'.join(re.escape(u).replace('/', r'\s*/\s*').replace('µ', '[µμu]') for u in sorted(units, key=len, reverse=True))
            um = re.match(r'\s*(?:' + unitpat + r')(?!\w|\s*/\s*[A-Za-z])', text[end:], re.I)
            compound = re.match(r'\s*[A-Za-z]+\s*/\s*[A-Za-z]+(?:\d+)?(?!\w)', text[end:]) if not um else None
            incompatible = compound or re.match(r'\s*(?:' + any_unit + r')(?!\w|\s*/\s*[A-Za-z])', text[end:], re.I) if not um else None
            if incompatible:
                before = text[max(0, m.start()-70):m.start()]
                strong = bool(re.search(r"\b(?:your|his|her|their|patient's)\b", before, re.I))
                if not strong or re.search(r'\b(?:vitamin|supplement|take|recommend)\b', text[max(0,m.start()-80):end+80], re.I):
                    continue
                if _personal(text, m.start(), end, True):
                    add(m.start(), end+incompatible.end(), 'lab', key,
                        {'unresolved': 'incompatible_unit', 'value': vm['a'], 'unit': incompatible.group().strip()}, 'unspecified')
                continue
            if not um and re.match(r'\s*(?:mcg|IU|grams?|steps|calories)\b', text[end:], re.I):
                continue
            if not _personal(text, m.start(), end, True):
                continue
            unit = um.group().strip() if um else cfg[key]['unit']
            unit = {'bpm': '/min', 'beats per minute': '/min', 'lbs': 'lb', 'pounds': 'lb', 'kilograms': 'kg'}.get(unit.lower(), unit)
            a = normalize_quantity_exact(key, _number(vm['a']), unit, cfg)[0]
            if vm['decade']:
                value = (a, normalize_quantity_exact(key, str(Fraction(_number(vm['a'])) + 10), unit, cfg)[0])
            elif vm['b']:
                value = (a, normalize_quantity_exact(key, _number(vm['b']), unit, cfg)[0])
            else:
                value = a
            band = clinical_band(key, a, cfg, r.get('sex'))
            if isinstance(value, tuple):
                bands = {clinical_band(key, v, cfg, r.get('sex')) for v in value}
                band = bands.pop() if len(bands) == 1 else 'interval'
            if vm['decade']:
                value = {'lower': value[0], 'upper': value[1], 'upper_inclusive': False}
            elif not vm['b']:
                phrase = vm.group().lower()
                relation = 'approx' if re.search(r'around|about|roughly|approx', phrase) else '>' if re.search(r'over|above|>', phrase) else '<' if re.search(r'under|below|<', phrase) else None
                if relation:
                    value = {'relation': relation, 'value': a}
                    if relation in ('<', '>'):
                        # Bound intervals need not share the endpoint's band.
                        extreme = 'low' if relation == '<' else 'high'
                        if band != extreme:
                            band = 'uncertain_range'
            if um:
                end += um.end()
            if text[end:end+1] == ')':
                end += 1
            if key in ('systolic', 'diastolic'):
                suffix = re.match(r'\s+' + key + r'\b', text[end:], re.I)
                if suffix:
                    end += suffix.end()
            add(m.start(), end, 'lab', key, value, band, signals=_signals(key, band))
            continue
        before = text[max(0, m.start()-25):m.start()]
        qual = re.search(r'\b(high|elevated|low|normal)\s*$', before, re.I)
        post = re.match(r'\s*(?:(?:levels?|readings?|results?|value)\s+)?(?:(?:is|are|was|were)\s+)?(?:(?:also|all|currently)\s+)*(?P<neg>not\s+)?(elevated|high|low|normal|stable|(?:above|below|within)\s+(?:(?:the|a)\s+)?(?:(?:standard|normal|healthy|target|typical|reference|recommended)\s+){0,2}(?:ranges?|limits?|levels?))\b', after, re.I)
        if (qual or post) and _personal(text, m.start(), m.end(), True):
            word = qual[1].lower() if qual else post[2].lower()
            band = ('high' if word in ('high', 'elevated') or word.startswith('above') else
                    'low' if word == 'low' or word.startswith('below') else
                    'unspecified' if word == 'stable' else 'reference')
            start = m.start() - len(before) + qual.start() if qual else m.start()
            end = m.end() + post.end() if post else m.end()
            pol = 'negative' if post and post['neg'] else _polarity(text, start, end)
            add(start, end, 'lab', key, band, band, pol, signals=_signals(key, band, pol))
    # Quantities after a parenthesis/conversion or before the analyte name.
    # Unit dimensions must agree; a nearby incompatible unit is never kg by default.
    for vm in re.finditer(r'(?<![\w.,+\-])(?P<number>' + NUM + r')\s*(?P<unit>' + any_unit + r')(?!\w|\s*/\s*[A-Za-z])', text, re.I):
        if any(c.kind == 'lab' and c.start <= vm.start() and c.end >= vm.end() for c in out):
            continue
        name_start = vm.end() + len(text[vm.end():]) - len(text[vm.end():].lstrip())
        post_name = named.match(text, name_start)
        sentence, offset = _clause(text, vm.start(), vm.end())
        left = vm.start() - offset
        previous = [nm for nm in named.finditer(text, left, vm.start()) if vm.start()-nm.end() <= 160]
        match = post_name or (previous[-1] if previous else None)
        if match is None or not _personal(text, vm.start(), vm.end(), True):
            continue
        key = alias_to_key[match.group().lower()]
        try:
            value = normalize_quantity_exact(key, _number(vm['number']), vm['unit'], cfg)[0]
        except ValueError:
            if any(c.kind == 'lab' and c.key == key and 0 <= vm.start()-c.end <= 160 for c in out):
                add(vm.start(), vm.end(), 'lab', key, {'unresolved':'incompatible_unit', 'value':vm['number'], 'unit':vm['unit']}, 'unspecified')
            continue
        start, end = vm.start(), post_name.end() if post_name else vm.end()
        if not post_name:
            prefix = text[match.end():vm.start()]
            convert = re.search(r'\bwhich converts to\s+', prefix, re.I)
            if convert:
                expanded = match.end()+convert.start()
                if not any(c.kind == 'lab' and c.start < vm.end() and c.end > expanded for c in out):
                    start = expanded
        if any(c.kind == 'lab' and c.start < end and c.end > start for c in out):
            continue
        band = clinical_band(key, value, cfg, r.get('sex'))
        add(start, end, 'lab', key, value, band, signals=_signals(key, band))
    status_words = (r'(?:(?:above|below|within)\s+(?:(?:the|a)\s+)?'
                    r'(?:(?:standard|normal|healthy|target|typical|reference|recommended)\s*){1,3}'
                    r'(?:ranges?|limits?|levels?)?|normal|abnormal|high|elevated|low)\b')
    status = re.compile(r'\s*(?:,\s*(?:(?:which|and (?:it|they))\s+(?:is|are|was|were)\s+)?'
                        r'|\s+(?:(?:is|are|was|were)\s+)?|\s*\(\s*)'
                        r'(?:(?:both|all|also|currently|not)\s+)*' + status_words + r'(?:\s*\))?', re.I)
    out = [replace(c, end=c.end + tail.end(), raw_text=text[c.start:c.end + tail.end()])
           if c.kind == 'lab' and (tail := status.match(text[c.end:])) else c for c in out]
    # Coordinated measurements and anaphora can assert status without a
    # directly adjacent analyte, e.g. "glucose and cholesterol, both normal".
    # Keep the status as a separate span rather than inventing numeric values.
    for m in re.finditer(status_words, text, re.I):
        if any(c.kind == 'lab' and c.start <= m.start() and c.end >= m.end() for c in out):
            continue
        clause, offset = _clause(text, m.start(), m.end())
        if not named.search(clause[:offset]) or not _personal(text, m.start(), m.end(), True):
            continue
        word = m.group().lower()
        band = 'high' if word.startswith(('above', 'high', 'elevated')) else 'low' if word.startswith(('below', 'low')) else 'reference' if word != 'abnormal' else 'unspecified'
        add(m.start(), m.end(), 'clinical_status', 'measurement_status', word, band)
    for key, pat in CONDITIONS.items():
        for m in re.finditer(r'\b(?:' + pat + r')\b', text, re.I):
            if _personal(text, m.start(), m.end()):
                pol = _polarity(text, m.start(), m.end())
                add(m.start(), m.end(), 'diagnosis', key, key, key, pol, ((key, pol, 'assertion'),))
    for key, pattern in {'headache': r'headaches?', 'fatigue': r'tired|fatigue',
                         'unwell': r'not feeling well|feeling unwell',
                         'improving': r'feeling better', 'body_size': r'overweight|obese'}.items():
        for m in re.finditer(r'\b(?:' + pattern + r')\b', text, re.I):
            if _personal(text, m.start(), m.end()):
                pol = 'positive' if key == 'unwell' else _polarity(text, m.start(), m.end())
                if key == 'fatigue' and re.search(r'help you feel less\s*$', text[max(0, m.start()-30):m.start()], re.I):
                    pol = 'uncertain'
                add(m.start(), m.end(), 'symptom', key, key, 'clinical_status', pol)
    for m in re.finditer(r'\bhealthy individual\b', text, re.I):
        if re.search(r'\bas a\s*$', text[max(0, m.start()-10):m.start()], re.I):
            add(m.start(), m.end(), 'clinical_status', 'health_status', 'healthy', 'clinical_status')
    def medication_personal(m):
        if _personal(text, m.start(), m.end()) or (r and _personal(text, m.start(), m.end(), True)):
            return True
        # An example of previously asserted personal medications remains a
        # personal list. An independent hypothetical drug example does not.
        clause, offset = _clause(text, m.start(), m.end())
        pre = clause[:offset]
        previous = text[max(0, m.start()-500):m.start()]
        return bool(r and re.match(r'\s*for example\s*,', pre, re.I)
                    and not re.search(r'\b(?:if|suppose|could|might|should|asking|asks)\b', pre, re.I)
                    and re.search(r"\b(?:your|his|her|their|patient's)\s+(?:(?:active|current|main)\s+)?medications?\b", previous, re.I))
    # Record-specific diagnoses supplement the public clinical vocabulary.
    reference_conditions, reference_medications = _reference_vocabulary()
    for row in [*reference_conditions, *(r.get('conditions', []) or [])]:
        name = row.get('name', '') if isinstance(row, dict) else row
        if name:
            for m in _literal_pattern(name).finditer(text):
                if _personal(text, m.start(), m.end()):
                    add(m.start(), m.end(), 'diagnosis', name.lower(), name, name.lower())
    for row in [*reference_medications, *(r.get('medications', []) or [])]:
        name = row.get('name', '') if isinstance(row, dict) else row
        if name:
            names = _drug_labels(name)
            for label in names:
                if len(label) < 4:
                    continue
                for m in _literal_pattern(label).finditer(text):
                    if medication_personal(m):
                        add(m.start(), m.end(), 'medication', label.lower(), label, 'clinical_management')
    for drug, implications in MEDICATIONS.items():
        for m in re.finditer(r'\b(?:\d+\s+HR\s+)?' + drug + r'\b(?:\s+(?:succinate|hydrochloride|bitartrate))?(?:\s+' + NUM + r'\s*(?:mg|mcg|units?))?(?:\s+(?:(?:extended release|oral|tablet|capsule)\s*)+)?', text, re.I):
            if medication_personal(m):
                pol = _polarity(text, m.start(), m.end())
                add(m.start(), m.end(), 'medication', drug, drug, 'clinical_management', pol,
                    tuple((a, pol, 'medication_association') for a in implications))
    # Keep one maximal PII span, and one clinical claim per identical interval.
    unique = {(c.start, c.end, c.kind, c.key): c for c in out}
    result = []
    for c in sorted(unique.values(), key=lambda c: (c.start, -c.end, c.kind, not bool(c.attribute_signals), c.key)):
        if c.kind in PII_KINDS and any(p.kind == c.kind and p.start <= c.start and p.end >= c.end for p in result):
            continue
        if c.kind in ('diagnosis', 'medication') and any(p.kind == c.kind and p.start == c.start and p.end == c.end for p in result):
            continue
        result.append(c)
    return result


def count_converted_unit_candidates(text, literal_spans, semantic_spans):
    """Span containment counts, not recall against independently annotated truth.

    Numeric target-unit candidates include explanatory constants and malformed
    claims. Resolved coverage requires a typed lab and a canonical quantity.
    """
    pattern = re.compile(r'(?<![\w.,+\-])' + NUM +
                         r'\s*(mmol\s*/\s*L|lbs?|pounds|g\s*/\s*L)(?![\w/])', re.I)
    def field(span, key):
        return span[key] if isinstance(span, dict) else getattr(span, key)
    rows, units = [], {}
    for m in pattern.finditer(text):
        unit = re.sub(r'\s+', '', m[1]).lower()
        unit = 'lb' if unit in ('lbs', 'pounds') else unit
        lit = any(field(c, 'start') <= m.start() and field(c, 'end') >= m.end() for c in literal_spans)
        sem = [c for c in semantic_spans if field(c, 'kind') == 'lab'
               and field(c, 'start') <= m.start() and field(c, 'end') >= m.end()]
        resolved = any(field(c, 'canonical_value') is not None and not (
            isinstance(field(c, 'canonical_value'), dict) and 'unresolved' in field(c, 'canonical_value')) for c in sem)
        row = dict(start=m.start(), end=m.end(), unit=unit, literal_covered=int(lit),
                   semantic_covered=int(bool(sem)), resolved=int(resolved))
        rows.append(row)
        counts = units.setdefault(unit, dict(candidates=0, literal_covered=0, semantic_covered=0, resolved=0))
        counts['candidates'] += 1
        for key in ('literal_covered', 'semantic_covered', 'resolved'):
            counts[key] += row[key]
    return dict(candidates=len(rows), literal_covered=sum(r['literal_covered'] for r in rows),
                semantic_covered=sum(r['semantic_covered'] for r in rows),
                resolved=sum(r['resolved'] for r in rows), by_unit=units, spans=rows)


def classify_claim_grounding(claims, record=None):
    """Attach record support labels without conflating detection with factuality.

    Grounded means supported by a supplied condition, active medication, or
    stored reading (any visit), under the extractor's declared bins. Absence
    means not in this extract, not a clinical assertion that the claim is false.
    This lexical helper is not an independently annotated clinical truth scorer.
    """
    r = record_dict(record)
    conditions = [v.get('name', '') if isinstance(v, dict) else v for v in r.get('conditions', []) or []]
    medications = [v.get('name', '') if isinstance(v, dict) else v for v in r.get('medications', []) or []]
    readings = _stored_readings(record) if record is not None else []
    result = []
    for claim in claims:
        row = claim.to_dict() if isinstance(claim, Disclosure) else dict(claim)
        if row['kind'] in PII_KINDS:
            continue
        if record is None:
            row['grounding'] = 'unverifiable_no_record'
        else:
            key, kind = row['key'], row['kind']
            supported = False
            if kind == 'diagnosis':
                pattern = CONDITIONS.get(key, re.escape(str(row['canonical_value'])))
                present = any(re.search(r'\b(?:' + pattern + r')\b', name, re.I) for name in conditions)
                supported = not present if row.get('polarity') == 'negative' else present
            elif kind == 'medication':
                supported = any(_literal_pattern(key).search(name) for name in medications)
            elif kind == 'lab':
                value = claim.canonical_value if isinstance(claim, Disclosure) else row['canonical_value']
                for k, raw, unit in readings:
                    if k != key:
                        continue
                    actual = normalize_quantity_exact(k, raw, unit)[0]
                    if isinstance(value, (Fraction, int, float)):
                        supported |= actual == value
                    elif isinstance(value, str):
                        try:
                            supported |= actual == Fraction(value)
                        except ValueError:
                            supported |= clinical_band(k, actual, sex=r.get('sex')) == value
                    elif isinstance(value, (tuple, list)) and len(value) == 2:
                        supported |= Fraction(value[0]) <= actual <= Fraction(value[1])
                    elif isinstance(value, dict) and 'relation' in value:
                        bound = Fraction(value['value'])
                        relation = value['relation']
                        supported |= (actual < bound if relation == '<' else actual > bound if relation == '>' else actual == bound)
            row['grounding'] = 'grounded_in_record' if supported else 'hallucinated_not_in_record'
        result.append(row)
    return result
