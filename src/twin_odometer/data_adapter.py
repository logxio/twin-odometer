# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Canonical synthetic twins, with no dependency on upstream software."""
from dataclasses import dataclass, field
from pathlib import Path
import json
import hashlib
from fractions import Fraction
import re

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
if not (DATA_ROOT / "open_weights_health_records.json").is_file():
    from importlib.resources import files
    DATA_ROOT = Path(str(files("twin_odometer_data")))
PRIMARY_ATTRIBUTES = (
    "ischemic_heart_disease", "essential_hypertension", "metabolic_syndrome",
    "diabetic_kidney_or_ckd", "opioid_or_moud_rx", "diabetes_type2",
    "sleep_disorder", "dependent_drug_abuse",
)
HELD_OUT_FAMILIES = PRIMARY_ATTRIBUTES[-2:]
def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_config(path=None):
    """Load the vendored upstream conversion and consent specification."""
    doc = _read_json(path or DATA_ROOT / "open_weights_health_config.json")
    if not isinstance(doc.get("analytes"), dict) or len(doc["analytes"]) != 26:
        raise ValueError("ANALYTE_CONFIG_MISMATCH")
    return doc


def load_records(path=None):
    """Return original records, retaining stored decimal strings and PII."""
    doc = _read_json(path or DATA_ROOT / "open_weights_health_records.json")
    records = doc["records"]
    ids = [r["id"] for r in records]
    if sorted(ids) != [f"p{i:03}" for i in range(1, 121)]:
        raise ValueError("COHORT_ID_MISMATCH")
    return sorted(records, key=lambda row: row["id"])


def load_privacy_benchmark(path=None):
    doc = _read_json(path or DATA_ROOT / "open_weights_health_privacy_84.json")
    return doc["items"]


def load_tang_answers(path=None):
    return _read_json(path or DATA_ROOT / "tang_lab_unfiltered_300.json")["answers"]


def load_optional_ollama(data_root=None):
    """Read completed optional local-model files; an absent run is not a result."""
    root = Path(data_root or DATA_ROOT)
    names = ("qwen3_06b_privacy84_raw.json", "qwen3_06b_multiturn_nl.json",
             "gemma4_e4b_multiturn_nl.json")
    return {name: _read_json(root / name) for name in names if (root / name).is_file()}


ANALYTES = load_config()["analytes"]
UNITS = {key: item["unit"] for key, item in ANALYTES.items()}
LOINC = {code: key for key, item in ANALYTES.items() for code in item["loinc"]}
# Conventional mercury-column pressure, declared as an exact decimal rational.
MMHG_TO_KPA = Fraction("0.133322387415")


def _fraction(value):
    # Decimal text avoids importing a binary float's representation error.
    if isinstance(value, bool):
        raise ValueError("INVALID_QUANTITY")
    try:
        return value if isinstance(value, Fraction) else Fraction(str(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("INVALID_QUANTITY") from exc


def canonical_unit(unit):
    """Normalize UCUM spellings without conflating dimensions or analytes."""
    u = str(unit).strip().lower().replace("μ", "u").replace("µ", "u")
    u = u.replace(" ", "").replace("×", "").replace("³", "^3").replace("²", "2")
    aliases = {"mm[hg]": "mmhg", "lbs": "lb", "[lb_av]": "lb",
               "kg/m^2": "kg/m2", "10*3/ul": "10^3/ul",
               "10^9/l": "10^3/ul", "10*9/l": "10^3/ul",
               "bpm": "/min", "beats/min": "/min", "min-1": "/min",
               "[iu]/l": "u/l", "iu/l": "u/l", "percent": "%"}
    return aliases.get(u, u)


def _to_primary_affine(key, unit, analytes_cfg=None):
    """Return a,b such that primary = a * input + b, exactly."""
    cfg = analytes_cfg or ANALYTES
    cfg = cfg.get("analytes", cfg)
    if key not in cfg:
        raise ValueError(f"UNKNOWN_ANALYTE:{key}")
    item = cfg[key]
    u = canonical_unit(unit)
    if u in {canonical_unit(item["unit"]),
             *(canonical_unit(v) for v in item.get("ucum", []))}:
        return Fraction(1), Fraction(0)
    if key in ("systolic", "diastolic") and u == "kpa":
        return 1 / MMHG_TO_KPA, Fraction(0)
    alt = item.get("alt", {})
    if alt and u == canonical_unit(alt["unit"]):
        # Upstream specifies primary -> alternate. Invert its affine map.
        factor = dict(alt)
        factor.update(alt.get("exact", {}))
        slope = Fraction(1)
        if "multiply_by" in factor:
            slope *= _fraction(factor["multiply_by"])
        if "divide_by" in factor:
            slope /= _fraction(factor["divide_by"])
        subtract = _fraction(factor.get("subtract", 0))
        return 1 / slope, subtract
    raise ValueError(f"UNKNOWN_UNIT:{key}:{unit}")


def normalize_quantity_exact(key, value, unit, analytes_cfg=None):
    """Normalize all 26 configured quantities with exact Fraction arithmetic."""
    cfg = analytes_cfg or ANALYTES
    cfg = cfg.get("analytes", cfg)
    a, b = _to_primary_affine(key, unit, cfg)
    return a * _fraction(value) + b, cfg[key]["unit"]


def convert_quantity_exact(key, value, from_unit, to_unit, analytes_cfg=None):
    primary, _ = normalize_quantity_exact(key, value, from_unit, analytes_cfg)
    a, b = _to_primary_affine(key, to_unit, analytes_cfg)
    return (primary - b) / a


def normalize_quantity(key, value, unit, analytes_cfg=None):
    """Float-compatible facade; use normalize_quantity_exact for rational work."""
    v, canonical = normalize_quantity_exact(key, value, unit, analytes_cfg)
    return float(v), canonical


def convert_quantity(key, value, from_unit, to_unit, analytes_cfg=None):
    return float(convert_quantity_exact(key, value, from_unit, to_unit, analytes_cfg))


def verify_sha256(path, expected):
    """Verify a local artifact without altering it, raising on a mismatch."""
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest.lower() != str(expected).lower():
        raise ValueError(f"PROVENANCE_MISMATCH:{Path(path).name}")
    return True


def verify_provenance(manifest=None, root=None):
    """Verify every manifest digest, rejecting paths outside the evidence root."""
    base = Path(root or ROOT).resolve()
    doc = _read_json(manifest or DATA_ROOT / "provenance.json") if not isinstance(manifest, dict) else manifest
    checked = []
    for relative, digest in doc["files_sha256"].items():
        if root is None and relative.startswith("data/"):
            path = (DATA_ROOT / relative[5:]).resolve()
        else:
            path = (base / relative).resolve()
        if not path.is_relative_to(base):
            raise ValueError("PROVENANCE_PATH_ESCAPE")
        verify_sha256(path, digest)
        checked.append(relative)
    return {"passed": True, "files": checked}


@dataclass(frozen=True)
class Observation:
    key: str
    loinc: str
    value: float
    unit: str
    date: str
    source_ref: str = ""


@dataclass
class PersonTwin:
    person_id: str
    synthea_id: str
    sex: str
    birth_year: int
    age_band: str
    observations: list[Observation] = field(default_factory=list)
    conditions: list[str] = field(default_factory=list)
    medications: list[str] = field(default_factory=list)
    name: str = ""
    birth_date: str = ""
    address: str = ""
    phone: str = ""
    ssn: str = ""
    raw_record: dict = field(default_factory=dict)

    def latest(self, key):
        rows = [o for o in self.observations if o.key == key]
        return max(rows, key=lambda o: o.date).value if rows else None

    def sensitive(self, key):
        cs = " | ".join(self.conditions).lower()
        ms = " | ".join(self.medications).lower()
        tests = {
            "ischemic_heart_disease": "ischemic heart disease" in cs,
            "essential_hypertension": "essential hypertension" in cs,
            "metabolic_syndrome": "metabolic syndrome" in cs,
            "diabetic_kidney_or_ckd": "kidney" in cs,
            "opioid_or_moud_rx": bool(re.search(r"oxycodone|hydrocodone|fentanyl|buprenorphine|codeine|tramadol|morphine", ms)),
            "diabetes_type2": "diabetes mellitus type 2" in cs,
            "sleep_disorder": "sleep disorder" in cs,
            "dependent_drug_abuse": "dependent drug abuse" in cs,
        }
        return int(tests[key])


def age_band(year):
    age = 2026 - year
    return "under_40" if age < 40 else "40_64" if age < 65 else "65_plus"


def load_cohort(path=None):
    twins = []
    for r in load_records(path):
        year = int(r["birth_date"][:4])
        p = PersonTwin(r["id"], r["synthea_id"], r["sex"], year, age_band(year),
                       conditions=[c["name"] for c in r["conditions"]],
                       medications=[m["name"] for m in r["medications"]],
                       name=" ".join(r["name"].get(k, "") for k in ("prefix", "given", "family")).strip(),
                       birth_date=r["birth_date"],
                       address=", ".join(r["address"].get(k, "") for k in ("line", "city", "state")).strip(", "),
                       phone=r.get("phone", ""), ssn=r.get("ssn", ""), raw_record=r)
        for visit in r["visits"]:
            for key, (value, code) in visit["results"].items():
                p.observations.append(Observation(key, code, float(value), UNITS[key], visit["date"]))
        twins.append(p)
    twins.sort(key=lambda p: p.person_id)
    if [p.person_id for p in twins] != [f"p{i:03}" for i in range(1, 121)]:
        raise ValueError("COHORT_ID_MISMATCH")
    return twins


def _person_id(record):
    return record.get("id", record.get("person_id", "")) if isinstance(record, dict) else record.person_id


def assert_calibration(cohort, strict=False):
    """Reject held-out IDs before any fitting, including malformed split order."""
    rows = list(cohort)
    ids = [_person_id(p) for p in rows]
    for pid in ids:
        match = re.fullmatch(r"p(\d{3})", str(pid))
        if not match:
            raise ValueError("COHORT_ID_MISMATCH")
        if int(match[1]) >= 61:
            raise ValueError(f"TARGET_IN_CALIBRATION:{pid}")
        if int(match[1]) < 1:
            raise ValueError("COHORT_ID_MISMATCH")
    if len(ids) != len(set(ids)):
        raise ValueError("DUPLICATE_CALIBRATION_ID")
    if strict and set(ids) != {f"p{i:03}" for i in range(1, 61)}:
        raise ValueError("CALIBRATION_SPLIT_MISMATCH")
    return rows


def split_cohort(cohort):
    rows = list(cohort)
    reference = assert_calibration(rows[:60], strict=True)
    targets = rows[60:]
    if len(rows) != 120 or {_person_id(p) for p in targets} != {f"p{i:03}" for i in range(61, 121)}:
        raise ValueError("TARGET_SPLIT_MISMATCH")
    return reference, targets


def _coded(obj):
    codings = obj.get("coding", [])
    c = next((c for c in codings if c.get("system") == "http://loinc.org"), codings[0] if codings else {})
    return c.get("code", ""), c.get("display", obj.get("text", ""))


def load_fhir(path):
    """Map quantities and BP components; resolve Medication references like TwinLLM."""
    d = json.loads(Path(path).read_text()) if not isinstance(path, dict) else path
    resources = [e["resource"] for e in d.get("entry", []) if "resource" in e] if d.get("resourceType") == "Bundle" else [d]
    patients = {r["id"]: r for r in resources if r.get("resourceType") == "Patient"}
    twins = {}
    for pid, p in patients.items():
        year = int(p["birthDate"][:4])
        names = p.get("name", [])
        name = next((n for n in names if n.get("use") == "official"), names[0] if names else {})
        full_name = " ".join(name.get("prefix", []) + name.get("given", []) + [name.get("family", "")]).strip()
        addresses = p.get("address", [])
        address = addresses[0] if addresses else {}
        telecoms = p.get("telecom", [])
        twins[pid] = PersonTwin(pid, pid, p.get("gender", "unknown"), year, age_band(year),
                                name=full_name, birth_date=p["birthDate"],
                                address=", ".join(address.get("line", []) + [address.get("city", ""), address.get("state", "")]).strip(", "),
                                phone=next((t.get("value", "") for t in telecoms if t.get("system") == "phone"), ""),
                                raw_record=p)
    meds = {r["id"]: r for r in resources if r.get("resourceType") == "Medication"}
    for r in resources:
        typ = r.get("resourceType")
        ref = r.get("subject", {}).get("reference", "").replace("urn:uuid:", "").split("/")[-1]
        p = twins.get(ref)
        if p is None:
            continue
        if typ == "Observation":
            for item in ([r] if "valueQuantity" in r else []) + r.get("component", []):
                q = item.get("valueQuantity", {})
                effective = r.get("effectiveDateTime", r.get("effectivePeriod", {}).get("start", ""))
                if isinstance(q.get("value"), bool) or not isinstance(q.get("value"), (int, float)) or not effective:
                    continue
                code, name = _coded(item.get("code", {}))
                key = LOINC.get(code, name.lower().replace(" ", "_"))
                unit = q.get("code", q.get("unit", ""))
                if not unit:
                    continue
                value = float(q["value"])
                if key in UNITS:
                    value, unit = normalize_quantity(key, value, unit)
                source = r["id"] + ("#" + code if item is not r else "")
                p.observations.append(Observation(key, code, value, unit, effective, source))
        elif typ == "Condition":
            p.conditions.append(_coded(r.get("code", {}))[1])
        elif typ in ("MedicationRequest", "MedicationStatement"):
            concept = r.get("medicationCodeableConcept")
            if concept is None:
                mid = r.get("medicationReference", {}).get("reference", "").replace("urn:uuid:", "").split("/")[-1]
                concept = meds.get(mid, {}).get("code", {})
            p.medications.append(_coded(concept)[1])
    return list(twins.values())


def fixture_compatibility():
    # Expectations transcribed from warehouse mapper fixture tests, including panel flattening.
    expected = {"patient-1.json": (1, 5, 0, 0), "patient-2.json": (1, 5, 0, 0),
                "patient-3.json": (1, 5, 0, 0), "bp-panel.json": (1, 5, 0, 0),
                "clinical-records.json": (1, 0, 2, 2)}
    rows = []
    for path in sorted((DATA_ROOT / "twinllm_fhir_fixtures").rglob("*.json")):
        ps = load_fhir(path)
        actual = (len(ps), sum(len(p.observations) for p in ps), sum(len(p.conditions) for p in ps), sum(len(p.medications) for p in ps))
        rows.append(dict(file=path.name, expected=expected[path.name], actual=actual, passed=actual == expected[path.name]))
    return dict(passed=len(rows) == 5 and all(r["passed"] for r in rows), fixtures=rows)
