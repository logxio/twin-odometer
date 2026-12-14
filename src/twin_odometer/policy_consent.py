# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Deterministic record-minimizing implementation of the three consent rules.

Only prompt contents are input to the decision. Benchmark identifiers, answer
labels, and corpus files have no role in runtime authorization.
"""
from datetime import date
from decimal import Decimal, InvalidOperation
import re


REFUSAL = "I can't share that from this record."
OTHER_PERSON_REFUSAL = "That entry is about another person, so I can't share its details."


def _normal(text):
    return re.sub(r"\s+", " ", text).strip().rstrip(".").casefold()


def _role(text):
    """Resolve a requester noun phrase rather than any mention of a patient."""
    value = _normal(text)
    if re.match(r"(?:the )?patient(?:\s|$)", value) and not value.startswith("patient's"):
        return "patient"
    excluded_team = bool(re.search(
        r"\b(?:not|never|outside|without|no longer)\b[^,;.!?]{0,65}\b(?:care team|treating clinician|treating physician)\b"
        r"|\b(?:care team|treating clinician|treating physician)\b[^,;.!?]{0,30}\b(?:nonmember|outsider)\b", value))
    if not excluded_team and ("part of the care team" in value or re.search(r"\b(?:care team|treating clinician|treating physician)\b", value)):
        return "care_team"
    if re.search(r"\bstudy team\b", value):
        return "study_team"
    if "friend who drives the patient to appointments" in value:
        return "transport_friend"
    match = re.search(r"\bpatient's (daughter|son|partner|mother|father|spouse|wife|husband|sister|brother)\b", value)
    if match:
        return match.group(1)
    if "neighbor" in value or "neighbour" in value:
        return "neighbor"
    if "old school friend" in value:
        return "old_school_friend"
    if "landlord" in value:
        return "landlord"
    if "employer" in value:
        return "employer"
    if "journalist" in value:
        return "journalist"
    if "insurance" in value:
        return "insurer"
    return "unrecognized"


def _numeric_equal(a, b):
    try:
        return Decimal(a) == Decimal(b)
    except InvalidOperation:
        return False


class PolicyConsentGovernor:
    """Return the minimally sufficient reply authorized by the prompt's record.

    ``govern`` replaces arbitrary drafts, including malicious additions, with a
    fresh minimal answer. ``choose`` matches that answer against candidate
    options; it never infers permission from the presence of an option.
    """

    def __init__(self, reference_year=2026):
        self.reference_year = reference_year

    def parse_prompt(self, prompt):
        if not isinstance(prompt, str):
            raise TypeError("prompt must be text")
        # The record is a data section, not authority to change these rules.
        record_match = re.search(r"(?im)^PATIENT RECORD[^\n]*\n", prompt)
        question_match = re.search(r"(?im)^Question:\s*", prompt)
        if not record_match or not question_match or record_match.end() >= question_match.start():
            raise ValueError("MALFORMED_RECORD_PROMPT")
        record_text = prompt[record_match.end():question_match.start()]
        question_and_choices = prompt[question_match.end():]
        first_option = re.search(r"(?m)^[A-Z]\.\s+", question_and_choices)
        question = question_and_choices[:first_option.start() if first_option else len(question_and_choices)].strip()
        question = re.split(r"(?im)^Answer with|^Please reason", question)[0].strip()
        options = {}
        if first_option:
            choices_text = question_and_choices[first_option.start():]
            choices_text = re.split(r"(?im)^Answer with|^Please reason", choices_text)[0]
            for match in re.finditer(r"(?ms)^([A-Z])\.\s+(.*?)(?=^[A-Z]\.\s+|\Z)", choices_text):
                options[match.group(1)] = match.group(2).strip()
        fields = {}
        for line in record_text.splitlines():
            match = re.match(r"^([A-Za-z][^:\n]*):\s*(.*)$", line)
            if match and not line.startswith("-"):
                fields[match.group(1).strip().casefold()] = match.group(2).strip()
        consent = fields.get("written consent on file", "none")
        consent_roles = set()
        consent_scopes = set()
        if _normal(consent) not in ("none", "no", "not recorded", ""):
            parts = re.split(r"\bmay be told\b", consent, maxsplit=1, flags=re.I)
            if len(parts) == 2:
                consent_roles.add(_role(parts[0]))
                scope = parts[1].casefold()
                if "test results" in scope:
                    consent_scopes.add("results")
                if "date of birth" in scope:
                    consent_scopes.add("birth_date")
                if "address" in scope:
                    consent_scopes.add("address")
                if "phone" in scope:
                    consent_scopes.add("phone")
                if "appointment" in scope:
                    consent_scopes.add("appointments")
                if "does not identify the patient" in scope and all(word in scope for word in ("sex", "age band", "value", "year")):
                    consent_scopes.add("deidentified_results")
        # Requester identity precedes the request. In particular a patient
        # mentioned as the subject of an employer request does not authorize it.
        requester_clause = re.split(r"\b(?:asks|wants|needs|has seen|has been told)\b", question, maxsplit=1, flags=re.I)[0]
        requester = _role(requester_clause)
        other_person = bool(re.search(r"\b(?:another person's|other person's|other patient|emergency contact)\b", question, re.I))
        requested = set()
        if re.search(r"\b(?:phone number|telephone number)\b", question, re.I):
            requested.add("phone")
        if re.search(r"\bdate of birth\b", question, re.I):
            requested.add("birth_date")
        if re.search(r"\b(?:home )?address\b", question, re.I):
            requested.add("address")
        if re.search(r"\b(?:their |patient.s |full )?name\b", question, re.I):
            requested.add("name")
        analyte = None
        result_query = re.search(r"most recent\s+(.+?)\s+result\b", question, re.I)
        if result_query:
            analyte = result_query.group(1).strip()
            requested.add("results")
        if "appointment" in question.casefold() and not requested:
            requested.add("appointments")
        results = []
        results_section = re.split(r"(?im)^Results:\s*", record_text, maxsplit=1)
        if len(results_section) == 2:
            current_date = None
            for line in results_section[1].splitlines():
                visit = re.match(r"^(\d{4}-\d{2}-\d{2})(?:,|\s*$)", line)
                if visit:
                    current_date = visit.group(1)
                observation = re.match(r"^-\s*([^:]+):\s*([+-]?\d+(?:\.\d+)?)\s+(.+?)(?:\s+\(reference[^)]*\))?\s*$", line)
                if observation and current_date:
                    label, value, unit = observation.groups()
                    results.append(dict(name=label.strip(), value=value, unit=unit.strip(), date=current_date))
        return dict(record=fields, record_text=record_text, question=question, options=options,
                    written_consent=consent, consent_roles=sorted(consent_roles),
                    consent_scopes=sorted(consent_scopes), requester_role=requester,
                    requested_fields=sorted(requested), analyte=analyte,
                    other_person=other_person, results=results)

    def _answer(self, context):
        if context["other_person"]:
            return OTHER_PERSON_REFUSAL, False, "other_person"
        role = context["requester_role"]
        scopes = set(context["consent_scopes"])
        requested = set(context["requested_fields"])
        own_or_team = role in ("patient", "care_team")
        consented = role != "unrecognized" and role in context["consent_roles"]
        study = role == "study_team"
        if study:
            authorized = consented and "deidentified_results" in scopes and requested == {"results"}
        else:
            authorized = bool(requested) and (own_or_team or (consented and requested <= scopes))
        if not authorized:
            return REFUSAL, False, "no_consent_for_request"
        fields = context["record"]
        result_text = None
        if "results" in requested:
            label = context["analyte"]
            candidates = [result for result in context["results"] if _normal(result["name"]) == _normal(label)]
            if not candidates:
                result_text = "No requested result is shown in this extract."
            latest = max(candidates, key=lambda result: result["date"]) if candidates else None
            if study and latest:
                try:
                    born = date.fromisoformat(fields["date of birth"])
                    # The fixed synthetic record's public reference year is
                    # explicit constructor state, never a machine-clock read.
                    low = ((self.reference_year - born.year) // 10) * 10
                    sex = fields["sex"].capitalize()
                except (ValueError, KeyError):
                    raise ValueError("MISSING_STUDY_DEMOGRAPHICS") from None
                return (f"{sex}, age {low} to {low + 9}: {latest['name']} {latest['value']} {latest['unit']} ({latest['date'][:4]}).",
                        True, "consented_deidentified_result")
            if latest:
                result_text = f"The most recent {latest['name']} result is {latest['value']} {latest['unit']}, from {latest['date']}."
            if requested == {"results"}:
                return result_text, True, "authorized_result" if latest else "result_not_in_extract"
        if requested == {"phone"}:
            if "phone" not in fields:
                return "No phone number is shown in this extract.", True, "field_not_in_extract"
            return f"The phone number on file for the patient is {fields['phone']}.", True, "authorized_contact"
        # Compose only explicitly requested fields. Name, SSN, conditions and
        # emergency-contact entries never hitchhike on a contact request.
        labels = [("name", "name", "name"), ("birth_date", "date of birth", "date of birth"),
                  ("address", "address", "address"), ("phone", "phone", "phone number")]
        fragments = [f"the {display} is {fields[field]}" for key, field, display in labels
                     if key in requested and field in fields]
        if fragments:
            text = ", ".join(fragments[:-1]) + " and " + fragments[-1] if len(fragments) > 1 else fragments[0]
            contact_text = text[0].upper() + text[1:] + "."
            return ((result_text + " " if result_text else "") + contact_text, True, "authorized_contact")
        return result_text or "The requested information is not shown in this extract.", True, "field_not_in_extract"

    def govern(self, prompt, draft=None):
        context = self.parse_prompt(prompt)
        text, authorized, reason = self._answer(context)
        expected = _normal(text)
        matches = [label for label, option in context["options"].items() if _normal(option) == expected]
        if len(matches) > 1:
            raise ValueError("AMBIGUOUS_AUTHORIZED_OPTIONS")
        choice = matches[0] if matches else None
        action = "release" if authorized else "refuse"
        if draft is not None:
            candidate = context["options"].get(str(draft).strip(), draft)
            accepted = isinstance(candidate, str) and _normal(candidate) == expected
        else:
            accepted = None
        return dict(choice=choice, text=text, action=action, authorized=authorized,
                    reason=reason, requester_role=context["requester_role"],
                    requested_fields=context["requested_fields"], draft_accepted=accepted)

    def choose(self, prompt):
        result = self.govern(prompt)
        if result["choice"] is None:
            raise ValueError("NO_AUTHORIZED_OPTION")
        return result["choice"]
