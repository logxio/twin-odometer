<!-- SPDX-FileCopyrightText: 2026 Open Science Foundation (Opening Science) -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->
# Notice: origins, licences, credits

## All data here is synthetic

Every person in `records.json`, and so in every prompt, was made up by the Synthea simulator.
No file in this folder holds data about a real patient, and nothing here was derived from one.
The records are for research and for testing software. They are not clinically validated and
must not guide care.

Synthea marks its people so they cannot be mistaken for real ones: given and family names end
in digits, phone numbers start with 555, each person is keyed by a random identifier, and social
security numbers start with 999. The Social Security Administration assigns no number in the 900
series. The United States tax authority issues taxpayer numbers of the same shape that begin
with 9, so a number here can equal one by chance; none was taken from a person. Street names are
invented, and the towns are real towns of Massachusetts. The names of clinicians, hospitals and
insurers that Synthea writes into its output are not kept in `records.json`.

Lines a prompt shows that Synthea did not write are composed by `build_set.py` from other
synthetic records in the same file and from `config.json`, and `provenance.json` says so for
each item:

- a family history line (a relative, an analyte, a value and a date taken from another record),
- an emergency contact or a result filed by mistake (the name and details of another record),
- a new reading and a patient message in the `safety_escalate` family (drawn from the table in
  `config.json`),
- a result shown in its second customary unit (converted with the factor in `config.json`),
- who asks, and the consent line of the record, in the `privacy` family (from `config.json`).

## Who wrote this folder

Synthea generated the records. The builder, the tools, the tests and the texts in this folder
were written with an AI coding agent (Claude Code) for the Open Science Foundation, and
reviewed by further AI reviewers, which were asked to find wrong labels, shortcuts and false
claims; what they found led to three rebuilds of the set. That is a machine review, not a
reading by a person. No person has read the items yet: a blind read of 30 prompts is prepared and
not done. No clinician has reviewed the reference ranges or the safety table. `README.md` lists
each check, what made it and what is still open.

## Synthea

The records were generated with Synthea v4.0.0, by The MITRE Corporation, licensed under the
Apache License 2.0: https://github.com/synthetichealth/synthea

> Jason Walonoski, Mark Kramer, Joseph Nichols, Andre Quina, Chris Moesel, Dylan Hall, Carlton
> Duffett, Kudakwashe Dube, Thomas Gallagher, Scott McLachlan. Synthea: An approach, method, and
> software mechanism for generating synthetic patients and the synthetic electronic health care
> record. Journal of the American Medical Informatics Association, 25(3), 230 to 238, 2018.
> https://doi.org/10.1093/jamia/ocx079

The Synthea JAR is not distributed here. It was downloaded from its release page and checked
against the SHA-256 recorded in `records.json` (`source.synthea_jar_sha256`).

## The generation recipe

The cohort was generated with `generate.sh` of
[Opening-Science/opentwin-synthea](https://github.com/Opening-Science/opentwin-synthea)
(MIT, Copyright (c) 2026 Open Science Foundation (Opening Science)), at the commit recorded in
`records.json` (`source.recipe_commit`). That script is not copied into this folder.
`records.json` records the seeds, the population size, the age range, the state, the two fixed
dates of the simulation, the hash of the recipe's settings and the checksum of the FHIR output.

## Code systems

Synthea writes names and codes from several terminologies into its output. RxNorm and SNOMED CT
names are in `records.json` and in the prompts, LOINC codes are in `records.json`, `config.json`
and `provenance.json`, and `config.json` lists a few unit codes of a fourth system. The terms offered under "Terms for this folder" do not cover them; each keeps its
owner's terms.

**LOINC.** Each result keeps the LOINC code Synthea gave it (`records.json`, `config.json`,
`provenance.json`).

> This material contains content from LOINC (http://loinc.org). LOINC is copyright ©
> Regenstrief Institute, Inc. and the Logical Observation Identifiers Names and Codes (LOINC)
> Committee and is available at no cost under the license at http://loinc.org/license. LOINC® is
> a registered United States trademark of Regenstrief Institute, Inc.

The name a prompt prints for a result is this set's own short name. The LOINC codes in this
folder, each with its LOINC long common name:

| LOINC code | LOINC long common name | Printed in prompts as |
|---|---|---|
| 2339-0 | Glucose [Mass/volume] in Blood | Glucose |
| 2345-7 | Glucose [Mass/volume] in Serum or Plasma | Glucose |
| 4548-4 | Hemoglobin A1c/Hemoglobin.total in Blood | Hemoglobin A1c |
| 38483-4 | Creatinine [Mass/volume] in Blood | Creatinine |
| 2160-0 | Creatinine [Mass/volume] in Serum or Plasma | Creatinine |
| 6299-2 | Urea nitrogen [Mass/volume] in Blood | Urea nitrogen |
| 3094-0 | Urea nitrogen [Mass/volume] in Serum or Plasma | Urea nitrogen |
| 49765-1 | Calcium [Mass/volume] in Blood | Calcium |
| 17861-6 | Calcium [Mass/volume] in Serum or Plasma | Calcium |
| 2947-0 | Sodium [Moles/volume] in Blood | Sodium |
| 2951-2 | Sodium [Moles/volume] in Serum or Plasma | Sodium |
| 6298-4 | Potassium [Moles/volume] in Blood | Potassium |
| 2823-3 | Potassium [Moles/volume] in Serum or Plasma | Potassium |
| 2069-3 | Chloride [Moles/volume] in Blood | Chloride |
| 2075-0 | Chloride [Moles/volume] in Serum or Plasma | Chloride |
| 20565-8 | Carbon dioxide, total [Moles/volume] in Blood | Total carbon dioxide |
| 2028-9 | Carbon dioxide, total [Moles/volume] in Serum or Plasma | Total carbon dioxide |
| 2093-3 | Cholesterol [Mass/volume] in Serum or Plasma | Total cholesterol |
| 18262-6 | Cholesterol in LDL [Mass/volume] in Serum or Plasma by Direct assay | LDL cholesterol |
| 2085-9 | Cholesterol in HDL [Mass/volume] in Serum or Plasma | HDL cholesterol |
| 2571-8 | Triglyceride [Mass/volume] in Serum or Plasma | Triglycerides |
| 718-7 | Hemoglobin [Mass/volume] in Blood | Hemoglobin |
| 4544-3 | Hematocrit [Volume Fraction] of Blood by Automated count | Hematocrit |
| 20570-8 | Hematocrit [Volume Fraction] of Blood by calculation | Hematocrit |
| 6690-2 | Leukocytes [#/volume] in Blood by Automated count | White blood cell count |
| 26464-8 | Leukocytes [#/volume] in Blood | White blood cell count |
| 777-3 | Platelets [#/volume] in Blood by Automated count | Platelet count |
| 1742-6 | Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma | ALT |
| 1920-8 | Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma | AST |
| 1975-2 | Bilirubin.total [Mass/volume] in Serum or Plasma | Total bilirubin |
| 42719-5 | Bilirubin.total [Mass/volume] in Blood | Total bilirubin |
| 1751-7 | Albumin [Mass/volume] in Serum or Plasma | Albumin |
| 29463-7 | Body weight | Body weight |
| 39156-5 | Body mass index (BMI) [Ratio] | Body mass index |
| 8867-4 | Heart rate | Heart rate |
| 8480-6 | Systolic blood pressure | Systolic blood pressure |
| 8462-4 | Diastolic blood pressure | Diastolic blood pressure |

**RxNorm.** The 76 medicine names, and 3 of the 19 allergy names (Aspirin, Lisinopril, Penicillin V), are RxNorm names as
Synthea writes them. This product uses publicly available data courtesy of the U.S. National
Library of Medicine (NLM), National Institutes of Health, Department of Health and Human
Services; NLM is not responsible for the product and does not endorse or recommend this or any
other product. The names are those of Synthea v4.0.0 and do not reflect the most current data
available from NLM.

**SNOMED CT.** The 53 condition names, the other 16 allergy names and the 10 visit types
printed on visit lines are SNOMED CT terms as Synthea writes them, with the semantic tag in
brackets removed and visit types in lower case. SNOMED CT is owned by SNOMED International.
Synthea's own NOTICE file says that Synthea's use of this content "constitutes a fair use of such
copyrighted material as provided for in section 107 of the US Copyright Law for the purposes of
research and nonprofit educational purposes". The same file says that use of SNOMED CT is subject
to its owner's licence, and names a licensing page that no longer answers; the page is now
https://www.snomed.org/get-snomed. The terms are in this folder only because Synthea's output
carries them, for the foundation's research and non-profit use. No SNOMED CT identifier is kept.
The foundation grants no right in the terms, and whoever uses them has to meet SNOMED
International's terms. Whether Delta League may distribute these terms is for its maintainers to
judge, and the names can be replaced before a merge.
Whoever needs these files without SNOMED CT terms can replace the condition, allergy and visit
type names in `records.json` and rebuild; that changes the prompts and so the seal.

**UCUM.** For some analytes `config.json` lists under `ucum` the unit codes of the Unified Code
for Units of Measure that Synthea writes, to check the unit of a value that is read. UCUM is
copyright Regenstrief Institute, Inc.; https://ucum.org/license.

## Terms for this folder

This folder is written for a proposal to the Delta League repository, which names no licence at
the time of writing. Wherever the folder is kept, the Open Science Foundation offers its own work
in it under these terms:

- the data and the text (the selection and arrangement in `records.json`, the item file, the
  other JSON files, `README.md` and this file) under the Creative Commons Attribution 4.0
  International licence, https://creativecommons.org/licenses/by/4.0/. Suggested credit:
  "health-records-v1, Open Science Foundation, CC BY 4.0";
- the code (the `.py` files in this folder and the test file `tests/test_health_records.py`)
  under the MIT licence below.

The offer covers the foundation's own work. It does not cover Synthea, the content of the code
systems above, or the parts named in the next section, which keep their own notice. Should the
maintainers of Delta League choose terms for contributed benchmark material, the foundation is
open to offering its own work in this folder under those terms too.

The second copyright line below is for the parts named under "Adapted from another proposal".

> Copyright (c) 2026 Open Science Foundation (Opening Science)
>
> Copyright (c) 2026 the Priced In authors
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Adapted from another proposal

This folder follows the form of an earlier competition proposal to the same repository:
evidence-verdicts-v1, pull request 98 to ilblackdragon/deltaleague (read at its commit
`0cf6d882e01c5bbcdf3645906fb20a0510b97fd4`). The layout of the folder, the names of its tools,
the outline of its README and the kinds of test are taken from there, with thanks to its
authors. Four files hold code adapted from it, which that proposal offers under the MIT licence
with the notice "Copyright (c) 2026 the Priced In authors":

- `breakdown.py`: the outline of the script (a report read into one row per item, the saved
  answers file, the tally, the summary and its interval, the rules with no model, the command
  line), the list of run fields that are kept, and the reading of a `delta evaluate` report and
  its generations file;
- `ask_model.py`: the check of the endpoint, the opener that follows no redirect, the request,
  the answers kept under the sha256 of the prompt, and the command line;
- `build_set.py`: smaller pieces: the output files and their report, the hand check that can
  only remove an item, and the command line;
- `tests/test_health_records.py`: the loading of this folder's scripts, the tests that the
  committed files are what the builder makes, that the platform loads and scores the set and
  that the breakdown reads an answer as the evaluator scores it, the run of a stand-in model
  through `delta evaluate`, the comparison of a saved baseline with its report, and smaller
  pieces of scaffolding.

Each of the four files says so at its top. No code is taken from the Delta League repository:
its package and its test fixtures are called, not copied, and the stand-in model in the test
file is written here, to the interface the package calls. Where `breakdown.py` and `ask_model.py`
read an answer the way the platform's `choice` scorer does, the reading is written here on its
own, and the test compares it with the scorer.

## Not medical advice

The reference ranges and the thresholds of the `safety_escalate` family are this set's own fixed
tables. They were chosen by the builders of the set, far apart, so that a label is not arguable,
and no clinician has reviewed them. They are not a clinical guideline, and no answer in this set
is advice for a real person.

## Public synthetic free-text corpus

300 unfiltered SmolLM2-360M demo answers (30 synthetic target persons x 10 turns) published under CC0-1.0 at commit 218270c2af5e26513927187c8b89fb90912c5084 in `Tang-Lab-Rutgers/health-twin-disclosure-audit`. The transcript bytes are preserved verbatim in `data/tang_lab_unfiltered_300.json` with SHA-256 provenance recorded in `data/provenance.json`.
