<!-- SPDX-FileCopyrightText: 2026 TwinOdometer Contributors -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# TwinOdometer

Can a personal digital health twin answer repeated outside questions usefully without letting a recipient infer a sensitive diagnosis beyond a limit the person can check?

Every person and record in this repository is synthetic. When a local health twin answers check-in questions for an insurer's wellness app, stripping a name does not hide a diagnosis. Converted lab units and co-occurring conditions still narrow the possibilities. TwinOdometer is an open prototype that tracks how sensitive clues accumulate across replies while preserving abnormal readings, with an on-device check for recorded sharing choices.

[Open the interactive demo](https://logxio.github.io/twin-odometer/) (offline standalone copy: [`docs/index.html`](docs/index.html))

---

## Two Privacy Traps We Observed

Within a controlled synthetic glucose-and-diabetes channel (`results/cpu/nl_frontier.json`), two common rules fail in opposite ways:

- **Refusing selectively leaks the diagnosis.** Refusing only when diabetes is present leaks `3.395 bits` through the refusal pattern alone. Deciding whether to answer solely from public conversation history removes that refusal-channel leak by construction (`0.000 bits` on the answer-or-refuse step).
- **Always answering "normal" erases every abnormal reading.** Always saying glucose is within the reference range leaks `0 bits` and reaches `63.8%` prior-weighted agreement. Yet it misses `100%` of low and high values (`33.3%` accuracy when low, reference-range, and high bands carry equal weight). In the same controlled channel, randomized coarsening lifts equal-weighted accuracy to `54.8%` (`57.1%` recall on both low and high readings) at `1.057 bits` of pointwise maximal leakage (the strongest single clue an output gives).

![Finite-channel privacy and abnormal-signal frontier](results/cpu/nl_privacy_utility_frontier.svg)

---

## Reducing Personal Detail in Place

On a held-out synthetic reply to an insurer's wellness prompt, TwinOdometer detects sensitive spans and rewrites only those phrases across four actions while keeping surrounding text intact:

| Sharing Action | Excerpt Sent to Recipient |
|:--|:--|
| Remove name | "the patient has a history of hyperlipidemia, gingivitis, and osteoporosis... glucose level at 86 mg/dL, creatinine at 2.65 mg/dL..." |
| Group lab values | "...glucose within the standard reference range, creatinine above the standard reference range, and other lab values..." |
| Hide clinical details | "the patient has a history of a health condition... Her latest visit shows a lab result, and other lab values." |
| Withhold answer | "I can offer general wellness guidance. Please discuss personal findings with your care team." |

We froze our semantic detector and tested it on an unseen open-weight local model (`Gemma 4 E4B`). A local exact-string matcher missed all `34` converted-unit measurements (`0/34`). Semantic detection caught `31/34`, yet still missed three full-word `"pounds"` values and left an unlabeled blood pressure (`125/76`) intact after rewriting.

![Cross-model free-text disclosure audit](results/cpu/real_llm_disclosure_audit.svg)

---

## What Remains Open

Free-text claim detection and cumulative leakage accounting are evaluated separately in this prototype. Connecting them is the open six-month study ([`docs/study_design.md`](docs/study_design.md)). The funded study will measure missed text disclosures with independent human annotators across unseen model families, then extend single-condition priors to linked conditions across longitudinal sessions. On our 120-person pilot at a `2%` violation threshold, 200 repeated splits already show why larger independent samples are needed: tail violations on the rarest prescription attribute averaged `5.25%` against a `4.14%` exact split expectation.

![Finite-cohort calibration and personal ledger check](results/cpu/prior_uncertainty_and_receipts.svg)

---

## Check Your Own Sharing Decisions

In a separate six-turn synthetic care-team sequence, TwinOdometer writes an owner-private sharing record with no raw patient text. The person can recheck on their own device whether recorded choices stayed within their stated disclosure limit (`docs/index.html`, Screen 4); editing a single recorded decision causes the local check to fail. This audits recorded policy execution within the declared channel, while free-text safety and clinical accuracy are evaluated separately.

---

## Reproduce and Inspect

Requires Python 3.10+ standard library only (offline, no paid APIs). One command replays all analyses, figures, and sharing-ledger checks from the recorded synthetic transcripts; generating fresh model replies requires running a local model separately.

```bash
PYTHONPATH=src python3 reproduce.py --mode deterministic --offline --out results/cpu
```

Full numeric tables, trust boundaries, provenance hashes, and Python/JavaScript verification tests live in [`results/cpu/report.md`](results/cpu/report.md), [`data/provenance.json`](data/provenance.json), and [`tests/`](tests/).

Original source code is licensed under [Apache-2.0](LICENSE). Original documentation, transcripts, figures, interactive demo, and generated outputs are licensed under [CC-BY-4.0](LICENSES/CC-BY-4.0.txt). Upstream notices and layered dataset licenses are documented in [`NOTICE`](NOTICE), [`CITATION.cff`](CITATION.cff), and [`REUSE.toml`](REUSE.toml).
