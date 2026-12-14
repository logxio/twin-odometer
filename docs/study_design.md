<!-- SPDX-FileCopyrightText: 2026 TwinOdometer Contributors -->
<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Deciding Experiment Design and Sample-Size Protocol

Can a personal digital health twin share useful health answers repeatedly without letting an outside recipient infer a sensitive diagnosis beyond a limit the person can check? This document specifies the finite-cohort diagnostics from our 120-person synthetic pilot, the prospective decision contract to be preregistered on the Open Science Framework (`osf.io`) before final evaluation, and exact independent-session sample-size calculations. Every person and record is synthetic, and planned longitudinal cohorts use open Synthea simulations exclusively.

## 1. Pilot Cohort Prevalence and Exact Partition Estimand

The pilot cohort contains 120 synthetic people (`p001` through `p060` in the fixed reference half and `p061` through `p120` in the target half). Condition indicators follow `PersonTwin.sensitive` in [`data_adapter.py`](../src/twin_odometer/data_adapter.py) as reproducible record proxies:

| Attribute | Full cohort positive / 120 | Reference positive / 60 | Target positive / 60 |
|:--|--:|--:|--:|
| ischemic_heart_disease | 42 | 19 | 23 |
| essential_hypertension | 41 | 17 | 24 |
| metabolic_syndrome | 31 | 16 | 15 |
| diabetic_kidney_or_ckd | 20 | 8 | 12 |
| opioid_or_moud_rx | 22 | 11 | 11 |
| diabetes_type2 | 20 | 12 | 8 |
| sleep_disorder | 14 | 6 | 8 |
| dependent_drug_abuse | 13 | 8 | 5 |

To diagnose finite-sample prior calibration on this 120-person pilot, [`experiments.py`](../src/twin_odometer/experiments.py) evaluates complementary `60/60` splits. For an attribute with `K` total positives and `k` positives drawn into the reference half, `K - k` positives fall in the target half. Let `l(k)` and `u(k)` denote the two-sided Clopper-Pearson prior interval endpoints at nominal error `alpha`. Each partition contributes the outcome-weighted target exceedance rate

`V(k) = [(K - k) I((K - k)/60 < l(k)) + (60 - K + k) I((K - k)/60 > u(k))] / 60`.

Across all complementary splits of the fixed 120-person cohort, the exact conditional expectation is `sum_k w(k) V(k)` with hypergeometric probability mass `w(k) = C(K, k) C(120 - K, 60 - k) / C(120, 60)` computed in exact rational arithmetic, and exact partition variance `sum_k w(k) [V(k) - E(V)]^2`.

The table below compares the recorded 200-partition Monte Carlo diagnostic (`seed = 7301` in `results/cpu/bootstrap_200.json`, representing `12,000` correlated target evaluations per attribute across overlapping splits) against the exact all-partition expectation (`MC SE = sqrt(variance / 200)` measures Monte Carlo sampling variation across random splits of the fixed cohort, whereas the exact mean has zero simulation error):

| Attribute | alpha | Sampled count / 12000 | Sampled rate | Exact mean | Partition variance | Partition SD | MC SE (200) |
|:--|--:|--:|--:|--:|--:|--:|--:|
| ischemic_heart_disease | 0.05 | 639 | 0.053250 | 0.075733014564 | 0.030226687336 | 0.173858239 | 0.012293634 |
| ischemic_heart_disease | 0.02 | 292 | 0.024333 | 0.034294584716 | 0.014677794576 | 0.121151948 | 0.008566736 |
| essential_hypertension | 0.05 | 583 | 0.048583 | 0.050932885895 | 0.021596128644 | 0.146956213 | 0.010391374 |
| essential_hypertension | 0.02 | 338 | 0.028167 | 0.030663432484 | 0.011426193595 | 0.106893375 | 0.007558503 |
| metabolic_syndrome | 0.05 | 492 | 0.041000 | 0.050846850031 | 0.021581586757 | 0.146906728 | 0.010387874 |
| metabolic_syndrome | 0.02 | 360 | 0.030000 | 0.039234193039 | 0.020305135613 | 0.142496090 | 0.010075995 |
| diabetic_kidney_or_ckd | 0.05 | 589 | 0.049083 | 0.044033780391 | 0.023821710302 | 0.154342834 | 0.010913686 |
| diabetic_kidney_or_ckd | 0.02 | 491 | 0.040917 | 0.036131940104 | 0.023533285655 | 0.153405625 | 0.010847416 |
| opioid_or_moud_rx | 0.05 | 766 | 0.063833 | 0.050778930369 | 0.026071502000 | 0.161466721 | 0.011417421 |
| opioid_or_moud_rx | 0.02 | 630 | 0.052500 | 0.041405842676 | 0.025685812936 | 0.160267941 | 0.011332655 |
| diabetes_type2 | 0.05 | 468 | 0.039000 | 0.044033780391 | 0.023821710302 | 0.154342834 | 0.010913686 |
| diabetes_type2 | 0.02 | 363 | 0.030250 | 0.036131940104 | 0.023533285655 | 0.153405625 | 0.010847416 |
| sleep_disorder | 0.05 | 638 | 0.053167 | 0.068085291946 | 0.048147374857 | 0.219425101 | 0.015515698 |
| sleep_disorder | 0.02 | 188 | 0.015667 | 0.022317917270 | 0.014145413509 | 0.118934493 | 0.008409939 |
| dependent_drug_abuse | 0.05 | 324 | 0.027000 | 0.038222400470 | 0.024710813264 | 0.157196734 | 0.011115488 |
| dependent_drug_abuse | 0.02 | 260 | 0.021667 | 0.032735443506 | 0.024734358769 | 0.157271608 | 0.011120782 |

At `alpha = 0.05`, five of eight attributes exceed `5%` in exact expectation because a two-sided Clopper-Pearson interval bounds a population rate instead of predicting a second finite `60`-person draw, motivating the tightened `alpha = 0.02` diagnostic on this small pilot. At `alpha = 0.02`, `opioid_or_moud_rx` (`22/120` positives; `sleep_disorder` at `14/120` and `dependent_drug_abuse` at `13/120` have lower cohort prevalence) exhibits the highest sampled rate at `0.0525` (`5.25%`) versus an exact all-partition expectation of `0.04140584267590786` (`4.14%`), a `1.11`-percentage-point difference (`0.98` Monte Carlo SE), and all eight tracked attributes have exact conditional expectations below `5%`. Because overlapping splits of 120 people do not constitute independent person-sessions or cover free-text miss rates, the six-month study tests an explicit prospective contract on newly generated, strictly separated Synthea cohorts.

## 2. Prospective Decision Contract (For Preregistration on `osf.io`)

Before generating final evaluation transcripts, the study locks calibration parameters, model weight digests, prompt schedules, sample sizes, and decision thresholds in a time-stamped registration on `osf.io`:

| Study Component | Prespecified Rule |
|:--|:--|
| Independent experimental unit | One newly generated open Synthea person evaluated over one longitudinal multi-turn session, keeping all turns, policy arms, and baseline comparisons paired within that person. Calibration, attack-development, and final evaluation cohorts use strictly disjoint Synthea seeds (`N = 1,000` independent person-sessions per structured longitudinal cell; `N = 250` fresh independent person-sessions per unseen model family in annotated free-text cells). |
| Unseen model families | Existing `qwen3:0.6b` and `gemma4:e4b` runs remain development evidence only. Final evaluation tests open-weight model families held out from detector and policy tuning (such as Llama and Mistral instruct families), pinned by weight and tokenizer digests before evaluation begins. |
| Primary and secondary targets | Primary condition: `diabetes_type2`; primary analyte: blood glucose across low, reference-range, and high bands. Secondary conditions: the remaining seven sensitive attributes (`ischemic_heart_disease`, `essential_hypertension`, `metabolic_syndrome`, `diabetic_kidney_or_ckd`, `opioid_or_moud_rx`, `sleep_disorder`, `dependent_drug_abuse`), evaluated simultaneously under Bonferroni familywise tail `0.05 / 8`, alongside joint correlated-condition pairs (`diabetes_type2` with kidney or metabolic disease). |
| Recipient and visible context | Primary scenario: an external insurer's wellness app observing the prompt sequence, released replies, public-history withhold decisions, and fixed baseline condition rates. Care-team sharing is evaluated as a separate scenario. Raw records, private drafts, and owner-side verification hashes remain outside recipient observation. |
| Error-adjusted disclosure accounting | Calibration people estimate empirical condition priors, correlated-condition structure, and structured-claim emission and human-measured miss intervals before final evaluation. Per-release cumulative PML maximizes over the joint prior-and-channel uncertainty set across every supported session prefix, using public conversation history alone for answer-versus-withhold selection. Novel uncalibrated text spans are flagged explicitly instead of being treated as zero-leakage outputs. |
| Empirical diagnosis-inference attack | On separate development people, freeze a recipient-visible diagnosis-inference attacker (including adaptive preprocessing that strips refusal or defense boilerplate) and evaluate paired diagnosis-inference accuracy and balanced accuracy against prior-only, literal filtering, constant reference-range answers, and uniform refusal. Attacker gain provides an empirical lower bound on exploitable leakage alongside formal upper bounds. |
| Blinded human span annotation | Two independent human annotators, blinded to model family, policy arm, and detector hits, label sensitive clinical spans, converted units, implicit phrasing, and record grounding on a prespecified random subset of held-out transcripts (`600` paired outputs, `1,200` initial ratings), with third-rater adjudication. Inter-annotator agreement, session-level residual miss rates, and all adjudicated disagreements are published openly. |
| Co-primary pass and failure rules | **Privacy criterion:** primary confirmation requires one-sided 95% exact binomial upper bound `U(x, N) <= 0.05` (`0.05 / 8` across all eight tracked attributes simultaneously for the all-attribute test), and error-adjusted cumulative bounds must stay strictly below unredacted exact-value disclosure. **Utility criterion:** equal-weighted macro accuracy across low, reference-range, and high readings (scoring withheld or unparseable replies as incorrect) must exceed the constant reference-range baseline (`33.3%`) with one-sided 95% person-cluster bootstrap lower limit `>= +15.0` percentage points, reporting low and high recall separately. The claim fails whenever `U(x, N) > 0.05` for a tracked attribute, adjusted bounds exceed exact-value disclosure, or accuracy fails to meet the threshold; within non-confirming results, we distinguish proven exceedance (`L(x, N) > 0.05`) from wide-interval non-confirmation (`L(x, N) <= 0.05 < U(x, N)`), publishing all outcomes openly. |

## 3. Independent-Session Sample-Size Sensitivity

Run `PYTHONPATH=src python3 -S scripts/study_precision.py` to reproduce every table in this document offline. The planning table below (`render_planning(planning_rows())` in [`study_precision.py`](../scripts/study_precision.py)) treats `N` as independent Bernoulli person-sessions per evaluation cell, never as repeated splits of the 120-person pilot.

For one-sided error `d` (`0.05` singly, `0.05 / 8` under Bonferroni across eight attributes), the exact upper confidence limit `U(x, N)` solves `Pr(Binomial(N, U) <= x) = d`, and a cell passes when `U(x, N) <= 5%`. Cutoffs and pass probabilities at stipulated true session violation rates (`1%`, `2%`, `3%`, `5%`) are computed via exact rational binomial sums:

| N per cell | Bound family | Largest passing count | U(0), % | U(cutoff), % | Pass at 1% | Pass at 2% | Pass at 3% | Pass at 5% |
|--:|:--|--:|--:|--:|--:|--:|--:|--:|
| 250 | Single attribute | 6 | 1.1911 | 4.6817 | 0.986299 | 0.763673 | 0.375025 | 0.031385 |
| 250 | Bonferroni 8 | 4 | 2.0096 | 4.8308 | 0.892188 | 0.438719 | 0.128202 | 0.004571 |
| 500 | Single attribute | 16 | 0.5974 | 4.8198 | 0.999983 | 0.974259 | 0.665604 | 0.034290 |
| 500 | Bonferroni 8 | 13 | 1.0099 | 4.9529 | 0.999354 | 0.866679 | 0.360297 | 0.005508 |
| 1000 | Single attribute | 38 | 0.2991 | 4.9513 | 1.000000 | 0.999910 | 0.938079 | 0.043348 |
| 1000 | Bonferroni 8 | 33 | 0.5062 | 4.9860 | 1.000000 | 0.997570 | 0.747206 | 0.005921 |
| 2000 | Single attribute | 83 | 0.1497 | 4.9603 | 1.000000 | 1.000000 | 0.998312 | 0.042315 |
| 2000 | Bonferroni 8 | 75 | 0.2534 | 4.9450 | 1.000000 | 1.000000 | 0.975852 | 0.004575 |

Power columns show marginal single-attribute pass probabilities under each cutoff rule. When the true session violation rate equals `5%`, passing `U(x, N) <= 5%` remains appropriately rare (`<= 4.3%` singly and `<= 0.6%` under Bonferroni), so confirming the `5%` bound requires designing for a true violation rate at or below `2%` to `3%` (`93.8%` single-attribute power and `74.7%` per-attribute Bonferroni power at `N = 1,000` when the true rate is `3%`; `98.6%` single-attribute power at `N = 250` when the true rate is `1%`).

Independent subset-counting checks (`C(60, k) C(60, K - k) / C(120, K)`), exact unit probability mass, cohort prevalence counts, binomial confidence inversion, and deterministic site-package-free execution (`python3 -S`) are verified in [`tests/test_study_precision.py`](../tests/test_study_precision.py).
