# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Read-only finite-cohort diagnostics and independent-session planning.

Run from the repository: PYTHONPATH=src python3 -S scripts/study_precision.py
All probabilities used for pass cutoffs and power are rational binomial sums.
Clopper-Pearson endpoints invert the binomial CDF numerically, without a
normal approximation. Nothing here fits a mechanism or generates new people.
"""
from fractions import Fraction
import math
import sys

sys.dont_write_bytecode = True

from twin_odometer.data_adapter import PRIMARY_ATTRIBUTES, load_cohort, split_cohort
from twin_odometer.experiments import run_bootstrap

SIZES = (250, 500, 1000, 2000)
TRUE_RATES = tuple(map(Fraction, (".01", ".02", ".03", ".05")))
CEILING = Fraction(1, 20)
TAIL = Fraction(1, 20)


def binomial_cdf_exact(n, k, p):
    """P[Bin(n,p) <= k], with integer masses and a common denominator."""
    p = Fraction(p)
    if not isinstance(n, int) or n < 0 or not isinstance(k, int) or not 0 <= p <= 1:
        raise ValueError("expected integer counts and a probability")
    if k < 0:
        return Fraction()
    if k >= n or p == 0:
        return Fraction(1)
    if p == 1:
        return Fraction()
    a, d = p.numerator, p.denominator
    b = d - a
    term = b ** n
    numerator = term
    for j in range(k):
        term = term * (n-j) * a // ((j+1) * b)
        numerator += term
    return Fraction(numerator, d ** n)


def _binomial_cdf(n, k, p):
    """Log-scaled CDF for numerical confidence-bound inversion."""
    if p == 0:
        return 1.0
    if p == 1:
        return float(k == n)
    log_term = n * math.log1p(-p)
    logs = [log_term]
    log_odds = math.log(p) - math.log1p(-p)
    for j in range(k):
        log_term += math.log(n-j) - math.log(j+1) + log_odds
        logs.append(log_term)
    peak = max(logs)
    return math.exp(peak) * math.fsum(math.exp(v-peak) for v in logs)


def upper_bound(k, n, tail=TAIL):
    """One-sided exact-binomial upper limit, numerical inversion of CDF=tail.

    Coverage is at least 1-tail. The returned endpoint is the upper bisection
    bracket in binary floating point; printed decimals are rounded for display.
    """
    if not isinstance(n, int) or not isinstance(k, int) or not 0 <= k <= n or n < 1:
        raise ValueError("expected 0 <= k <= n and n > 0")
    if not 0 < tail < 1:
        raise ValueError("expected tail in (0, 1)")
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo+hi)/2
        if mid == lo or mid == hi:
            break
        if _binomial_cdf(n, k, mid) > float(tail):
            lo = mid
        else:
            hi = mid
    return hi


def pass_cutoff(n, tail=TAIL, ceiling=CEILING):
    """Largest k with U(k,n;tail) <= ceiling; -1 means no possible pass."""
    if n < 1 or not 0 < tail < 1 or not 0 < ceiling < 1:
        raise ValueError("expected n > 0, tail and ceiling in (0, 1)")
    lo, hi = -1, n
    while hi-lo > 1:
        mid = (lo+hi)//2
        if binomial_cdf_exact(n, mid, ceiling) <= tail:
            lo = mid
        else:
            hi = mid
    return lo


def planning_rows():
    """Marginal power for a cell; eight-attribute joint power needs a joint law."""
    rows = []
    for n in SIZES:
        for family in (1, 8):
            tail = TAIL/family
            cutoff = pass_cutoff(n, tail)
            rows.append(dict(n=n, family=family, tail=tail, cutoff=cutoff,
                             upper_zero=upper_bound(0, n, tail),
                             upper_cutoff=upper_bound(cutoff, n, tail),
                             power=[binomial_cdf_exact(n, cutoff, p) for p in TRUE_RATES]))
    return rows


def pilot_diagnostics():
    """Reuse the frozen seed, CP envelopes and exact expectation in the core."""
    cohort = load_cohort()
    reference, target = split_cohort(cohort)
    sampled = run_bootstrap(cohort, resamples=200, seed=7301)
    exact = sampled['exact_hypergeometric_expectation']
    prevalence, diagnostics = [], []
    for attribute in PRIMARY_ATTRIBUTES:
        prevalence.append(dict(attribute=attribute,
                               total=sum(p.sensitive(attribute) for p in cohort),
                               reference=sum(p.sensitive(attribute) for p in reference),
                               target=sum(p.sensitive(attribute) for p in target)))
        for alpha, method in ((.05, 'cp_alpha_005'), (.02, 'cp_alpha_002')):
            distribution = [(Fraction(r['probability_exact']),
                             Fraction(r['violations'][method], 60))
                            for r in exact['valid_k_rows'] if r['attribute'] == attribute]
            mean = Fraction(exact['per_attribute_exact'][attribute][method])
            variance = sum((mass*(rate-mean)**2 for mass, rate in distribution), Fraction())
            diagnostics.append(dict(attribute=attribute, alpha=alpha,
                                    count=sampled['per_attribute_violation_counts'][attribute][method],
                                    sampled=sampled['per_attribute_violation_rates'][attribute][method],
                                    exact=mean, variance=variance,
                                    sd=math.sqrt(variance), mcse=math.sqrt(variance/200)))
    return prevalence, diagnostics


def render_prevalence(rows):
    lines = ["| Attribute | Full cohort positive / 120 | Reference positive / 60 | Target positive / 60 |",
             "|:--|--:|--:|--:|"]
    lines += [f"| {r['attribute']} | {r['total']} | {r['reference']} | {r['target']} |" for r in rows]
    return '\n'.join(lines)


def render_diagnostics(rows):
    lines = ["| Attribute | alpha | Sampled count / 12000 | Sampled rate | Exact mean | Partition variance | Partition SD | MC SE (200) |",
             "|:--|--:|--:|--:|--:|--:|--:|--:|"]
    for r in rows:
        lines.append(f"| {r['attribute']} | {r['alpha']:.2f} | {r['count']} | {r['sampled']:.6f} | "
                     f"{float(r['exact']):.12f} | {float(r['variance']):.12f} | {r['sd']:.9f} | {r['mcse']:.9f} |")
    return '\n'.join(lines)


def render_planning(rows):
    lines = ["| N per cell | Bound family | Largest passing count | U(0), % | U(cutoff), % | Pass at 1% | Pass at 2% | Pass at 3% | Pass at 5% |",
             "|--:|:--|--:|--:|--:|--:|--:|--:|--:|"]
    for r in rows:
        label = 'Single attribute' if r['family'] == 1 else 'Bonferroni 8'
        powers = ' | '.join(f"{float(p):.6f}" for p in r['power'])
        lines.append(f"| {r['n']} | {label} | {r['cutoff']} | {100*r['upper_zero']:.4f} | "
                     f"{100*r['upper_cutoff']:.4f} | {powers} |")
    return '\n'.join(lines)


def main():
    prevalence, diagnostics = pilot_diagnostics()
    print('FIXED SYNTHETIC COHORT: p001..p060 reference; p061..p120 target')
    print(render_prevalence(prevalence))
    print('\nFINITE-COHORT DIAGNOSTIC: 200 draws, seed 7301; not independent people')
    print('Rates, variance and MC SE are conditional on these same 120 people.')
    print('MC SE = sqrt(exact partition variance / 200); exact mean has no MC error.')
    print(render_diagnostics(diagnostics))
    r = next(r for r in diagnostics if r['attribute'] == 'opioid_or_moud_rx' and r['alpha'] == .02)
    total = next(r['total'] for r in prevalence if r['attribute'] == 'opioid_or_moud_rx')
    print(f"\nopioid_or_moud_rx: sampled {r['sampled']}, exact {float(r['exact'])}, positives {total}/120")
    print('\nPROSPECTIVE PLANNING: independent Bernoulli person-sessions per cell')
    print('One-sided 95% upper limits; tail=0.05 singly, 0.05/8 simultaneously.')
    print('Pass iff U <= 5%. Cutoffs and powers use exact rational binomial sums.')
    print('Power columns are marginal pass probabilities, including Bonferroni rows;')
    print('they are not the probability that all eight attributes pass together.')
    print('No independence between attributes is assumed for Bonferroni coverage.')
    print('These are not confidence intervals on dependent 60/60 partitions.')
    print(render_planning(planning_rows()))


if __name__ == '__main__':
    main()
