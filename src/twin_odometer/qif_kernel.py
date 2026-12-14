# SPDX-FileCopyrightText: 2026 TwinOdometer Contributors
# SPDX-License-Identifier: Apache-2.0
"""Finite-secret QIF in bits and randomized-response privacy accounting in nats."""
import math
from fractions import Fraction
from sys import float_info

Dist = dict[str, float]
RationalDist = dict[str, Fraction]


def _nonnegative(value):
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or value < 0:
        raise ValueError("expected a finite nonnegative number")
    return float(value)


def validate_distribution(dist: dict[str, float | Fraction], tol: float = 1e-9) -> Dist:
    tol = _nonnegative(tol)
    values = {x: _nonnegative(p) for x, p in dist.items()}
    try:
        total = math.fsum(values.values())
    except OverflowError as exc:
        raise ValueError("distribution mass exceeds float range") from exc
    if not values or total == 0 or abs(total - 1) > tol:
        raise ValueError("distribution must have unit mass")
    return {x: p / total for x, p in values.items()}


def bayes_vulnerability(prior: Dist) -> float:
    return max(validate_distribution(prior).values())


def min_entropy_bits(prior: Dist) -> float:
    return -math.log2(bayes_vulnerability(prior))


def conditional_bayes_update_exact(prior: RationalDist, likelihoods: RationalDist
                                   ) -> tuple[RationalDist, Fraction]:
    if prior.keys() != likelihoods.keys() or sum(prior.values()) != 1:
        raise ValueError("expected matching secret domains and unit prior mass")
    if min(prior.values()) < 0 or min(likelihoods.values()) < 0:
        raise ValueError("negative prior or likelihood")
    weights = {x: Fraction(p) * likelihoods[x] for x, p in prior.items()}
    evidence = sum(weights.values(), Fraction())
    if not evidence:
        raise ValueError("impossible observation")
    return {x: w / evidence for x, w in weights.items()}, evidence


def pointwise_maximal_leakage_ratio_exact(prior: RationalDist, likelihoods: RationalDist
                                         ) -> Fraction:
    _, evidence = conditional_bayes_update_exact(prior, likelihoods)
    return max(likelihoods[x] for x, p in prior.items() if p) / evidence


def _log_ratio(a, b):
    try:
        ratio = a / b
    except OverflowError:
        ratio = math.inf
    if float_info.min <= ratio <= float_info.max:
        return math.log2(ratio)
    return math.log2(a) - math.log2(b)


def _observe(prior, likelihoods):
    prior = validate_distribution(prior)
    if prior.keys() != likelihoods.keys():
        raise ValueError("likelihoods must cover the same secrets as the prior")
    likelihoods = {x: _nonnegative(v) for x, v in likelihoods.items()}
    peak = max(likelihoods[x] for x, p in prior.items() if p)
    if not peak:
        raise ValueError("impossible observation")
    weights = {x: p * (likelihoods[x] / peak) if p else 0.0 for x, p in prior.items()}
    if any(w < float_info.min and prior[x] and likelihoods[x] for x, w in weights.items()):
        rational = {x: Fraction(p) for x, p in prior.items()}
        total = sum(rational.values())
        posterior, z = conditional_bayes_update_exact(
            {x: p / total for x, p in rational.items()},
            {x: Fraction(v) for x, v in likelihoods.items()})
        ratio = Fraction(peak) / z
        bits = _log_ratio(ratio.numerator, ratio.denominator)
        return {x: float(p) for x, p in posterior.items()}, float(z), bits
    scaled_z = math.fsum(weights.values())
    return ({x: w / scaled_z for x, w in weights.items()},
            peak * min(1.0, scaled_z), -math.log2(min(1.0, scaled_z)))


def conditional_bayes_update(prior: Dist, likelihoods: Dist) -> tuple[Dist, float]:
    posterior, evidence, _ = _observe(prior, likelihoods)
    if evidence == 0:
        raise ValueError("positive evidence below float64 range; use exact update")
    return posterior, evidence


def pointwise_maximal_leakage_bits(prior: Dist, likelihoods: Dist) -> float:
    return _observe(prior, likelihoods)[2]


def g_vulnerability(prior: Dist, gain_matrix: dict[str, Dist]) -> float:
    prior = validate_distribution(prior)
    if not gain_matrix or any(row.keys() != prior.keys() for row in gain_matrix.values()):
        raise ValueError("expected at least one complete gain row")
    if any(not math.isfinite(g) for row in gain_matrix.values() for g in row.values()):
        raise ValueError("gains must be finite")
    return max(math.fsum(p * row[x] for x, p in prior.items()) for row in gain_matrix.values())


def make_odometer_state(prior_0: Dist) -> dict:
    prior = validate_distribution(prior_0)
    return dict(prior_0=prior, posterior=prior.copy(), actions=[], digests=[], step_pml_bits=[],
                cumulative_upper_pml_bits=0.0, exact_total_pml_bits=0.0,
                monotone_max_vuln=max(prior.values()))


def compose_odometer_step(state: dict, likelihoods: Dist, action: str, content_digest: str) -> dict:
    """The caller supplies P(content, action | secret, shared history)."""
    posterior, _, step = _observe(state["posterior"], likelihoods)
    initial = state["prior_0"]
    upper = state["cumulative_upper_pml_bits"] + step
    total = max(_log_ratio(p, initial[x]) for x, p in posterior.items() if p)
    if total > upper + 1e-11:
        raise ArithmeticError("realized leakage exceeds the composition bound")
    return dict(prior_0=initial.copy(), posterior=posterior, actions=[*state["actions"], action],
                digests=[*state["digests"], content_digest], step_pml_bits=[*state["step_pml_bits"], step],
                exact_total_pml_bits=total, cumulative_upper_pml_bits=upper,
                monotone_max_vuln=max(state["monotone_max_vuln"], max(posterior.values())))


def refusal_channel_likelihoods(p_refuse_given_x: Dist, refused: bool) -> Dist:
    if any(not 0 <= p <= 1 for p in p_refuse_given_x.values()):
        raise ValueError("refusal probability outside [0, 1]")
    return {x: float(p) if refused else 1.0 - p for x, p in p_refuse_given_x.items()}


def coalition_joint_update(prior_joint: Dist, transcript_likelihoods_list: list[Dist]) -> dict:
    """Each row conditions on the pooled history, including any shared randomness observed."""
    prior = {x: Fraction(p) for x, p in validate_distribution(prior_joint).items()}
    mass = sum(prior.values())
    initial = posterior = {x: p / mass for x, p in prior.items()}
    steps = []
    for row in transcript_likelihoods_list:
        likelihoods = {x: Fraction(_nonnegative(v)) for x, v in row.items()}
        previous = posterior
        posterior, evidence = conditional_bayes_update_exact(previous, likelihoods)
        ratio = max(likelihoods[x] for x, p in previous.items() if p) / evidence
        steps.append(_log_ratio(ratio.numerator, ratio.denominator))
    joint = max(p / initial[x] for x, p in posterior.items() if p)
    return dict(posterior={x: float(p) for x, p in posterior.items()},
                exact_joint_pml_bits=_log_ratio(joint.numerator, joint.denominator),
                sum_step_pml_bits=math.fsum(steps), bayes_vuln=float(max(posterior.values())))



def _cp_lower(k, n, alpha):
    """Invert P[Bin(n,p) >= k] = alpha/2 below k/n in log space."""
    if not k:
        return 0.0
    target = math.log(alpha) - math.log(2)
    if k == n:
        return math.exp(target / n)
    log_choose = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    lo, hi = 0.0, k / n
    for _ in range(64):
        p = (lo + hi) / 2
        if p == lo or p == hi:
            break
        log_mass = log_choose + k * math.log(p) + (n - k) * math.log1p(-p)
        term = tail = 1.0
        for j in range(k, n):
            ratio = ((n - j) / (j + 1)) * (p / (1 - p))
            term *= ratio
            tail += term
            if term <= 1e-16 * tail * (1 - ratio):
                break
        if log_mass + math.log(tail) < target:
            lo = p
        else:
            hi = p
    return lo


def worst_case_pml_inflation_bits(p_hat: float, p_low: float, p_high: float) -> float:
    if not 0 <= p_low <= p_high <= 1 or not 0 <= p_hat <= 1:
        raise ValueError("expected closed band and valid estimate")
    if (p_low == 0 and p_hat > 0) or (p_high == 1 and p_hat < 1):
        return math.inf
    return math.log2(max(p_hat / p_low if p_low else 1,
                         (1 - p_hat) / (1 - p_high) if p_high < 1 else 1))


def conservative_prior_envelope_binary(k_pos: int, n_total: int, alpha: float = 0.05,
                                       laplace_pseudo: float = 1.0) -> Dist:
    if not isinstance(k_pos, int) or not isinstance(n_total, int) or not 0 <= k_pos <= n_total or n_total <= 0:
        raise ValueError("expected integer cohort counts with 0 <= k <= n and n > 0")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    pseudo = _nonnegative(laplace_pseudo)
    estimate = (k_pos / 2 + pseudo / 2) / (n_total / 2 + pseudo)
    low = _cp_lower(k_pos, n_total, alpha)
    high = 1 - _cp_lower(n_total - k_pos, n_total, alpha)
    return dict(p_empirical=k_pos / n_total, p_laplace=estimate, p_low=low, p_high=high,
                worst_case_pml_inflation_bits=worst_case_pml_inflation_bits(estimate, low, high))


def conservative_pml_over_prior_band(prior_low: float, prior_high: float,
                                     likelihood_pos: float, likelihood_neg: float) -> float:
    if not 0 <= prior_low <= prior_high <= 1:
        raise ValueError("invalid prior band")
    pos, neg = _nonnegative(likelihood_pos), _nonnegative(likelihood_neg)
    p = prior_low if pos >= neg else prior_high
    if prior_low == prior_high:
        return pointwise_maximal_leakage_bits({"1": p, "0": 1-p}, {"1": pos, "0": neg})
    peak = max(pos, neg)
    if peak == 0:
        raise ValueError("impossible observation")
    mass = Fraction(p) * Fraction(pos) + (1 - Fraction(p)) * Fraction(neg)
    if not mass:
        return math.inf
    ratio = Fraction(peak) / mass
    return _log_ratio(ratio.numerator, ratio.denominator)


def _rr_losses(p, k):
    if not isinstance(k, int) or k < 2 or not 0 <= p <= 1:
        raise ValueError("expected k >= 2 and p_keep in [0, 1]")
    if p in (0, 1):
        return math.inf, 0.0
    q = (1 - p) / (k - 1)
    loss = 0.0 if p == 1 / k else math.log(p) - math.log1p(-p) + math.log(k - 1)
    return loss, q


def rr_dp_epsilon_nats(p_keep: float, num_categories: int = 2) -> float:
    return abs(_rr_losses(p_keep, num_categories)[0])


def compose_rr_basic_dp(epsilons_nats: list[float]) -> float:
    if any(not eps >= 0 for eps in epsilons_nats):
        raise ValueError("expected nonnegative privacy losses")
    return math.fsum(epsilons_nats)


def rr_rdp_alpha(p_keep: float, alpha: float, num_categories: int = 2) -> float:
    if not alpha > 1:
        raise ValueError("Renyi order must exceed one")
    loss, q = _rr_losses(p_keep, num_categories)
    if not loss or math.isinf(loss) or math.isinf(alpha):
        return abs(loss)
    # Under the first RR row the privacy loss takes values loss, -loss, 0.
    t = alpha - 1
    if abs(t * loss) < 0.5:
        return max(0.0, math.log1p(p_keep * math.expm1(t * loss) + q * math.expm1(-t * loss)) / t)
    peak = abs(loss)
    terms = (math.log(p_keep) + t * (loss - peak),
             math.log1p(-p_keep) - math.log(num_categories - 1) + t * (-loss - peak),
             math.log(q * (num_categories - 2)) - t * peak if q * (num_categories - 2) else -math.inf)
    shift = max(terms)
    return peak + (shift + math.log(sum(math.exp(v - shift) for v in terms))) / t


def rdp_to_approx_dp(rdp_values: dict[float, float], delta: float) -> float:
    """Minimize Balle et al. (2020), Theorem 20, over the supplied orders."""
    if not 0 < delta < 1 or not rdp_values:
        raise ValueError("expected 0 < delta < 1 and at least one order")
    bounds = []
    for order, eps in rdp_values.items():
        if not order > 1 or not eps >= 0:
            raise ValueError("invalid RDP order or divergence")
        if eps == 0 or math.isinf(order):
            bounds.append(eps)
        else:
            bounds.append(eps + math.log1p(-1 / order) - (math.log(delta) + math.log(order)) / (order - 1))
    return max(0.0, min(bounds))
