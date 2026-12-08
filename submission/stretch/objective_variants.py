"""Bonus S4: Dr. GRPO and sequence-level importance sampling objective variants."""

import math


def _is_finite_real(value) -> bool:
    return isinstance(value, (int, float)) and type(value) is not bool and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute Dr. GRPO advantages without dividing by group standard deviation."""
    if not isinstance(rewards, list) or any(not _is_finite_real(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers.")
    if type(G) is not int or G < 1 or len(rewards) % G != 0:
        raise ValueError("G must be a positive int dividing len(rewards).")
    if not rewards:
        return []
    advs: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start:start + G]]
        mean_g = sum(group) / G
        advs.extend([r - mean_g for r in group])
    return advs


def dr_grpo_aggregate_loss(
    per_token: list[list[float]], mask: list[list[int]], max_completion_len: int
) -> float:
    """Aggregate Dr. GRPO token losses normalized by (batch_size * max_completion_len)."""
    if type(max_completion_len) is not int or max_completion_len < 1:
        raise ValueError("max_completion_len must be a positive int.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must have equal length.")
    if not per_token:
        return 0.0
    total = 0.0
    for pt_row, m_row in zip(per_token, mask):
        if len(pt_row) != len(m_row):
            raise ValueError("Row length mismatch between per_token and mask.")
        for val, m in zip(pt_row, m_row):
            if not _is_finite_real(val) or type(m) is not int or m not in (0, 1):
                raise ValueError("Invalid token loss or mask.")
            if m == 1:
                total += float(val)
    return total / (len(per_token) * max_completion_len)


def sequence_clipped_loss(
    log_ratios: list[float], adv: float, eps_low: float = 0.2, eps_high: float | None = None
) -> float:
    """Compute sequence-level importance-sampled clipped surrogate loss (GSPO-style)."""
    if not isinstance(log_ratios, list) or not log_ratios or any(
        not _is_finite_real(lr) for lr in log_ratios
    ):
        raise ValueError("log_ratios must be a non-empty list of finite numbers.")
    if not _is_finite_real(adv):
        raise ValueError("adv must be finite.")
    if not _is_finite_real(eps_low) or eps_low < 0:
        raise ValueError("eps_low must be a non-negative finite number.")
    eps_h = eps_low if eps_high is None else eps_high
    if not _is_finite_real(eps_h) or eps_h < 0:
        raise ValueError("eps_high must be a non-negative finite number.")

    seq_ratio = math.exp(sum(float(lr) for lr in log_ratios) / len(log_ratios))
    clipped = min(max(seq_ratio, 1.0 - float(eps_low)), 1.0 + float(eps_h))
    return float(-min(seq_ratio * float(adv), clipped * float(adv)))
