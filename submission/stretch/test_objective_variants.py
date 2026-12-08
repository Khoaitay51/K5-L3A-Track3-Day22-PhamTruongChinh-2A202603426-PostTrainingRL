"""Hand-calculated tests for Bonus S4 objective variants."""

import math

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    sequence_clipped_loss,
)


def test_dr_grpo_vs_grpo_and_dapo_hand_example():
    # Group [1, 0, 0, 1] -> mean = 0.5; Dr. GRPO keeps raw centered advantages [0.5, -0.5, -0.5, 0.5]
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], 4) == pytest.approx([0.5, -0.5, -0.5, 0.5])
    grpo_adv, _ = group_advantages([1.0, 0.0, 0.0, 1.0], 4, scale="none")
    assert grpo_adv == pytest.approx([0.5, -0.5, -0.5, 0.5])

    # Loss comparison on [[-1], [1, 1, 1]] with max_completion_len=4:
    # - GRPO: ((-1)/1 + (1+1+1)/3) / 2 = (-1 + 1) / 2 = 0.0
    # - DAPO: (-1 + 1 + 1 + 1) / 4 = 2 / 4 = 0.5
    # - Dr. GRPO (max_completion_len=4): (-1 + 1 + 1 + 1) / (2 * 4) = 2 / 8 = 0.25
    tokens = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_completion_len=4) == pytest.approx(0.25)


def test_sequence_level_importance_sampling_hand_example():
    # Geometric mean of ratios 1.0 and 1.44 is sqrt(1.44) = 1.20 -> within [0.8, 1.2]
    loss_unclipped = sequence_clipped_loss([math.log(1.0), math.log(1.44)], adv=1.0, eps_low=0.2)
    assert loss_unclipped == pytest.approx(-1.2)

    # Geometric mean of ratios 1.0 and 1.69 is sqrt(1.69) = 1.30 -> clipped at 1.20 (symmetric) or 1.28 (Clip-Higher)
    assert sequence_clipped_loss([math.log(1.0), math.log(1.69)], adv=1.0, eps_low=0.2) == pytest.approx(-1.2)
    assert sequence_clipped_loss(
        [math.log(1.0), math.log(1.69)], adv=1.0, eps_low=0.2, eps_high=0.28
    ) == pytest.approx(-1.28)
    # Negative advantage: ratio=0.75 (exp(mean([log(0.5), log(1.125)]))), adv=-1.0 -> clipped at 0.8 -> -(-0.8)=0.8
    assert sequence_clipped_loss([math.log(0.5), math.log(1.125)], adv=-1.0, eps_low=0.2) == pytest.approx(0.8)
