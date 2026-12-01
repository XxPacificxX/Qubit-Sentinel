"""Statistics shared by simulation experiment tracks."""
from __future__ import annotations

import math


def wilson_interval(errors: int, shots: int) -> tuple[float, float]:
    """Two-sided 95% Wilson score interval for a binomial proportion."""
    if not 0 <= errors <= shots or shots < 1:
        raise ValueError("Wilson interval requires 0 <= errors <= shots and positive shots")
    z = 1.959963984540054
    rate = errors / shots
    denominator = 1 + z**2 / shots
    center = (rate + z**2 / (2 * shots)) / denominator
    width = z * math.sqrt(rate * (1 - rate) / shots + z**2 / (4 * shots**2)) / denominator
    return max(0.0, center - width), min(1.0, center + width)
