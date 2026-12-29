"""Shannon byte-entropy calculation for bounded file samples."""

from __future__ import annotations

import math
from collections import Counter


def calculate_entropy(data: bytes | bytearray | memoryview) -> float:
    """Compute Shannon byte entropy in bits per byte.

    The result lies strictly in ``[0.0, 8.0]``. Empty inputs return ``0.0``.
    Note that high entropy alone does not prove a file is already compressed or
    incompressible.

    Args:
        data: Byte sequence to analyze.

    Returns:
        Shannon entropy in bits per byte, bounded to ``[0.0, 8.0]``.
    """
    length = len(data)
    if length == 0:
        return 0.0

    counts = Counter(data)
    if len(counts) == 1:
        return 0.0

    entropy = -sum((count / length) * math.log2(count / length) for count in counts.values())
    if entropy <= 0.0:
        return 0.0
    if entropy >= 8.0:
        return 8.0
    return entropy
