"""
Standard GAIN hint mechanism per oda_gain_spec_v1.1.md Section 6.1.
b ~ Bernoulli(p_hint = 0.9)
h = m if b == 1 else 0.5
"""
from typing import Optional, Union
import numpy as np
import torch

# Deterministic fallback seed (repair of audit issue E21): unseeded default RNGs
# are not permitted on training/production paths.
DEFAULT_RNG_SEED = 20260101


def sample_hint_numpy(
    mask: np.ndarray,
    p_hint: float = 0.9,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Samples hint matrix from observation mask in NumPy.
    mask: shape (..., V) binary
    Returns:
    hint: shape (..., V) in {0, 0.5, 1}
    """
    if rng is None:
        rng = np.random.default_rng(DEFAULT_RNG_SEED)
    b = rng.binomial(1, p_hint, size=mask.shape).astype(np.float32)
    h = b * mask.astype(np.float32) + (1.0 - b) * 0.5
    return h.astype(np.float32)


def sample_hint_torch(
    mask: torch.Tensor,
    p_hint: float = 0.9,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Samples hint tensor from observation mask in PyTorch.
    mask: shape (..., V)
    Returns:
    hint: shape (..., V) in {0, 0.5, 1}
    """
    if device is None:
        device = mask.device
    b = torch.bernoulli(torch.full_like(mask, p_hint, device=device))
    h = b * mask + (1.0 - b) * 0.5
    return h
