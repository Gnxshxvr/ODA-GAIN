"""Masking scenarios and deterministic engine for ODA-GAIN."""
from src.masking.engine import MaskingEngine, SEEDS, get_deterministic_seed
from src.masking.scenarios import (
    generate_contiguous_single_var_mask,
    generate_mcar_mask,
    generate_simultaneous_multi_sensor_mask,
    generate_single_sensor_outage_mask,
)

from src.masking.vault import MaskVault, generate_scenario_mask_window

__all__ = [
    "MaskingEngine",
    "MaskVault",
    "generate_scenario_mask_window",
    "SEEDS",
    "get_deterministic_seed",
    "generate_mcar_mask",
    "generate_contiguous_single_var_mask",
    "generate_single_sensor_outage_mask",
    "generate_simultaneous_multi_sensor_mask",
]
