"""
Deterministic Masking Engine per oda_gain_spec_v1.1.md Phase 3.
- SHA-256 deterministic seed generation
- Applies S1, S2, S3, S4 scenarios across window batches
- Enforces runtime assertions:
  * 100% of masked cells have valid ground truth
  * Zero overlap with natural missingness
"""
import hashlib
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from src.masking.scenarios import (
    generate_contiguous_single_var_mask,
    generate_mcar_mask,
    generate_simultaneous_multi_sensor_mask,
    generate_single_sensor_outage_mask,
)

TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]
SEEDS = [1, 2, 3, 4, 5]


def get_deterministic_seed(site: str, scenario: str, seed_idx: int) -> int:
    """
    Computes a 32-bit unsigned integer seed from (site, scenario, seed_idx) using SHA-256.
    Replaces non-deterministic Python hash().
    """
    key = f"{site}_{scenario}_{seed_idx}".encode("utf-8")
    hex_digest = hashlib.sha256(key).hexdigest()
    return int(hex_digest[:8], 16)


class MaskingEngine:
    def __init__(self, site: str, scenario: str, seed_idx: int = 1, params: Optional[Dict] = None):
        self.site = site
        self.scenario = scenario.upper()
        self.seed_idx = seed_idx
        self.params = params or {}
        self.seed = get_deterministic_seed(site, self.scenario, seed_idx)
        self.rng = np.random.default_rng(self.seed)

    def generate_window_mask(self, T: int, V: int = 7, window_idx: int = 0) -> np.ndarray:
        """
        Generates an artificial mask M for a single window of shape (T, V).
        M[t, j] = 1 indicates masked (artificially removed, to be imputed).
        """
        scen = self.scenario
        if scen == "S1":
            rate = float(self.params.get("rate", 0.10))
            return generate_mcar_mask(T, V, rate=rate, rng=self.rng)

        elif scen == "S2":
            gap_hours_list = self.params.get("gap_hours_list", [6.0, 12.0, 24.0, 72.0, 168.0])
            gap_h = float(self.rng.choice(gap_hours_list))
            return generate_contiguous_single_var_mask(T, V, gap_hours=gap_h, rng=self.rng)

        elif scen == "S3":
            # Rotate across all 7 variables
            var_idx = window_idx % V
            gap_hours_list = self.params.get("gap_hours_list", [24.0, 48.0, 72.0, 168.0])
            gap_h = float(self.rng.choice(gap_hours_list))
            return generate_single_sensor_outage_mask(T, V, var_idx=var_idx, gap_hours=gap_h, rng=self.rng)

        elif scen == "S4":
            n_vars = int(self.params.get("n_vars", self.rng.choice([2, 3])))
            gap_hours_list = self.params.get("gap_hours_list", [6.0, 12.0, 24.0, 48.0, 72.0])
            gap_h = float(self.rng.choice(gap_hours_list))
            return generate_simultaneous_multi_sensor_mask(T, V, n_vars=n_vars, gap_hours=gap_h, rng=self.rng)

        else:
            raise ValueError(f"Unknown scenario '{scen}'. Expected one of S1, S2, S3, S4.")

    def apply_mask_to_batch(
        self,
        values_batch: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        values_batch: (B, T, V) float32 ground-truth tensor from continuous common-valid runs.
        Returns:
        z_batch: (B, T, V) zero-filled observations (z = x * m)
        m_batch: (B, T, V) observation mask (1=observed, 0=missing)
        M_batch: (B, T, V) artificial mask (1=masked, 0=kept)
        """
        B, T, V = values_batch.shape
        M_list = []
        for b in range(B):
            M = self.generate_window_mask(T, V, window_idx=b)
            M_list.append(M)
        M_batch = np.stack(M_list, axis=0).astype(np.float32)
        m_batch = (1.0 - M_batch).astype(np.float32)

        # Runtime assertion: every masked cell has valid ground truth
        masked_cells = (M_batch == 1.0)
        gt_in_masked = values_batch[masked_cells]
        assert not np.isnan(gt_in_masked).any(), (
            "CRITICAL: Masked cells contain NaN! Artificial mask overlapped natural missing data."
        )

        z_batch = values_batch * m_batch
        return z_batch, m_batch, M_batch

    def generate_split_scenario_mask(
        self,
        df_split: pd.DataFrame,
        continuous_runs: Optional[List[Tuple[int, int]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates split-level observation mask m_split and artificial missingness mask M_split.
        Artificial outages are generated along continuous common-valid runs of df_split.
        
        Returns:
            m_split: (N_split, V) float32 observation mask (1=observed, 0=missing)
            M_split: (N_split, V) float32 artificial missingness mask (1=masked, 0=kept)
        """
        from src.dataset.windowing import find_continuous_common_runs
        N_split = len(df_split)
        V = len(TARGET_VARIABLES)

        # 1. Natural missingness from QC'd data
        m_natural = np.ones((N_split, V), dtype=np.float32)
        for j, col in enumerate(TARGET_VARIABLES):
            m_natural[:, j] = (~df_split[col].isna().values).astype(np.float32)

        M_split = np.zeros((N_split, V), dtype=np.float32)

        if continuous_runs is None:
            continuous_runs = find_continuous_common_runs(df_split)

        # Apply scenario masking across each continuous common-valid run >= 336 steps
        for s, e in continuous_runs:
            run_len = e - s
            if run_len < 336:
                continue

            if self.scenario == "S1":
                rate = float(self.params.get("rate", 0.10))
                M_run = self.rng.binomial(1, rate, size=(run_len, V)).astype(np.float32)
                M_split[s:e] = M_run

            elif self.scenario == "S2":
                gap_hours_list = self.params.get("gap_hours_list", [6.0, 12.0, 24.0, 72.0, 168.0])
                curr = s
                while curr < e:
                    gap_h = float(self.rng.choice(gap_hours_list))
                    gap_steps = int(round(gap_h / 0.5))
                    var_idx = int(self.rng.integers(0, V))
                    end_step = min(e, curr + gap_steps)
                    M_split[curr:end_step, var_idx] = 1.0
                    curr = end_step + int(self.rng.integers(24, 96))

            elif self.scenario == "S3":
                gap_hours_list = self.params.get("gap_hours_list", [24.0, 48.0, 72.0, 168.0])
                curr = s
                var_idx = int(self.rng.integers(0, V))
                while curr < e:
                    gap_h = float(self.rng.choice(gap_hours_list))
                    gap_steps = int(round(gap_h / 0.5))
                    end_step = min(e, curr + gap_steps)
                    M_split[curr:end_step, var_idx] = 1.0
                    var_idx = (var_idx + 1) % V
                    curr = end_step + int(self.rng.integers(48, 144))

            elif self.scenario == "S4":
                gap_hours_list = self.params.get("gap_hours_list", [6.0, 12.0, 24.0, 48.0, 72.0])
                curr = s
                while curr < e:
                    n_vars = int(self.params.get("n_vars", self.rng.choice([2, 3])))
                    chosen_vars = self.rng.choice(V, size=min(n_vars, V), replace=False)
                    gap_h = float(self.rng.choice(gap_hours_list))
                    gap_steps = int(round(gap_h / 0.5))
                    end_step = min(e, curr + gap_steps)
                    for v in chosen_vars:
                        M_split[curr:end_step, v] = 1.0
                    curr = end_step + int(self.rng.integers(48, 144))

        # Combined observation mask: observed ONLY if naturally observed AND NOT artificially masked
        m_split = m_natural * (1.0 - M_split)
        return m_split, M_split
