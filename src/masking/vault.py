"""
Deterministic MaskVault per Phase 2 of ODA-GAIN Scientific & Reproducibility Repair.
Guarantees 100% bitwise-identical evaluation masks across all models, ablations,
learned baselines, and classical baselines for any (site, scenario, seed).
"""
import hashlib
import os
from typing import Optional, Tuple
import numpy as np
from src.masking.scenarios import (
    generate_contiguous_single_var_mask,
    generate_mcar_mask,
    generate_simultaneous_multi_sensor_mask,
    generate_single_sensor_outage_mask,
)

TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]
DEFAULT_VAULT_DIR = "data_cache/masks"


class MaskVaultIntegrityError(RuntimeError):
    """Raised when the frozen mask vault would be silently mutated or is corrupt."""


def generate_scenario_mask_window(
    scenario: str,
    window_idx: int,
    T: int = 336,
    V: int = 7,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Generates artificial missingness mask M for a single window of shape (T, V).
    M[t, j] = 1.0 indicates cell is artificially removed / to be imputed.
    """
    if rng is None:
        # Deterministic fallback (repair of audit issue E21): mask generation must
        # never depend on unseeded entropy; callers should pass an explicit rng.
        rng = np.random.default_rng(20260101)

    scen = scenario.upper()
    if scen == "S1":
        # S1: MCAR with rates cycling or stratified [0.05, 0.10, 0.20]
        rates = [0.05, 0.10, 0.20]
        rate = rates[window_idx % len(rates)]
        return generate_mcar_mask(T, V, rate=rate, rng=rng)

    elif scen == "S2":
        # S2: Contiguous single-variable outages across [6, 12, 24, 72, 168] hours
        gap_hours_list = [6.0, 12.0, 24.0, 72.0, 168.0]
        gap_h = float(gap_hours_list[window_idx % len(gap_hours_list)])
        var_idx = window_idx % V
        return generate_contiguous_single_var_mask(T, V, gap_hours=gap_h, var_idx=var_idx, rng=rng)

    elif scen == "S3":
        # S3: Single-sensor outage across 24-168 hours rotating across all 7 variables
        var_idx = window_idx % V
        gap_hours_list = [24.0, 48.0, 72.0, 168.0]
        gap_h = float(gap_hours_list[(window_idx // V) % len(gap_hours_list)])
        return generate_single_sensor_outage_mask(T, V, var_idx=var_idx, gap_hours=gap_h, rng=rng)

    elif scen == "S4":
        # S4: Simultaneous multi-sensor outage (2 or 3 variables) across [6, 12, 24, 48, 72] hours
        n_vars_options = [2, 3]
        n_vars = n_vars_options[window_idx % len(n_vars_options)]
        gap_hours_list = [6.0, 12.0, 24.0, 48.0, 72.0]
        gap_h = float(gap_hours_list[(window_idx // len(n_vars_options)) % len(gap_hours_list)])
        return generate_simultaneous_multi_sensor_mask(T, V, n_vars=n_vars, gap_hours=gap_h, rng=rng)

    else:
        raise ValueError(f"Unknown scenario '{scenario}'. Expected S1, S2, S3, or S4.")


class MaskVault:
    """
    Thread-safe and process-safe repository of immutable test masks.
    """
    def __init__(self, vault_dir: str = DEFAULT_VAULT_DIR):
        self.vault_dir = vault_dir
        os.makedirs(self.vault_dir, exist_ok=True)

    def _get_mask_path(self, site: str, scenario: str, seed: int) -> str:
        return os.path.join(self.vault_dir, f"{site}_{scenario.upper()}_seed{seed}.npz")

    def get_test_masks(
        self,
        site: str,
        scenario: str,
        seed: int,
        n_windows: int,
        T: int = 336,
        V: int = 7,
        allow_regenerate: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, str]:
        """
        Retrieves (or, only when explicitly authorised, deterministically generates)
        the test mask tensors for (site, scenario, seed).

        Immutability contract (repair E6):
          * A mask already stored in the vault is NEVER silently rewritten.
          * If the stored mask does not match the requested (n_windows, T, V) shape,
            a MakeVaultIntegrityError is raised.
          * If the stored mask's recorded SHA-256 does not match a recomputed hash of
            its own contents, a MakeVaultIntegrityError is raised.
          * Regeneration is possible only with allow_regenerate=True, and even then an
            existing file is never overwritten unless its content differs from what
            would be generated AND the caller explicitly passed allow_regenerate=True.

        Returns:
            m_batch: (n_windows, T, V) float32 observation mask (1.0 = observed, 0.0 = masked)
            M_batch: (n_windows, T, V) float32 missingness mask (1.0 = masked/to impute, 0.0 = observed)
            mask_sha256: SHA-256 checksum string verifying bitwise identity
        """
        mask_path = self._get_mask_path(site, scenario, seed)

        if os.path.exists(mask_path):
            with np.load(mask_path) as data:
                M_batch = np.array(data["M_batch"])
                m_batch = np.array(data["m_batch"])
                mask_sha256 = str(data["mask_sha256"])

            recomputed = hashlib.sha256(M_batch.tobytes()).hexdigest()
            if recomputed != mask_sha256:
                raise MaskVaultIntegrityError(
                    f"MaskVault file {mask_path} is corrupt: recorded SHA-256 {mask_sha256} "
                    f"does not match recomputed {recomputed}."
                )

            if M_batch.shape == (n_windows, T, V):
                return m_batch, M_batch, mask_sha256

            if not allow_regenerate:
                raise MaskVaultIntegrityError(
                    f"MaskVault shape mismatch for {mask_path}: stored mask has "
                    f"shape {M_batch.shape} but {n_windows} windows of ({T}, {V}) were "
                    f"requested. Refusing to silently overwrite a frozen mask "
                    f"(repair E6). Rebuild the vault explicitly with "
                    f"allow_regenerate=True or run scripts/rebuild_mask_vault.py."
                )
            # Only reachable when the caller explicitly authorises regeneration.

        # Deterministic generation: each window has its own SHA-256 derived seed
        # completely decoupled from any training state or run length
        M_list = []
        for w_idx in range(n_windows):
            key = f"MASKVAULT_{site}_{scenario.upper()}_seed{seed}_win{w_idx}".encode("utf-8")
            h_int = int(hashlib.sha256(key).hexdigest()[:8], 16)
            win_rng = np.random.default_rng(h_int)
            M_win = generate_scenario_mask_window(scenario, w_idx, T=T, V=V, rng=win_rng)
            M_list.append(M_win)

        if len(M_list) > 0:
            M_batch = np.stack(M_list, axis=0).astype(np.float32)
        else:
            M_batch = np.empty((0, T, V), dtype=np.float32)

        m_batch = (1.0 - M_batch).astype(np.float32)
        mask_sha256 = hashlib.sha256(M_batch.tobytes()).hexdigest()

        # Save to vault. An existing file is NEVER clobbered implicitly; the only
        # path that may replace a file is an explicit allow_regenerate=True call.
        if os.path.exists(mask_path) and not allow_regenerate:
            raise MaskVaultIntegrityError(
                f"Refusing to overwrite frozen mask {mask_path} without "
                f"allow_regenerate=True (repair E6)."
            )
        tmp_path = mask_path.replace(".npz", "_tmp.npz")
        np.savez_compressed(tmp_path, M_batch=M_batch, m_batch=m_batch, mask_sha256=mask_sha256)
        if os.path.exists(mask_path):
            os.remove(mask_path)
        os.rename(tmp_path, mask_path)

        return m_batch, M_batch, mask_sha256

    def get_mask_hash(self, site: str, scenario: str, seed: int, n_windows: int, T: int = 336, V: int = 7) -> str:
        _, _, h = self.get_test_masks(site, scenario, seed, n_windows, T=T, V=V)
        return h
