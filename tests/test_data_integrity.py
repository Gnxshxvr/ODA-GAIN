import unittest
import numpy as np
import pandas as pd
from src.dataset.loader import EXCLUDED_SITES, LOCKED_SITES, load_raw_site_dataframe
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.scaler import TrainZScoreScaler
from src.dataset.split import compute_split_boundaries, partition_dataframe_by_split
from src.dataset.windowing import extract_windows
from src.features.co_missing import compute_co_missing_depth
from src.features.run_length import compute_elapsed_run_length
from src.features.temporal import compute_temporal_context
from src.masking.engine import MaskingEngine, get_deterministic_seed


class TestDataIntegrityAndAntiLeakage(unittest.TestCase):

    def test_excluded_sites_rejected(self):
        """Assertion: Excluded sites must be rejected immediately."""
        for site in EXCLUDED_SITES:
            with self.assertRaises(ValueError):
                load_raw_site_dataframe(site)

    def test_scaler_fitted_on_train_only(self):
        """Assertion: Test/Validation data must NEVER influence scaling parameters."""
        dataset = prepare_site_dataset("CA-LP1")
        df_train = dataset.raw_splits["train"]
        df_val = dataset.raw_splits["val"]
        df_test = dataset.raw_splits["test"]

        # Scaler fitted strictly on train
        scaler = dataset.scaler
        for v in ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]:
            train_vals = df_train[v].dropna().values
            expected_mean = float(np.mean(train_vals))
            expected_std = float(np.std(train_vals))
            assert np.isclose(scaler.mean[v], expected_mean, atol=1e-5), f"Mean mismatch for {v}"
            assert np.isclose(scaler.std[v], expected_std, atol=1e-5), f"Std mismatch for {v}"

            # Ensure that combining with test produces a DIFFERENT mean/std, proving test wasn't used
            full_vals = np.concatenate([train_vals, df_test[v].dropna().values])
            full_mean = float(np.mean(full_vals))
            assert not np.isclose(scaler.mean[v], full_mean, atol=1e-4), (
                f"Leakage detected: train mean is identical to train+test mean for {v}"
            )

    def test_windows_never_cross_split_boundaries(self):
        """Assertion: Windows must never cross train/val/test split boundaries."""
        dataset = prepare_site_dataset("CA-LP1")
        boundaries = dataset.boundaries

        for split_name in ["train", "val", "test"]:
            split_df = dataset.norm_splits[split_name]
            wb = extract_windows(split_df, window_length=336, stride=48, is_test=(split_name == "test"))
            if len(wb.values) == 0:
                continue
            for start_idx, end_idx in wb.window_indices:
                assert start_idx >= 0
                assert end_idx <= len(split_df), f"Window {start_idx}:{end_idx} crossed split length {len(split_df)}"

    def test_artificial_masks_never_overlap_natural_missing(self):
        """Assertion: Artificial masks must NEVER overlap natural missing values."""
        dataset = prepare_site_dataset("CA-LP1")
        split_df = dataset.norm_splits["train"]
        wb = extract_windows(split_df, window_length=336, stride=48)
        assert len(wb.values) > 0

        engine = MaskingEngine(site="CA-LP1", scenario="S1", seed_idx=1)
        z_batch, m_batch, M_batch = engine.apply_mask_to_batch(wb.values[:10])

        # Overlap check: all cells where M == 1 must have valid ground truth
        masked_cells = (M_batch == 1.0)
        gt_values = wb.values[:10][masked_cells]
        assert not np.isnan(gt_values).any(), "Artificial mask overlaps NaN!"

    def test_masked_ground_truth_never_enters_model_input(self):
        """Assertion: Masked ground-truth values must be zeroed out in model input (z = x * m)."""
        dataset = prepare_site_dataset("CA-LP1")
        split_df = dataset.norm_splits["train"]
        wb = extract_windows(split_df, window_length=336, stride=48)

        engine = MaskingEngine(site="CA-LP1", scenario="S1", seed_idx=1)
        z_batch, m_batch, M_batch = engine.apply_mask_to_batch(wb.values[:5])

        # Wherever M == 1 (missing), z must be EXACTLY 0.0
        masked_positions = (M_batch == 1.0)
        assert np.all(z_batch[masked_positions] == 0.0), (
            "Leakage detected: masked ground-truth value leaked into z_t input!"
        )

    def test_run_length_is_strictly_backward_looking(self):
        """
        Assertion: r_t must be backward-looking only.
        It must never change if the future outage duration is modified.
        At the first missing timestep after observed: r_t = 0.5 hours.
        """
        # Case 1: Outage of length 4 steps vs Outage of length 10 steps
        # Step 0: observed (1)
        # Step 1: missing (0) -> r_t must be 0.5 h in both cases!
        # Step 2: missing (0) -> r_t must be 1.0 h in both cases!
        mask_short = np.array([[1], [0], [0], [1], [1]], dtype=np.float32)
        mask_long = np.array([[1], [0], [0], [0], [0]], dtype=np.float32)

        r_short = compute_elapsed_run_length(mask_short, dt=0.5, window_hours=168.0)
        r_long = compute_elapsed_run_length(mask_long, dt=0.5, window_hours=168.0)

        # Step 0 (observed): r = 0.0
        assert r_short[0, 0] == 0.0
        assert r_long[0, 0] == 0.0

        # Step 1 (first missing): r = 0.5 / 168.0 in both cases!
        assert np.isclose(r_short[1, 0] * 168.0, 0.5)
        assert np.isclose(r_long[1, 0] * 168.0, 0.5)

        # Step 2: r = 1.0 / 168.0 in both cases!
        assert np.isclose(r_short[2, 0] * 168.0, 1.0)
        assert np.isclose(r_long[2, 0] * 168.0, 1.0)

        # Future does NOT influence past
        assert np.allclose(r_short[:3], r_long[:3]), "Future outage duration leaked into r_t!"

    def test_co_missing_computed_strictly_from_masked_mask(self):
        """Assertion: c_t is computed from post-masking m, never ground truth."""
        # Pre-mask window: all 7 observed -> pre-mask c_t = 0
        pre_mask = np.ones((10, 7), dtype=np.float32)
        # Post-mask window: 3 variables missing at step 5
        post_mask = pre_mask.copy()
        post_mask[5, [0, 1, 2]] = 0.0

        c_hat = compute_co_missing_depth(post_mask, n_vars=7)
        assert np.isclose(c_hat[5, 0], 3.0 / 7.0), "c_t depth must reflect post-masking missingness"
        assert np.isclose(c_hat[0, 0], 0.0), "c_t depth on observed rows must be 0"

    def test_test_evaluation_windows_are_non_overlapping(self):
        """Assertion: Test windows must NOT overlap (stride == window_length)."""
        dataset = prepare_site_dataset("CA-LP1")
        test_df = dataset.norm_splits["test"]

        w_len = 336
        wb_test = extract_windows(test_df, window_length=w_len, is_test=True)
        assert len(wb_test.window_indices) > 1

        for i in range(len(wb_test.window_indices) - 1):
            curr_start, curr_end = wb_test.window_indices[i]
            next_start, next_end = wb_test.window_indices[i + 1]
            assert next_start >= curr_end, (
                f"Double counting detected: test window {i} [{curr_start}:{curr_end}] "
                f"overlaps test window {i+1} [{next_start}:{next_end}]!"
            )

    def test_seeding_is_deterministic(self):
        """Assertion: SHA-256 seeds produce bitwise-identical masks and behavior."""
        seed1 = get_deterministic_seed("CA-LP1", "S1", 1)
        seed2 = get_deterministic_seed("CA-LP1", "S1", 1)
        assert seed1 == seed2

        engine1 = MaskingEngine("CA-LP1", "S1", seed_idx=1)
        engine2 = MaskingEngine("CA-LP1", "S1", seed_idx=1)
        m1 = engine1.generate_window_mask(336, 7)
        m2 = engine2.generate_window_mask(336, 7)
        assert np.array_equal(m1, m2), "Non-deterministic mask generation under identical seed!"

        # Different seed produces different mask
        engine3 = MaskingEngine("CA-LP1", "S1", seed_idx=2)
        m3 = engine3.generate_window_mask(336, 7)
        assert not np.array_equal(m1, m3), "Different seeds must produce different masks!"


if __name__ == "__main__":
    unittest.main()
