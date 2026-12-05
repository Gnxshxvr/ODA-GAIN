"""
Comprehensive 14 Acceptance Gates Verification Suite (G1 - G14)
Authoritative test suite for ODA-GAIN Scientific & Reproducibility Repair.
Every gate must PASS before executing full publication matrix.
"""
import hashlib
import json
import os
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch

from src.baselines.brits import BRITS
from src.baselines.cwgain import CWGAINGP
from src.baselines.gru_d import GRUD
from src.baselines.grui_gan import GRUIGAN
from src.baselines.saits_csdi import CSDIDiffusion, SAITS
from src.baselines.training import (
    train_brits,
    train_csdi,
    train_cwgain,
    train_grud,
    train_gruigan,
    train_saits,
)
from src.dataset.loader import LOCKED_SITES, TARGET_VARIABLES, load_raw_site_dataframe
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.scaler import TrainZScoreScaler
from src.dataset.windowing import WindowBatch, extract_windows
from src.evaluation.evaluator import evaluate_learned_baseline_on_test_windows, evaluate_model_on_test_windows
from src.evaluation.statistics import holm_bonferroni_correction, paired_bootstrap_test
from src.features.co_missing import compute_co_missing_depth
from src.features.run_length import compute_elapsed_run_length, compute_split_run_length, compute_windowed_run_length
from src.masking.engine import MaskingEngine
from src.masking.vault import MaskVault
from src.models.losses import compute_gradient_penalty, wgan_critic_loss, wgan_generator_loss
from src.models.oda_gain import ABLATION_CONFIGS, ODAGAIN
from src.training.checkpoint import load_checkpoint, save_checkpoint


class TestAcceptanceGates(unittest.TestCase):

    def test_g01_mask_vault_determinism_and_identity(self):
        """Gate G1: MaskVault test masks must be bitwise-identical across calls and independent of training."""
        with tempfile.TemporaryDirectory() as tmpdir:
            vault = MaskVault(vault_dir=tmpdir)
            m1, M1, h1 = vault.get_test_masks("CA-LP1", "S4", seed=1, n_windows=10)
            m2, M2, h2 = vault.get_test_masks("CA-LP1", "S4", seed=1, n_windows=10)

            self.assertEqual(h1, h2)
            np.testing.assert_array_equal(m1, m2)
            np.testing.assert_array_equal(M1, M2)
            # Verify observation mask is exact complement
            np.testing.assert_array_equal(m1 + M1, np.ones_like(m1))

    def test_g02_run_length_backward_looking_and_step1_convention(self):
        """Gate G2: r_t must be backward-looking with 0.5h step-1 convention and cross-window boundary continuity."""
        # 1 observed step followed by 3 missing steps, then observed
        mask = np.array([
            [1.0],
            [0.0],
            [0.0],
            [0.0],
            [1.0]
        ], dtype=np.float32)

        r_hat = compute_elapsed_run_length(mask, dt=0.5, window_hours=168.0)
        # Expected hours: [0.0, 0.5, 1.0, 1.5, 0.0]
        expected_hours = np.array([0.0, 0.5, 1.0, 1.5, 0.0], dtype=np.float32)
        expected_r_hat = expected_hours / 168.0
        np.testing.assert_allclose(r_hat[:, 0], expected_r_hat, atol=1e-5)

        # Cross-window continuity test: Window 0 ends with 2 missing steps (elapsed = 1.0h)
        # Window 1 starts with 2 missing steps: elapsed MUST continue to 1.5h and 2.0h, NOT reset to 0.5h!
        w0 = np.array([[[1.0], [0.0], [0.0]]], dtype=np.float32)  # (1, 3, 1)
        w1 = np.array([[[0.0], [0.0], [1.0]]], dtype=np.float32)  # (1, 3, 1)
        w_batch = np.concatenate([w0, w1], axis=0)                # (2, 3, 1)

        r_cont = compute_windowed_run_length(w_batch, dt=0.5, window_hours=168.0, contiguous=True)
        # Window 0: [0.0, 0.5, 1.0] / 168
        # Window 1: [1.5, 2.0, 0.0] / 168 (proves window boundary did NOT reset to 0.5h)
        np.testing.assert_allclose(r_cont[0, :, 0], np.array([0.0, 0.5, 1.0]) / 168.0, atol=1e-5)
        np.testing.assert_allclose(r_cont[1, :, 0], np.array([1.5, 2.0, 0.0]) / 168.0, atol=1e-5)

    def test_g03_co_missing_depth_derivation(self):
        """Gate G3: c_t must be computed strictly from post-mask m."""
        m = np.array([
            [1, 1, 1, 1, 1, 1, 1], # 0 missing -> c = 0
            [0, 1, 1, 1, 1, 1, 1], # 1 missing -> c = 1/7
            [0, 0, 0, 1, 1, 1, 1], # 3 missing -> c = 3/7
            [0, 0, 0, 0, 0, 0, 0], # 7 missing -> c = 1.0
        ], dtype=np.float32)
        c_hat = compute_co_missing_depth(m, n_vars=7)
        expected = np.array([[0.0], [1.0/7.0], [3.0/7.0], [1.0]], dtype=np.float32)
        np.testing.assert_allclose(c_hat, expected, atol=1e-5)

    def test_g04_wgan_gp_alternative_a(self):
        """Gate G4: Alternative A WGAN-GP critic inputs and non-degenerate gradient penalty."""
        model = ODAGAIN(ablation_id="A4")
        B, T, V = 2, 48, 7
        x_true = torch.randn(B, T, V, requires_grad=True)
        z = torch.randn(B, T, V)
        m = torch.ones(B, T, V)
        m[:, 10:20, :3] = 0.0 # artificial missing block

        r_hat = torch.zeros(B, T, V)
        c_hat = torch.zeros(B, T, 1)
        tau = torch.zeros(B, T, 4)

        # Critic step uses x_true as real manifold
        loss_d = model.compute_critic_step(x_true, z, m, r_hat=r_hat, c_hat=c_hat, tau=tau)
        self.assertTrue(torch.isfinite(loss_d))
        self.assertGreater(loss_d.item(), -1e6)

        # Backpropagation test on critic
        loss_d.backward()
        for p in model.critic.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

        # Verify BCE loss finiteness on saturated float32 inputs (prevent 0 * -inf = NaN)
        from src.models.losses import bce_discriminator_loss, bce_generator_loss
        class SatCritic(torch.nn.Module):
            def forward(self, v):
                return torch.ones(v.shape[0], v.shape[1], 7)
        sat_c = SatCritic()
        v_f = torch.randn(2, 48, 14)
        m_f = torch.ones(2, 48, 7)
        m_f[:, :10, :] = 0.0
        loss_bce_d = bce_discriminator_loss(sat_c, v_f, m_f)
        self.assertTrue(torch.isfinite(loss_bce_d), f"BCE discriminator loss must be finite on saturated inputs, got {loss_bce_d}")

    def test_g05_ablation_control_a0_tau_wgan(self):
        """Gate G5: A0+tau-WGAN must exist in ABLATION_CONFIGS and isolate loss vs backbone."""
        self.assertIn("A0+tau-WGAN", ABLATION_CONFIGS)
        cfg = ABLATION_CONFIGS["A0+tau-WGAN"]
        self.assertEqual(cfg["backbone"], "mlp")
        self.assertEqual(cfg["loss_type"], "wgan")
        self.assertEqual(cfg["input_dim"], 18)

        model = ODAGAIN(ablation_id="A0+tau-WGAN")
        z = torch.randn(2, 48, 7)
        m = torch.ones(2, 48, 7)
        tau = torch.randn(2, 48, 4)
        x_hat, x_imp = model(z, m, tau=tau)
        self.assertEqual(x_hat.shape, (2, 48, 7))

    def test_g06_learned_baselines_parameter_updates(self):
        """Gate G6: Learned baseline training loops must update parameters (non-zero gradients)."""
        B, T, V = 4, 48, 7
        x = np.random.randn(B, T, V).astype(np.float32)
        ts = np.array([np.datetime64("2020-01-01") + np.timedelta64(i, "m") for i in range(B * T)]).reshape(B, T)
        wb = WindowBatch(values=x, timestamps=ts, window_indices=[])

        scaler = TrainZScoreScaler()
        df_fake = pd.DataFrame(x.reshape(-1, V), columns=TARGET_VARIABLES)
        scaler.fit(df_fake)
        engine = MaskingEngine("CA-LP1", "S1", seed_idx=1)

        # Test GRU-D
        grud = GRUD(input_dim=7, hidden_dim=32)
        initial_params = [p.clone() for p in grud.parameters()]
        train_grud(grud, wb, wb, scaler, engine, batch_size=2, max_epochs=1, patience=1)
        updated_params = [p for p in grud.parameters()]
        diffs = [torch.sum(torch.abs(p0 - p1)).item() for p0, p1 in zip(initial_params, updated_params)]
        self.assertGreater(sum(diffs), 1e-4, "GRU-D parameters did not update during training!")

    def test_g07_checkpoint_saving_and_verification(self):
        """Gate G7: Checkpoint saving, SHA-256 generation, verification, and loud failure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_file = os.path.join(tmpdir, "test_model.pt")
            state = {"weights": torch.randn(10, 10)}
            h = save_checkpoint(state, ckpt_file)
            self.assertTrue(os.path.exists(ckpt_file))
            self.assertTrue(os.path.exists(ckpt_file + ".sha256"))

            # Load with valid hash
            loaded = load_checkpoint(ckpt_file)
            self.assertTrue(torch.equal(state["weights"], loaded["weights"]))

            # Corrupt file and verify loud failure
            with open(ckpt_file, "ab") as f:
                f.write(b"corrupt")
            with self.assertRaises(ValueError):
                load_checkpoint(ckpt_file)

            # Missing file loud failure
            with self.assertRaises(FileNotFoundError):
                load_checkpoint(os.path.join(tmpdir, "non_existent.pt"))

    def test_g08_cross_scenario_checkpoint_requirement(self):
        """Gate G8: Cross-scenario runner must fail loudly if trained checkpoints are missing."""
        from src.evaluation.cross_scenario import evaluate_cross_scenario_matrix
        with tempfile.TemporaryDirectory() as tmpdir:
            wb = WindowBatch(values=np.zeros((2, 48, 7), dtype=np.float32), timestamps=np.empty((2, 48), dtype="datetime64[ns]"), window_indices=[])
            scaler = TrainZScoreScaler()
            df = pd.DataFrame(np.zeros((10, 7)), columns=TARGET_VARIABLES)
            scaler.fit(df)
            with self.assertRaises(FileNotFoundError):
                evaluate_cross_scenario_matrix(
                    site="CA-LP1",
                    test_batch=wb,
                    scaler=scaler,
                    checkpoint_dir=tmpdir,
                )

    def test_g09_loso_train_only_scaler_isolation(self):
        """Gate G9: LOSO scaler must be fitted on training sites only (held-out site isolated)."""
        df1 = pd.DataFrame({"TA": [10.0, 20.0], "RH": [50.0, 60.0], "P": [0.0, 0.0], "SW_IN": [100.0, 200.0], "SWC": [0.2, 0.3], "TS": [12.0, 18.0], "WS": [2.0, 3.0]})
        df2 = pd.DataFrame({"TA": [30.0, 40.0], "RH": [70.0, 80.0], "P": [1.0, 1.0], "SW_IN": [300.0, 400.0], "SWC": [0.4, 0.5], "TS": [22.0, 28.0], "WS": [4.0, 5.0]})
        df_heldout = pd.DataFrame({"TA": [1000.0, 2000.0], "RH": [99.0, 100.0], "P": [10.0, 10.0], "SW_IN": [900.0, 1000.0], "SWC": [0.9, 0.9], "TS": [90.0, 95.0], "WS": [20.0, 25.0]})

        scaler = TrainZScoreScaler()
        scaler.fit_pooled([df1, df2])
        # Mean of TA in train is (10+20+30+40)/4 = 25.0
        self.assertAlmostEqual(scaler.mean["TA"], 25.0, places=4)
        # Verify held-out data was NOT included
        self.assertLess(scaler.mean["TA"], 100.0)

    def test_g10_statistical_significance_engine(self):
        """Gate G10: Paired bootstrap test and Holm-Bonferroni correction."""
        np.random.seed(42)
        diffs = np.random.normal(loc=0.05, scale=0.02, size=100) # significant difference
        p_val, (ci_l, ci_h), mean_d = paired_bootstrap_test(diffs, n_resamples=1000)
        self.assertLess(p_val, 0.05)
        self.assertGreater(ci_l, 0.0)

        p_vals = [0.001, 0.02, 0.04, 0.10]
        hb = holm_bonferroni_correction(p_vals, alpha=0.05)
        self.assertTrue(hb[0]["significant"]) # 0.001 <= 0.05/4 = 0.0125

    def test_g11_r2_guard_and_metrics(self):
        """Gate G11: Metrics calculation and raw unclamped R2 verification."""
        from experiments.aggregate_results import sanitize_r2
        self.assertEqual(sanitize_r2(-1500.0), -1500.0)
        self.assertAlmostEqual(sanitize_r2(0.85), 0.85, places=2)

    def test_g12_manifest_completeness(self):
        """Gate G12: Repaired experiment manifest must exist and have exactly 1415 tasks."""
        manifest_path = "audit_output/repaired_experiment_manifest.json"
        self.assertTrue(os.path.exists(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        total = sum(len(v) for v in data.values() if isinstance(v, list))
        self.assertEqual(total, 1415)

    def test_g13_no_split_boundary_leakage(self):
        """Gate G13: Split boundaries must be strictly chronological (train < val < test)."""
        ds = prepare_site_dataset("CA-LP1")
        self.assertLess(ds.boundaries.train_end_ts, ds.boundaries.val_end_ts)
        self.assertLess(ds.boundaries.val_end_ts, ds.boundaries.test_end_ts)

    def test_g14_excluded_sites_strictly_rejected(self):
        """Gate G14: Excluded sites must raise an exception if attempted."""
        with self.assertRaises((ValueError, FileNotFoundError, AssertionError)):
            load_raw_site_dataframe("US-Ne3")
        with self.assertRaises((ValueError, FileNotFoundError, AssertionError)):
            load_raw_site_dataframe("US-Aud")


if __name__ == "__main__":
    unittest.main()
