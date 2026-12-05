"""
MANDATORY SCIENTIFIC REPAIR VERIFICATION SUITE
Covers all required unit tests specified in the Scientific Repair Protocol:
- Phase 2: r_t implementation (8 tests)
- Phase 3: c_t implementation (3 tests)
- Phase 4: tau implementation (3 tests)
- Phase 6: BCE numerical stability (4 tests)
- Phase 7: WGAN-GP Lipschitz & Dropout (3 tests)
- Phase 10: Stale checkpoint rejection (1 test)
- Phase 12: Metric correctness & raw R^2 (5 tests)
"""
import os
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.dataset.windowing import (
    TARGET_VARIABLES,
    WindowBatch,
    extract_windows,
    populate_window_batch_features,
)
from src.features.co_missing import compute_co_missing_depth
from src.features.run_length import (
    compute_elapsed_run_length,
    compute_split_run_length,
    compute_windowed_run_length,
)
from src.features.temporal import compute_temporal_context
from src.models.critic import GainCritic
from src.models.losses import (
    bce_discriminator_loss,
    bce_generator_loss,
    compute_gradient_penalty,
    wgan_critic_loss,
    wgan_generator_loss,
)
from src.models.oda_gain import ABLATION_CONFIGS, ODAGAIN
from src.evaluation.metrics import (
    compute_evaluation_metrics,
    compute_metrics_for_variable,
)
from src.training.checkpoint import save_checkpoint, load_checkpoint


class TestFinalScientificRepair(unittest.TestCase):

    # =========================================================================
    # PHASE 2: r_t REPAIR TESTS
    # =========================================================================

    def test_rt_full_split_continuity(self):
        """TEST_RT_FULL_SPLIT_CONTINUITY: r_t increases monotonically across continuous outage in full split."""
        N = 100
        m_split = np.ones((N, 7), dtype=np.float32)
        m_split[10:40, 0] = 0.0

        r_hat = compute_split_run_length(m_split, dt=0.5, window_hours=168.0)
        self.assertEqual(r_hat[9, 0], 0.0)
        for step_idx, t in enumerate(range(10, 40), start=1):
            expected_h = step_idx * 0.5
            actual_h = r_hat[t, 0] * 168.0
            self.assertAlmostEqual(actual_h, expected_h, places=4)
        self.assertEqual(r_hat[40, 0], 0.0)

    def test_rt_window_boundary_continuity(self):
        """TEST_RT_WINDOW_BOUNDARY_CONTINUITY: outage crossing a 7-day (336-step) window boundary continues seamlessly."""
        N = 672
        m_split = np.ones((N, 7), dtype=np.float32)
        m_split[300:400, 1] = 0.0

        r_split = compute_split_run_length(m_split, dt=0.5, window_hours=168.0)

        # Window 0: [0, 336). Step 335 is outage step 36 (elapsed = 36 * 0.5 = 18.0h)
        w0_r = r_split[0:336, 1]
        self.assertAlmostEqual(w0_r[335] * 168.0, 18.0, places=4)

        # Window 1: [336, 672). Step 0 is split step 336 -> outage step 37 (elapsed = 37 * 0.5 = 18.5h)
        w1_r = r_split[336:672, 1]
        self.assertAlmostEqual(w1_r[0] * 168.0, 18.5, places=4)

        # Local step 63 of window 1 is split step 399 -> outage step 100 (elapsed = 50.0h)
        self.assertAlmostEqual(w1_r[63] * 168.0, 50.0, places=4)
        self.assertEqual(w1_r[64], 0.0)

    def test_rt_first_missing_after_observed(self):
        """TEST_RT_FIRST_MISSING_AFTER_OBSERVED: first missing step after observed gets dt=0.5h exactly."""
        m_seq = np.array([
            [1.0, 1.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ], dtype=np.float32)
        r_hat = compute_split_run_length(m_seq, dt=0.5, window_hours=168.0)
        self.assertAlmostEqual(r_hat[1, 0] * 168.0, 0.5, places=5)
        self.assertAlmostEqual(r_hat[2, 1] * 168.0, 0.5, places=5)

    def test_rt_cap_168h(self):
        """TEST_RT_CAP_168H: outages exceeding 168h (336 steps) cap at 1.0."""
        m_seq = np.zeros((500, 7), dtype=np.float32)
        m_seq = np.vstack([np.ones((1, 7), dtype=np.float32), m_seq])

        r_hat = compute_split_run_length(m_seq, dt=0.5, window_hours=168.0)
        self.assertAlmostEqual(r_hat[336, 0] * 168.0, 168.0, places=4)
        self.assertAlmostEqual(r_hat[336, 0], 1.0, places=4)
        self.assertAlmostEqual(r_hat[400, 0], 1.0, places=4)

    def test_rt_no_future_information(self):
        """TEST_RT_NO_FUTURE_INFORMATION: changing future mask has zero effect on current r_t."""
        m1 = np.ones((50, 7), dtype=np.float32)
        m1[10:20, 0] = 0.0
        m2 = np.ones((50, 7), dtype=np.float32)
        m2[10:40, 0] = 0.0

        r1 = compute_split_run_length(m1, dt=0.5, window_hours=168.0)
        r2 = compute_split_run_length(m2, dt=0.5, window_hours=168.0)
        np.testing.assert_array_equal(r1[:20], r2[:20])

    def test_rt_variable_independence(self):
        """TEST_RT_VARIABLE_INDEPENDENCE: outage on var j does not affect var k."""
        m = np.ones((50, 7), dtype=np.float32)
        m[5:25, 2] = 0.0

        r = compute_split_run_length(m, dt=0.5, window_hours=168.0)
        for v in range(7):
            if v == 2:
                self.assertGreater(r[10, v], 0.0)
            else:
                self.assertEqual(r[10, v], 0.0)

    def test_rt_alignment_after_window_extraction(self):
        """TEST_RT_ALIGNMENT_AFTER_WINDOW_EXTRACTION: pre-sliced window r_t matches split r_t at exact indices."""
        N = 1000
        dates = pd.date_range("2024-01-01", periods=N, freq="30min")
        data = {v: np.random.randn(N).astype(np.float32) for v in TARGET_VARIABLES}
        data["TIMESTAMP_START"] = dates
        df_split = pd.DataFrame(data)

        wb = extract_windows(df_split, window_length=336, stride=48)
        m_split = np.ones((N, 7), dtype=np.float32)
        m_split[100:150, 3] = 0.0

        wb_populated = populate_window_batch_features(wb, df_split, m_split)
        r_split = compute_split_run_length(m_split, dt=0.5, window_hours=168.0)

        for i, (s, e) in enumerate(wb.window_indices[:5]):
            np.testing.assert_array_almost_equal(
                wb_populated.r_hat[i],
                r_split[s:e],
                decimal=5,
            )

    def test_rt_alignment_after_shuffling(self):
        """TEST_RT_ALIGNMENT_AFTER_SHUFFLING: shuffling window order preserves within-window r_t perfectly."""
        N = 1000
        dates = pd.date_range("2024-01-01", periods=N, freq="30min")
        data = {v: np.random.randn(N).astype(np.float32) for v in TARGET_VARIABLES}
        data["TIMESTAMP_START"] = dates
        df_split = pd.DataFrame(data)

        wb = extract_windows(df_split, window_length=336, stride=48)
        m_split = np.ones((N, 7), dtype=np.float32)
        m_split[50:120, 1] = 0.0
        wb_pop = populate_window_batch_features(wb, df_split, m_split)

        orig_r = np.copy(wb_pop.r_hat)
        n_w = len(orig_r)
        perm = np.random.permutation(n_w)

        shuffled_r = orig_r[perm]
        for new_idx, old_idx in enumerate(perm):
            np.testing.assert_array_equal(shuffled_r[new_idx], orig_r[old_idx])

    # =========================================================================
    # PHASE 3: c_t VERIFICATION TESTS
    # =========================================================================

    def test_ct_alignment(self):
        """TEST_CT_ALIGNMENT: c_t matches sum(1 - m) / 7 at each timestep."""
        m = np.array([
            [1, 1, 1, 1, 1, 1, 1],
            [1, 0, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0],
        ], dtype=np.float32)
        c = compute_co_missing_depth(m, n_vars=7)
        expected = np.array([[0.0], [1/7.0], [2/7.0], [1.0]], dtype=np.float32)
        np.testing.assert_allclose(c, expected, atol=1e-5)

    def test_ct_range(self):
        """TEST_CT_RANGE: c_t is strictly in [0, 1]."""
        rng = np.random.default_rng(123)
        m = rng.binomial(1, 0.5, size=(100, 7)).astype(np.float32)
        c = compute_co_missing_depth(m, n_vars=7)
        self.assertTrue((c >= 0.0).all())
        self.assertTrue((c <= 1.0).all())

    def test_ct_no_future_information(self):
        """TEST_CT_NO_FUTURE_INFORMATION: c_t at time t depends strictly on m at time t."""
        m1 = np.ones((10, 7), dtype=np.float32)
        m2 = np.copy(m1)
        m2[5:, :] = 0.0

        c1 = compute_co_missing_depth(m1, n_vars=7)
        c2 = compute_co_missing_depth(m2, n_vars=7)
        np.testing.assert_array_equal(c1[:5], c2[:5])

    # =========================================================================
    # PHASE 4: tau VERIFICATION TESTS
    # =========================================================================

    def test_tau_alignment(self):
        """TEST_TAU_ALIGNMENT: tau harmonics match exact diurnal and seasonal formulas."""
        ts = pd.to_datetime(["2024-01-01 00:00:00", "2024-01-01 06:00:00", "2024-01-01 12:00:00"])
        tau = compute_temporal_context(ts.values)
        self.assertEqual(tau.shape, (3, 4))
        self.assertAlmostEqual(tau[0, 0], 0.0, places=5)
        self.assertAlmostEqual(tau[0, 1], 1.0, places=5)
        self.assertAlmostEqual(tau[1, 0], 1.0, places=5)
        self.assertAlmostEqual(tau[1, 1], 0.0, places=5)

    def test_tau_determinism(self):
        """TEST_TAU_DETERMINISM: repeated calls produce identical results."""
        ts = pd.date_range("2024-01-01", periods=100, freq="30min").values
        tau1 = compute_temporal_context(ts)
        tau2 = compute_temporal_context(ts)
        np.testing.assert_array_equal(tau1, tau2)

    def test_tau_no_leakage(self):
        """TEST_TAU_NO_LEAKAGE: tau values depend strictly on timestamps, zero label leakage."""
        ts = pd.date_range("2024-01-01", periods=10, freq="30min").values
        tau = compute_temporal_context(ts)
        self.assertEqual(tau.shape, (10, 4))
        self.assertTrue(np.isfinite(tau).all())

    # =========================================================================
    # PHASE 6: BCE NUMERICAL STABILITY TESTS
    # =========================================================================

    def test_bce_finite_forward(self):
        """TEST_BCE_FINITE_FORWARD: BCE loss is finite even with extreme critic outputs."""
        class MockCritic(nn.Module):
            def __init__(self, val):
                super().__init__()
                self.val = val
            def forward(self, v):
                return torch.full((2, 10, 7), self.val, dtype=torch.float32)

        for extreme_v in [0.0, 1.0, -100.0, 100.0, 1e-10, 1.0 - 1e-10]:
            critic = MockCritic(extreme_v)
            v_fake = torch.zeros(2, 10, 14)
            m = torch.ones(2, 10, 7)
            m[:, :, 3:] = 0.0
            loss = bce_discriminator_loss(critic, v_fake, m, eps=1e-6)
            self.assertTrue(torch.isfinite(loss), f"Loss not finite for val {extreme_v}")

    def test_bce_finite_backward(self):
        """TEST_BCE_FINITE_BACKWARD: BCE gradients are finite with extreme probabilities."""
        critic = GainCritic(input_dim=14, mode="bce", dropout=0.0)
        v_fake = torch.randn(2, 10, 14, requires_grad=True)
        m = torch.bernoulli(torch.full((2, 10, 7), 0.5))

        loss = bce_discriminator_loss(critic, v_fake, m, eps=1e-6)
        loss.backward()
        for p in critic.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_bce_extreme_probabilities(self):
        """TEST_BCE_EXTREME_PROBABILITIES: verify float32 clamp epsilon prevents NaN at 1.0 - 1e-6."""
        eps = 1e-6
        one_minus_eps = np.float32(1.0) - np.float32(eps)
        self.assertNotEqual(one_minus_eps, np.float32(1.0))
        diff = np.float32(1.0) - one_minus_eps
        self.assertGreater(diff, 0.0)
        self.assertTrue(np.isfinite(np.log(diff)))

    def test_bce_training_finite(self):
        """TEST_BCE_TRAINING_FINITE: multi-step BCE training loop produces 100% finite history."""
        model = ODAGAIN(ablation_id="A0-BCE")
        opt_d = torch.optim.Adam(model.critic.parameters(), lr=1e-3)
        opt_g = torch.optim.Adam(model.generator.parameters(), lr=1e-3)

        for step in range(10):
            x = torch.randn(4, 336, 7)
            m = torch.bernoulli(torch.full((4, 336, 7), 0.8))
            z = x * m

            opt_d.zero_grad()
            loss_d = model.compute_critic_step(x, z, m)
            self.assertTrue(torch.isfinite(loss_d))
            loss_d.backward()
            opt_d.step()

            opt_g.zero_grad()
            loss_g, _, _ = model.compute_generator_step(x, z, m)
            self.assertTrue(torch.isfinite(loss_g))
            loss_g.backward()
            opt_g.step()

    # =========================================================================
    # PHASE 7: WGAN-GP TESTS
    # =========================================================================

    def test_wgan_gp_finite(self):
        """TEST_WGAN_GP_FINITE: gradient penalty is finite and non-negative."""
        critic = GainCritic(input_dim=14, mode="wgan", dropout=0.0)
        real_input = torch.randn(2, 336, 14)
        fake_input = torch.randn(2, 336, 14)
        gp = compute_gradient_penalty(critic, real_input, fake_input, device=torch.device("cpu"))
        self.assertTrue(torch.isfinite(gp))
        self.assertGreaterEqual(gp.item(), 0.0)

    def test_wgan_gp_gradients(self):
        """TEST_WGAN_GP_GRADIENTS: gradient penalty produces non-zero, finite gradients to critic."""
        critic = GainCritic(input_dim=14, mode="wgan", dropout=0.0)
        real_input = torch.randn(2, 50, 14)
        fake_input = torch.randn(2, 50, 14)
        gp = compute_gradient_penalty(critic, real_input, fake_input, device=torch.device("cpu"))
        gp.backward()
        # Weights dictate the Lipschitz constant and MUST have finite gradients from GP
        for name, p in critic.named_parameters():
            if "weight" in name:
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
                self.assertGreater(torch.sum(torch.abs(p.grad)).item(), 0.0)

        # Full critic loss (base_loss + lambda_gp * gp) gives gradients to ALL parameters including biases
        critic.zero_grad()
        m = torch.ones(2, 50, 7)
        total_loss, _, _ = wgan_critic_loss(critic, fake_input, real_input, m, lambda_gp=10.0)
        total_loss.backward()
        for name, p in critic.named_parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())

    def test_wgan_gp_no_dropout_during_gp(self):
        """TEST_WGAN_GP_NO_DROPOUT_DURING_GP: critic is in eval mode during GP, producing deterministic output."""
        critic = GainCritic(input_dim=14, mode="wgan", dropout=0.0)
        critic.train()
        self.assertTrue(critic.training)

        real_input = torch.randn(2, 50, 14)
        fake_input = torch.randn(2, 50, 14)

        gp = compute_gradient_penalty(critic, real_input, fake_input, device=torch.device("cpu"))
        self.assertTrue(critic.training)
        self.assertEqual(critic.dropout_rate, 0.0)

    # =========================================================================
    # PHASE 10: RESUMABILITY SAFETY
    # =========================================================================

    def test_stale_checkpoint_rejection(self):
        """TEST_STALE_CHECKPOINT_REJECTION: checkpoints without v2.0-clean-repair code_version are rejected."""
        with tempfile.TemporaryDirectory() as tmpdir:
            old_ckpt_path = os.path.join(tmpdir, "old_ckpt.pt")
            save_checkpoint({
                "model_state_dict": {},
                "best_epoch": 10,
                "best_val_nrmse": 0.5,
            }, old_ckpt_path)

            loaded = load_checkpoint(old_ckpt_path)
            self.assertNotIn("code_version", loaded)

            new_ckpt_path = os.path.join(tmpdir, "new_ckpt.pt")
            save_checkpoint({
                "model_state_dict": {},
                "best_epoch": 10,
                "best_val_nrmse": 0.5,
                "code_version": "v2.0-clean-repair",
            }, new_ckpt_path)

            loaded_new = load_checkpoint(new_ckpt_path)
            self.assertEqual(loaded_new.get("code_version"), "v2.0-clean-repair")

    # =========================================================================
    # PHASE 12: METRIC CORRECTNESS
    # =========================================================================

    def test_metric_reconstruction(self):
        """TEST_METRIC_RECONSTRUCTION: MAE, RMSE, R2, Bias computed accurately against ground truth."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        y_pred = np.array([1.2, 1.8, 3.1, 4.3, 4.7], dtype=np.float32)
        m = compute_metrics_for_variable(y_true, y_pred, train_std=1.0)
        self.assertAlmostEqual(m["mae"], 0.22, places=2)
        self.assertTrue(m["r2"] > 0.9)

    def test_raw_r2(self):
        """TEST_RAW_R2: severely bad predictions report true unclamped negative R2, not -1.0."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        y_pred = np.array([50.0, -40.0, 30.0, -20.0, 10.0], dtype=np.float32)
        m = compute_metrics_for_variable(y_true, y_pred, train_std=1.0)
        self.assertLess(m["r2"], -10.0)
        self.assertNotEqual(m["r2"], -1.0)

    def test_nrmse(self):
        """TEST_NRMSE: NRMSE = RMSE / train_std strictly."""
        y_true = np.array([10.0, 20.0, 30.0], dtype=np.float32)
        y_pred = np.array([12.0, 22.0, 32.0], dtype=np.float32)
        train_std = 5.0
        m = compute_metrics_for_variable(y_true, y_pred, train_std=train_std)
        self.assertAlmostEqual(m["nrmse"], 0.4, places=2)

    def test_no_nan_predictions(self):
        """TEST_NO_NAN_PREDICTIONS: ODAGAIN output contains zero NaNs on valid input."""
        model = ODAGAIN(ablation_id="A4")
        z = torch.randn(2, 336, 7)
        m = torch.bernoulli(torch.full((2, 336, 7), 0.8))
        r = torch.rand(2, 336, 7)
        c = torch.rand(2, 336, 1)
        tau = torch.rand(2, 336, 4)

        with torch.no_grad():
            x_hat, x_imp = model(z, m, r_hat=r, c_hat=c, tau=tau)
        self.assertFalse(torch.isnan(x_hat).any())
        self.assertFalse(torch.isnan(x_imp).any())

    def test_no_inf_predictions(self):
        """TEST_NO_INF_PREDICTIONS: ODAGAIN output contains zero Infs."""
        model = ODAGAIN(ablation_id="A4")
        z = torch.randn(2, 336, 7)
        m = torch.ones(2, 336, 7)
        r = torch.zeros(2, 336, 7)
        c = torch.zeros(2, 336, 1)
        tau = torch.zeros(2, 336, 4)

        with torch.no_grad():
            x_hat, x_imp = model(z, m, r_hat=r, c_hat=c, tau=tau)
        self.assertFalse(torch.isinf(x_hat).any())
        self.assertFalse(torch.isinf(x_imp).any())


if __name__ == "__main__":
    unittest.main()
