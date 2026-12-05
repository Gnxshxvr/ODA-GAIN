"""
Unit tests for Generator, Critic, Losses, and Ablation Matrix.
"""
import unittest
import torch
from src.models.critic import GainCritic
from src.models.generator import GRUGenerator, MLPGenerator, hard_imputation
from src.models.losses import (
    bce_discriminator_loss,
    bce_generator_loss,
    compute_gradient_penalty,
    reconstruction_loss,
    wgan_critic_loss,
    wgan_generator_loss,
)
from src.models.oda_gain import ABLATION_CONFIGS, ODAGAIN


class TestModelArchitectures(unittest.TestCase):

    def setUp(self):
        self.B = 4
        self.T = 48
        self.V = 7
        self.device = torch.device("cpu")

    def test_generator_shapes_and_hard_imputation(self):
        # A4 input dim = 26
        g_in = torch.randn(self.B, self.T, 26)
        gen = GRUGenerator(input_dim=26, hidden_dim=128, output_dim=7)
        x_hat = gen(g_in)
        self.assertEqual(x_hat.shape, (self.B, self.T, self.V))

        # Check hard replacement
        x_true = torch.randn(self.B, self.T, self.V)
        m = torch.ones(self.B, self.T, self.V)
        m[:, :, 0] = 0.0  # Variable 0 missing
        x_imp = hard_imputation(x_true, m, x_hat)

        # Observed entries (m==1) must match x_true exactly
        self.assertTrue(torch.allclose(x_imp[:, :, 1:], x_true[:, :, 1:]))
        # Missing entries (m==0) must match x_hat exactly
        self.assertTrue(torch.allclose(x_imp[:, :, 0], x_hat[:, :, 0]))

    def test_critic_input_and_output(self):
        v = torch.randn(self.B, self.T, 14)
        critic_wgan = GainCritic(input_dim=14, hidden_dim=128, output_dim=7, mode="wgan")
        scores = critic_wgan(v)
        self.assertEqual(scores.shape, (self.B, self.T, self.V))

        critic_bce = GainCritic(input_dim=14, hidden_dim=128, output_dim=7, mode="bce")
        probs = critic_bce(v)
        self.assertEqual(probs.shape, (self.B, self.T, self.V))
        self.assertTrue(torch.all(probs >= 0.0) and torch.all(probs <= 1.0))

    def test_gradient_penalty_computation(self):
        critic = GainCritic(input_dim=14, hidden_dim=64, output_dim=7, mode="wgan")
        v_real = torch.randn(self.B, self.T, 14)
        v_fake = torch.randn(self.B, self.T, 14)
        gp = compute_gradient_penalty(critic, v_real, v_fake, self.device)
        self.assertTrue(torch.isfinite(gp))
        self.assertTrue(gp.item() >= 0.0)

    def test_all_ablation_configurations(self):
        z = torch.randn(self.B, self.T, 7)
        m = torch.ones(self.B, self.T, 7)
        r_hat = torch.rand(self.B, self.T, 7)
        c_hat = torch.rand(self.B, self.T, 1)
        tau = torch.randn(self.B, self.T, 4)
        x = torch.randn(self.B, self.T, 7)

        for ab_id in ABLATION_CONFIGS.keys():
            model = ODAGAIN(ablation_id=ab_id)
            x_hat, x_imp = model(z, m, r_hat=r_hat, c_hat=c_hat, tau=tau)
            self.assertEqual(x_hat.shape, (self.B, self.T, 7))
            self.assertEqual(x_imp.shape, (self.B, self.T, 7))

            # Critic step
            loss_d = model.compute_critic_step(x, z, m, r_hat=r_hat, c_hat=c_hat, tau=tau)
            self.assertTrue(torch.isfinite(loss_d))

            # Generator step
            loss_g, adv, rec = model.compute_generator_step(x, z, m, r_hat=r_hat, c_hat=c_hat, tau=tau)
            self.assertTrue(torch.isfinite(loss_g))
            self.assertTrue(torch.isfinite(rec))


if __name__ == "__main__":
    unittest.main()
