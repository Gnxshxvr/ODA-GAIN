"""
Loss functions per oda_gain_spec_v1.1.md Section 9 and Specification Amendment 1.2-AMEND-01 (Alternative A).
- Reconstruction MSE on observed cells strictly.
- Alternative A: Non-degenerate canonical WGAN-GP critic and generator losses.
  * Real manifold input is v_real = [x_true; h]
  * Fake manifold input is v_fake = [x_imp; h]
  * Interpolation occurs along true physical line segment between x_true and x_hat
  * Component-wise 1-Lipschitz penalty on vector critic
- Canonical BCE discriminator and generator losses for vanilla GAIN ablations.
"""
from typing import Tuple
import torch
import torch.nn as nn
import torch.autograd as autograd


def reconstruction_loss(x: torch.Tensor, x_hat: torch.Tensor, m: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    MSE on observed cells strictly (m == 1.0).
    L_rec = sum(m * (x - x_hat)^2) / (sum(m) + eps)
    """
    diff_sq = (x - x_hat) ** 2
    masked_sq = m * diff_sq
    return torch.sum(masked_sq) / (torch.sum(m) + eps)


def compute_gradient_penalty(
    critic: nn.Module,
    real_input: torch.Tensor,
    fake_input: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Computes component-wise Alternative A WGAN-GP gradient penalty for vector-output critic.
    real_input: (B, T, 14) = [x_true; h]
    fake_input: (B, T, 14) = [x_imp; h]
    """
    B, T, D = real_input.shape
    epsilon = torch.rand(B, 1, 1, device=device).expand_as(real_input)
    interpolated = epsilon * fake_input + (1.0 - epsilon) * real_input
    interpolated.requires_grad_(True)

    was_training = critic.training
    critic.eval()
    try:
        # Critic score on interpolated input: (B, T, V) where V = 7
        scores = critic(interpolated)
        V = scores.shape[-1]

        # Compute gradient penalty component-wise across the V critic outputs
        gp_terms = []
        for j in range(V):
            score_j = scores[..., j]  # (B, T)
            grad_outputs = torch.ones_like(score_j)
            grads = autograd.grad(
                outputs=score_j,
                inputs=interpolated,
                grad_outputs=grad_outputs,
                create_graph=True,
                retain_graph=True,
                only_inputs=True,
            )[0]  # (B, T, D)
            # Flatten batch and time to compute L2 norm across input dimension D
            grads_flat = grads.reshape(-1, D)
            grad_norm = torch.sqrt(torch.sum(grads_flat ** 2, dim=1) + 1e-12)
            gp_j = torch.mean((grad_norm - 1.0) ** 2)
            gp_terms.append(gp_j)

        return torch.mean(torch.stack(gp_terms))
    finally:
        if was_training:
            critic.train()


def wgan_critic_loss(
    critic: nn.Module,
    v_fake: torch.Tensor,
    v_real: torch.Tensor,
    m: torch.Tensor,
    lambda_gp: float = 10.0,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Alternative A WGAN-GP critic loss:
    L_D = mean((1 - m) * s_fake) - mean(m * s_real) + lambda_gp * GP
    v_fake = [x_imp; h]
    v_real = [x_true; h]
    """
    s_fake = critic(v_fake)
    s_real = critic(v_real)

    # Critic maximizes real scores (m * s_real) and minimizes fake scores ((1 - m) * s_fake)
    fake_term = torch.mean((1.0 - m) * s_fake)
    real_term = torch.mean(m * s_real)
    base_loss = fake_term - real_term

    gp = compute_gradient_penalty(critic, v_real, v_fake, device=device)
    total_d_loss = base_loss + lambda_gp * gp

    return total_d_loss, base_loss, gp


def wgan_generator_loss(
    critic: nn.Module,
    v_fake: torch.Tensor,
    m: torch.Tensor,
    x: torch.Tensor,
    x_hat: torch.Tensor,
    alpha: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Alternative A WGAN-GP generator loss:
    L_G = -mean((1 - m) * s_fake) + alpha * L_rec
    """
    s_fake = critic(v_fake)
    adv_loss = -torch.mean((1.0 - m) * s_fake)
    l_rec = reconstruction_loss(x, x_hat, m)
    total_g_loss = adv_loss + alpha * l_rec

    return total_g_loss, adv_loss, l_rec


def bce_discriminator_loss(
    critic: nn.Module,
    v_fake: torch.Tensor,
    m: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    BCE loss for canonical GAIN discriminator with float32-safe clamping:
    D_prob = D([x_imp; h]) in (0, 1)
    L_D = -mean(m * log(D_prob) + (1 - m) * log(1 - D_prob))
    Clamping to [1e-6, 1.0 - 1e-6] prevents log(0) = -inf and 0 * -inf = NaN in float32.
    """
    d_prob = torch.clamp(critic(v_fake), min=eps, max=1.0 - eps)
    term_real = m * torch.log(d_prob)
    term_fake = (1.0 - m) * torch.log(1.0 - d_prob)
    loss = -torch.mean(term_real + term_fake)
    return loss


def bce_generator_loss(
    critic: nn.Module,
    v_fake: torch.Tensor,
    m: torch.Tensor,
    x: torch.Tensor,
    x_hat: torch.Tensor,
    alpha: float = 1.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    BCE generator loss with float32-safe clamping:
    L_G = -mean((1 - m) * log(D_prob)) + alpha * L_rec
    """
    d_prob = torch.clamp(critic(v_fake), min=eps, max=1.0 - eps)
    adv_loss = -torch.mean((1.0 - m) * torch.log(d_prob))
    l_rec = reconstruction_loss(x, x_hat, m)
    total_g_loss = adv_loss + alpha * l_rec
    return total_g_loss, adv_loss, l_rec
