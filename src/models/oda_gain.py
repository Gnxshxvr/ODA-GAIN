"""
Integrated ODA-GAIN model and full 7-tier ablation configurations per Section 13.
A0-BCE, A0-WGAN, A0+tau-BCE, A1, A2, A3, A4.
"""
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
from src.features.hint import sample_hint_torch
from src.models.critic import GainCritic
from src.models.generator import GRUGenerator, MLPGenerator, hard_imputation
from src.models.losses import (
    bce_discriminator_loss,
    bce_generator_loss,
    wgan_critic_loss,
    wgan_generator_loss,
)

ABLATION_CONFIGS = {
    "A0-BCE": {
        "backbone": "mlp",
        "inputs": ["z", "m"],
        "input_dim": 14,
        "loss_type": "bce",
        "description": "True canonical GAIN (MLP, z+m, BCE)",
    },
    "A0-WGAN": {
        "backbone": "mlp",
        "inputs": ["z", "m"],
        "input_dim": 14,
        "loss_type": "wgan",
        "description": "GAIN + WGAN-GP (MLP, z+m, WGAN-GP)",
    },
    "A0+tau-BCE": {
        "backbone": "mlp",
        "inputs": ["z", "m", "tau"],
        "input_dim": 18,
        "loss_type": "bce",
        "description": "MLP GAIN with temporal context (z+m+tau, BCE)",
    },
    "A0+tau-WGAN": {
        "backbone": "mlp",
        "inputs": ["z", "m", "tau"],
        "input_dim": 18,
        "loss_type": "wgan",
        "description": "MLP GAIN with temporal context (z+m+tau, Alternative A WGAN-GP)",
    },
    "A1": {
        "backbone": "gru",
        "inputs": ["z", "m", "tau"],
        "input_dim": 18,
        "loss_type": "wgan",
        "description": "Temporal GRU backbone (z+m+tau, WGAN-GP)",
    },
    "A2": {
        "backbone": "gru",
        "inputs": ["z", "m", "r_hat", "tau"],
        "input_dim": 25,
        "loss_type": "wgan",
        "description": "GRU + outage duration (z+m+r_hat+tau, WGAN-GP)",
    },
    "A3": {
        "backbone": "gru",
        "inputs": ["z", "m", "c_hat", "tau"],
        "input_dim": 19,
        "loss_type": "wgan",
        "description": "GRU + co-missing depth (z+m+c_hat+tau, WGAN-GP)",
    },
    "A4": {
        "backbone": "gru",
        "inputs": ["z", "m", "r_hat", "c_hat", "tau"],
        "input_dim": 26,
        "loss_type": "wgan",
        "description": "ODA-GAIN (GRU + r_hat + c_hat + tau, WGAN-GP)",
    },
}


class ODAGAIN(nn.Module):
    def __init__(
        self,
        ablation_id: str = "A4",
        hidden_dim: int = 128,
        output_dim: int = 7,
        p_hint: float = 0.9,
        alpha: float = 1.0,
        lambda_gp: float = 10.0,
    ):
        super().__init__()
        if ablation_id not in ABLATION_CONFIGS:
            raise ValueError(f"Unknown ablation ID '{ablation_id}'. Expected one of {list(ABLATION_CONFIGS.keys())}")

        self.ablation_id = ablation_id
        self.cfg = ABLATION_CONFIGS[ablation_id]
        self.input_dim = self.cfg["input_dim"]
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.loss_type = self.cfg["loss_type"]
        self.p_hint = p_hint
        self.alpha = alpha
        self.lambda_gp = lambda_gp

        # Generator
        if self.cfg["backbone"] == "gru":
            self.generator = GRUGenerator(self.input_dim, hidden_dim, output_dim)
        else:
            self.generator = MLPGenerator(self.input_dim, hidden_dim, output_dim)

        # Critic
        critic_mode = "bce" if self.loss_type == "bce" else "wgan"
        self.critic = GainCritic(
            input_dim=14,  # [x_imp; h] = 7 + 7 = 14
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            mode=critic_mode,
        )

    def assemble_generator_input(
        self,
        z: torch.Tensor,
        m: torch.Tensor,
        r_hat: Optional[torch.Tensor] = None,
        c_hat: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Assembles input tensor g_t based on the ablation configuration.
        """
        inputs = []
        for name in self.cfg["inputs"]:
            if name == "z":
                inputs.append(z)
            elif name == "m":
                inputs.append(m)
            elif name == "r_hat":
                if r_hat is None:
                    raise ValueError(f"Ablation '{self.ablation_id}' requires r_hat but none was provided.")
                inputs.append(r_hat)
            elif name == "c_hat":
                if c_hat is None:
                    raise ValueError(f"Ablation '{self.ablation_id}' requires c_hat but none was provided.")
                inputs.append(c_hat)
            elif name == "tau":
                if tau is None:
                    raise ValueError(f"Ablation '{self.ablation_id}' requires tau but none was provided.")
                inputs.append(tau)
        return torch.cat(inputs, dim=-1)

    def forward(
        self,
        z: torch.Tensor,
        m: torch.Tensor,
        r_hat: Optional[torch.Tensor] = None,
        c_hat: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward inference:
        Returns:
        x_hat: raw generator predictions (B, T, 7)
        x_imp: hard imputed output (B, T, 7)
        """
        g = self.assemble_generator_input(z, m, r_hat, c_hat, tau)
        x_hat = self.generator(g)
        x_imp = hard_imputation(z, m, x_hat)
        return x_hat, x_imp

    def compute_critic_step(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        m: torch.Tensor,
        r_hat: Optional[torch.Tensor] = None,
        c_hat: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
        device: torch.device = torch.device("cpu"),
    ) -> torch.Tensor:
        """
        Executes one critic update step calculation.
        """
        with torch.no_grad():
            g = self.assemble_generator_input(z, m, r_hat, c_hat, tau)
            x_hat = self.generator(g)
            x_imp = hard_imputation(x, m, x_hat)

        h = sample_hint_torch(m, p_hint=self.p_hint, device=device)
        v_fake = torch.cat([x_imp, h], dim=-1)  # (B, T, 14) = [x_imp; h]
        v_real = torch.cat([x, h], dim=-1)      # (B, T, 14) = [x_true; h] Alternative A

        if self.loss_type == "wgan":
            loss_d, _, _ = wgan_critic_loss(
                self.critic, v_fake, v_real, m, lambda_gp=self.lambda_gp, device=device
            )
        else:
            loss_d = bce_discriminator_loss(self.critic, v_fake, m)

        return loss_d

    def compute_generator_step(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        m: torch.Tensor,
        r_hat: Optional[torch.Tensor] = None,
        c_hat: Optional[torch.Tensor] = None,
        tau: Optional[torch.Tensor] = None,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Executes generator update step calculation.
        """
        g = self.assemble_generator_input(z, m, r_hat, c_hat, tau)
        x_hat = self.generator(g)
        x_imp = hard_imputation(x, m, x_hat)

        h = sample_hint_torch(m, p_hint=self.p_hint, device=device)
        v_fake = torch.cat([x_imp, h], dim=-1)

        if self.loss_type == "wgan":
            loss_g, adv_loss, l_rec = wgan_generator_loss(
                self.critic, v_fake, m, x, x_hat, alpha=self.alpha
            )
        else:
            loss_g, adv_loss, l_rec = bce_generator_loss(
                self.critic, v_fake, m, x, x_hat, alpha=self.alpha
            )

        return loss_g, adv_loss, l_rec
