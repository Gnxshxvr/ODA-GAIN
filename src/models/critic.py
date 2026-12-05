"""
Time-shared per-timestep Critic / Discriminator per oda_gain_spec_v1.1.md Section 5.
Input is consistently v_t = [x_imp_t ; h_t] in R^14.
Outputs 7 variable-wise real/fake decisions.
Supports WGAN mode (linear scores) and BCE mode (sigmoid probabilities).
"""
import torch
import torch.nn as nn


class GainCritic(nn.Module):
    def __init__(self, input_dim: int = 14, hidden_dim: int = 128, output_dim: int = 7, mode: str = "wgan", dropout: float = 0.0):
        super().__init__()
        assert mode in ["wgan", "bce"], f"Mode must be 'wgan' or 'bce', got {mode}"
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.mode = mode
        self.dropout_rate = dropout

        layers = [
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.extend([
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        ])
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, v: torch.Tensor) -> torch.Tensor:
        """
        v: (B, T, 14) = concat[x_imp, h]
        Returns:
        scores: (B, T, 7) real-valued if mode=='wgan', or probabilities in (0, 1) if mode=='bce'
        """
        out = self.net(v)
        if self.mode == "bce":
            out = torch.sigmoid(out)
        return out
