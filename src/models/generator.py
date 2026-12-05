"""
Generator architectures per oda_gain_spec_v1.1.md Section 4.
- GRUGenerator (A1–A4): 1-layer unidirectional GRU (H=128) + linear readout 128 -> 7.
- MLPGenerator (A0, A0+tau): 2-layer MLP (128 hidden, ReLU) + linear readout 128 -> 7.
- Hard imputation: x_imp = m * x + (1 - m) * x_hat.
No activation on the final output (outputs are in normalized space).
"""
import torch
import torch.nn as nn


class GRUGenerator(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 7):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.readout = nn.Linear(hidden_dim, output_dim)

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        """
        g: (B, T, input_dim)
        Returns:
        x_hat: (B, T, output_dim)
        """
        gru_out, _ = self.gru(g)  # (B, T, hidden_dim)
        x_hat = self.readout(gru_out)  # (B, T, output_dim)
        return x_hat


class MLPGenerator(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, output_dim: int = 7):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        """
        g: (B, T, input_dim)
        Returns:
        x_hat: (B, T, output_dim)
        """
        return self.net(g)


def hard_imputation(x: torch.Tensor, m: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    """
    Hard replacement: observed values are preserved exactly.
    x_imp = m * x + (1 - m) * x_hat
    """
    return m * x + (1.0 - m) * x_hat
