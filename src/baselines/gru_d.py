"""
GRU-D baseline per Che et al. (2018 Sci. Rep.).
Recurrent imputation with explicit exponential decay based on elapsed time delta_t.
"""
import torch
import torch.nn as nn


class TemporalDecay(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.w = nn.Linear(input_dim, output_dim)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        # gamma = exp(-max(0, W * delta + b))
        gamma = torch.exp(-torch.relu(self.w(delta)))
        return gamma


class GRUD(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Decay modules
        self.decay_x = TemporalDecay(input_dim, input_dim)
        self.decay_h = TemporalDecay(input_dim, hidden_dim)

        # GRU Cell components
        # Input to GRU cell is [x_decayed; m; gamma_x] -> 3 * input_dim
        cell_input_dim = 3 * input_dim
        self.gru_cell = nn.GRUCell(cell_input_dim, hidden_dim)

        # Readout
        self.readout = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor, m: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, V) normalized values (observed, zeroed when missing)
        m: (B, T, V) observation mask (1=observed, 0=missing)
        delta: (B, T, V) time elapsed since last valid observation
        Returns:
        x_imp: (B, T, V) imputed tensor
        """
        B, T, V = x.shape
        h = torch.zeros(B, self.hidden_dim, device=x.device)
        last_obs = torch.zeros(B, V, device=x.device)

        imputed_steps = []
        raw_steps = []

        for t in range(T):
            x_t = x[:, t, :]
            m_t = m[:, t, :]
            d_t = delta[:, t, :]

            # Decays
            gamma_x = self.decay_x(d_t)
            gamma_h = self.decay_h(d_t)

            # Decay hidden state
            h_decayed = gamma_h * h

            # Replace missing x_t with decayed last observed value
            x_decayed = m_t * x_t + (1.0 - m_t) * (gamma_x * last_obs)

            # Combine inputs for GRU cell
            cell_in = torch.cat([x_decayed, m_t, gamma_x], dim=-1)
            h = self.gru_cell(cell_in, h_decayed)

            # Imputation estimate
            x_hat_t = self.readout(h)
            x_imp_t = m_t * x_t + (1.0 - m_t) * x_hat_t
            raw_steps.append(x_hat_t)
            imputed_steps.append(x_imp_t)

            # Update last observed
            last_obs = m_t * x_t + (1.0 - m_t) * last_obs

        x_hat = torch.stack(raw_steps, dim=1)
        x_imp = torch.stack(imputed_steps, dim=1)
        return x_hat, x_imp
