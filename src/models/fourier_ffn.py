"""
Fourier + FFN model

Signal extraction: Fast Fourier Transform (pre-specified filter)
Allocation: FeedForward Neural Network trained on Sharpe ratio objective

The FFT decomposes the 30-day cumulative residual window into frequency
components. The FFN then learns which frequency patterns predict
profitable trades.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class FourierFFN(nn.Module):
    """
    Fourier + Feedforward Network model.

    Architecture:
        1. FFT: 30-day window → 30 frequency coefficients (fixed transform)
        2. FFN: 30 coefficients → hidden layers → 1 portfolio weight

    The FFT is not learned — it is a fixed mathematical transform.
    The FFN is learned — it figures out which frequencies matter.
    """

    def __init__(self, lookback: int = 30, hidden_dims: list = None):
        super().__init__()
        self.lookback = lookback

        # default hidden layer sizes from paper Appendix C.A
        # input(30) → hidden(16) → hidden(8) → hidden(4) → output(1)
        if hidden_dims is None:
            hidden_dims = [16, 8, 4]

        # build the FFN layers
        layers = []
        in_dim = lookback   # FFT output has same size as input

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=0.25))
            in_dim = h_dim

        # final layer: output is a single weight (no activation)
        layers.append(nn.Linear(in_dim, 1))

        self.ffn = nn.Sequential(*layers)

    def extract_signal(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies FFT to extract frequency signal from raw window.

        x shape: (batch, lookback)
        output shape: (batch, lookback)

        We use the real FFT and take the amplitude (absolute value)
        of each frequency component — how strongly that frequency
        is present in the 30-day window.

        Note: rfft on a 30-point signal returns 16 complex numbers.
        We pad back to 30 so FFN input dimension stays consistent.
        """
        # move to CPU for FFT — MPS has a known issue with rfft
        device = x.device
        x_cpu = x.cpu()

        # torch.fft.rfft returns complex tensor
        # we use absolute value (amplitude) of each frequency
        fft_out   = torch.fft.rfft(x_cpu, n=self.lookback, dim=-1)
        amplitude = torch.abs(fft_out)   # shape (batch, lookback//2 + 1)

        # pad back to lookback size so FFN input dim stays consistent
        pad_size = self.lookback - amplitude.shape[-1]
        if pad_size > 0:
            amplitude = torch.nn.functional.pad(amplitude, (0, pad_size))

        # move back to original device (mps, cuda, or cpu)
        return amplitude.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (batch, lookback)
        output shape: (batch,) — one weight per sample
        """
        signal = self.extract_signal(x)   # (batch, lookback)
        weight = self.ffn(signal)          # (batch, 1)
        return weight.squeeze(-1)          # (batch,)


def sharpe_loss(
        weights: torch.Tensor,
        returns: torch.Tensor,
        t_idx: torch.Tensor,
) -> torch.Tensor:
    """
    Correct Sharpe loss — groups by day then computes portfolio returns.

    This is the key difference from standard ML — we don't minimize
    prediction error, we directly maximize risk-adjusted return.

    Parameters
    ----------
    weights : (N,) portfolio weights for N stock-day pairs in batch
    returns : (N,) actual next-day residual returns
    t_idx   : (N,) day index for each sample — used to group by day

    Steps:
        1. For each unique day in the batch:
           a. Get all stocks active that day
           b. Normalize their weights (leverage constraint)
           c. Compute portfolio return = sum(weight * return)
        2. Compute Sharpe across those daily portfolio returns

    Why group by day:
        Without grouping, std is computed across stock-day pairs —
        not across daily portfolio returns. The model then learns
        to make each individual (weight * return) positive, which
        is not the same as building a profitable portfolio each day.
    """
    unique_days   = torch.unique(t_idx)
    daily_returns = []

    for day in unique_days:
        mask = t_idx == day
        w = weights[mask]
        r = returns[mask]

        # normalize: |weights| sum to 1 (leverage constraint)
        abs_sum = w.abs().sum()
        if abs_sum > 1e-8:
            w = w / abs_sum

        # portfolio return for this day
        daily_ret = (w * r).sum()
        daily_returns.append(daily_ret)

    # stack into tensor — shape (num_unique_days_in_batch,)
    daily_returns = torch.stack(daily_returns)

    # need at least 2 days to compute meaningful std
    if len(daily_returns) < 2:
        return torch.tensor(0.0, requires_grad=True)

    mean_ret = daily_returns.mean()
    std_ret  = daily_returns.std()

    if std_ret < 1e-8:
        return torch.tensor(0.0, requires_grad=True)

    # negative because we minimize loss but want to maximize Sharpe
    sharpe = mean_ret / std_ret
    return -sharpe


if __name__ == "__main__":
    # quick sanity check — no real data needed
    model = FourierFFN(lookback=30, hidden_dims=[16, 8, 4])
    print("Model architecture:")
    print(model)

    # count parameters
    n_params = sum(p.numel() for p in model.parameters()
                   if p.requires_grad)
    print(f"\nTrainable parameters: {n_params:,}")

    # test forward pass with random data
    batch_size = 64
    x = torch.randn(batch_size, 30)    # fake 30-day windows
    r = torch.randn(batch_size)         # fake returns

    # fake t_idx: split 64 samples across 4 days (16 stocks per day)
    t_idx = torch.repeat_interleave(torch.arange(4), 16)

    weights = model(x)
    print(f"\nInput shape  : {x.shape}")
    print(f"Output shape : {weights.shape}")

    loss = sharpe_loss(weights, r, t_idx)
    print(f"Sharpe loss  : {loss.item():.4f}")
    print(f"Unique days in batch: {torch.unique(t_idx).shape[0]}")
    print("\nForward pass works.")