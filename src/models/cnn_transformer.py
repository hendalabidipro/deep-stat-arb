"""
CNN + Transformer model — Section II.D.3 and Appendix B.C of
Guijarro-Ordonez, Pelger & Zanotti (2022).

Architecture:
    1. CNN (2 layers, D=8 filters, Dsize=2)
       Local pattern detection — what patterns exist and when?
    2. Transformer (H=4 attention heads)
       Global temporal dependencies — how do patterns relate?
    3. FFN (allocation)
       Maps global signal to portfolio weight.

All trained end-to-end on negative Sharpe ratio loss.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """
    One convolutional layer with instance normalization and residual
    connection — exactly as described in Appendix B.C of the paper.

    Instance normalization: normalizes each sample independently.
    Speeds up training and prevents vanishing gradients.

    Residual connection: adds the input back to the output.
    Helps gradients flow through deep networks.
    """

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=kernel_size - 1,   # causal padding — no look-ahead
        )
        self.norm = nn.InstanceNorm1d(out_channels, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (batch, channels, time)
        """
        out = self.conv(x)
        # trim to original length (causal padding adds extra steps)
        out = out[:, :, :x.shape[2]]
        out = self.norm(out)
        out = F.relu(out)
        return out


class CNNTransformer(nn.Module):
    """
    Full CNN + Transformer model from the paper.

    Parameters (matching paper's benchmark):
        D        = 8    number of convolutional filters
        Dsize    = 2    convolutional filter size
        H        = 4    number of attention heads
        lookback = 30   input window size
    """

    def __init__(
        self,
        lookback: int = 30,
        D: int = 8,          # number of filters
        Dsize: int = 2,      # filter size
        H: int = 4,          # attention heads
    ):
        super().__init__()
        self.lookback = lookback
        self.D = D
        self.H = H

        # --- Stage 1: CNN ---
        # layer 1: 1 input channel → D filters
        self.conv1 = ConvBlock(
            in_channels=1,
            out_channels=D,
            kernel_size=Dsize,
        )
        # layer 2: D filters → D filters (learns interactions between filters)
        self.conv2 = ConvBlock(
            in_channels=D,
            out_channels=D,
            kernel_size=Dsize,
        )

        # --- Stage 2: Transformer ---
        # standard PyTorch transformer encoder layer
        # d_model=D must be divisible by nhead=H
        # paper: D=8, H=4 so D/H = 2 per head
        self.transformer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=H,
            dim_feedforward=D * 2,    # paper uses 2D hidden units
            dropout=0.25,
            batch_first=True,         # (batch, time, features)
        )

        # --- Stage 3: FFN allocation ---
        # takes the signal at the final time step → 1 weight
        self.allocation = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.ReLU(),
            nn.Linear(D // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: (batch, lookback) — raw cumulative residual window

        Returns shape: (batch,) — one portfolio weight per sample
        """
        batch_size = x.shape[0]

        # --- Stage 1: CNN ---
        # Conv1d expects (batch, channels, time)
        # we have 1 input channel (the raw residual series)
        out = x.unsqueeze(1)              # (batch, 1, lookback)
        out = self.conv1(out)             # (batch, D, lookback)
        out = self.conv2(out)             # (batch, D, lookback)

        # residual connection: add original input broadcast to D channels
        # this is the x_tilde = x^(2) + x^(0) from Appendix B.C
        x_broadcast = x.unsqueeze(1).expand(-1, self.D, -1)
        out = out + x_broadcast           # (batch, D, lookback)

        # --- Stage 2: Transformer ---
        # TransformerEncoderLayer expects (batch, time, features)
        out = out.permute(0, 2, 1)        # (batch, lookback, D)
        out = self.transformer(out)       # (batch, lookback, D)

        # take only the LAST time step as the signal
        # "the global pattern at the end of the period is most
        #  relevant for the next realization" — paper Section II.D.3
        signal = out[:, -1, :]            # (batch, D)

        # --- Stage 3: Allocation ---
        weight = self.allocation(signal)  # (batch, 1)
        return weight.squeeze(-1)         # (batch,)


if __name__ == "__main__":
    model = CNNTransformer(lookback=30, D=8, Dsize=2, H=4)
    print("CNN+Transformer architecture:")
    print(model)

    # count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTrainable parameters: {n_params:,}")

    # test forward pass
    batch_size = 64
    x = torch.randn(batch_size, 30)
    weights = model(x)
    print(f"\nInput shape : {x.shape}")
    print(f"Output shape: {weights.shape}")
    print("\nForward pass works.")