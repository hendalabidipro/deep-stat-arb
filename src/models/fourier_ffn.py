"""
Fourier + FFN model

Signal extraction :Fast Fourier Transform (pre-specified filter)

Allocation:FeedForward Neural Network trained on Sharpe ratio objective
The FFT decomposes the 30-day cumulative residual window into frequency components.
tHE FFN then learns which frequency patterns predict profitable trades.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn

class FourierFFN(nn.Module):
    """
    Fourier + Feedforward Network model

    Architecture:
    1. FFT: 30-day window -> 30 frequency coefficients (fixed transform)
    2. FFN: 30 coefficient -> hidden layers -> 1 portfolio weight

    The FFT is not learned - it's a fixed mathematical transform.
    The FFN is learned - it figures out which frequencies matter.
    """

    def __init__ (self, lookback: int=30,hidden_dims:list=None):
        super().__init__()
        self.lookback = lookback

        #default hidden layer sizes from paper
        #input(30) -> hidden(16) -> hidden(4) -> output(1)
        if hidden_dims is None:
            hidden_dims=[16,8,4]

        #build the FFN layers
        layers=[]
        in_dim=lookback #FFT output has same size as input

        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(p=0.25))

            in_dim = h_dim

        #final layer: output is a single weight (no activation)
        layers.append(nn.Linear(in_dim,1))

        self.ffn = nn.Sequential(*layers)

    def extract_signal(self, x:torch.Tensor) -> torch.Tensor:
            """Applies FFT to extract frequency signal from raw signal
            x shape: (batch,lookback)

            We use the real FFT and concatenate real + imaginary parts,
            then take only the first lookcback coefficients.
            For real-valued input the FFT output is symmetric so we only
            need half but we keep it simple and use the full part.
            """
            #torch.fft.rfft returns complex tensor
            #we use the absolute value(amplitude) of each frequency
            fft_out = torch.fft.rfft(x, n=self.lookback, dim=-1)
            amplitude=torch.abs(fft_out) #shape (batch,lookback//2 +1)
            #pad back to lookback size so FFN input dim stays consistent
            pad_size=self.lookback - amplitude.shape[-1]
            if pad_size > 0:
                amplitude=torch.nn.functional.pad(amplitude,(0,pad_size))
            return amplitude
    def forward(self, x:torch.Tensor) -> torch.Tensor:
        """
        x shape: (batch,lookback)
        output shape: (batch,) - one weight per sample
        """
        signal=self.extract_signal(x) #(batch,lookback)
        weight= self.ffn(signal)  #(batch,1)
        return weight.squeeze(-1)

def sharpe_loss(weights:torch.Tensor,returns:torch.Tensor) -> torch.Tensor:
    """
    Computes negative Sharpe ratio as the training loss.

    This is the key difference from standard ML - we don't minimize prediction error,we directly
    maximize risk-adjusted return.

    weights : (N,) portfolio weights for N stocks on one day
    returns : (N,) actual next-day residual returns for those stocks

    For a batch covering multiple days, we compute portfolio return per day
    then compute Sharpe ratio across days.
    """
    #portfolio return = sum of wright * return
    port_ret = weights * returns

    mean_ret=port_ret.mean()
    std_ret=port_ret.std()

    if std_ret < 1e-8:
        return torch.tensor(0.0,requires_grad=True)


    # negative because we minimize loss but want to maximize Sharpe
    sharpe = mean_ret / std_ret
    return -sharpe


if __name__ == "__main__":
    # quick sanity check — no real data needed
    model = FourierFFN(lookback=30, hidden_dims=[16, 8, 4])
    print("Model architecture:")
    print(model)

    # test forward pass with random data
    batch_size = 64
    x = torch.randn(batch_size, 30)   # fake windows
    r = torch.randn(batch_size)        # fake returns

    weights = model(x)
    print(f"\nInput shape : {x.shape}")
    print(f"Output shape: {weights.shape}")

    loss = sharpe_loss(weights, r)
    print(f"Sharpe loss : {loss.item():.4f}")
    print("\nForward pass works.")