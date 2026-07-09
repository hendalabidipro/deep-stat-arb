"""
Training loop for Fourier+FFN and later CNN+Transformer.
Trains end-to-end on the Sharpe ratio objective.

Key design decision: all splits are CHRONOLOGICAL, never random.
Financial time series cannot be split randomly — the future cannot
inform the past.

Split:
    60% train   → model learns from this
    20% val     → used to pick best epoch (never trains on this)
    20% test    → evaluated once at the end (honest Sharpe)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.dataset import ResidualWindowDataset
from src.models.fourier_ffn import FourierFFN, sharpe_loss


def train_model(
        train_residuals: pd.DataFrame,
        val_residuals: pd.DataFrame,
        lookback: int = 30,
        n_epochs: int = 100,
        batch_size: int = 512,
        lr: float = 0.001,
):
    """
    Trains the FourierFFN model.

    Parameters
    ----------
    train_residuals : DataFrame
        Residuals for training period only.
    val_residuals : DataFrame
        Residuals for validation period only.
        Used to pick the best epoch — model never trains on this.
    lookback : int
        Window size, paper uses 30.
    n_epochs : int
        Number of passes through training data.
    batch_size : int
        Samples per gradient update.
    lr : float
        Learning rate for Adam optimizer.
    """
    # build datasets
    train_dataset = ResidualWindowDataset(train_residuals, lookback=lookback)
    val_dataset   = ResidualWindowDataset(val_residuals,   lookback=lookback)

    # chronological — no shuffling on val
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False)

    # build model and optimizer
    model = FourierFFN(lookback=lookback)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\nTraining FourierFFN for {n_epochs} epochs...")
    print(f"Train samples : {len(train_dataset):,}")
    print(f"Val samples   : {len(val_dataset):,}")

    best_val_loss = float("inf")
    train_losses  = []
    val_losses    = []

    for epoch in range(n_epochs):

        # --- training phase ---
        model.train()
        epoch_train_losses = []

        for batch in train_loader:
            windows, targets, t_idx, n_idx = batch
            windows = windows.float()
            targets = targets.float()

            optimizer.zero_grad()
            weights = model(windows)
            loss = sharpe_loss(weights, targets)
            loss.backward()
            optimizer.step()

            epoch_train_losses.append(loss.item())

        # --- validation phase ---
        model.eval()
        epoch_val_losses = []

        with torch.no_grad():
            for batch in val_loader:
                windows, targets, t_idx, n_idx = batch
                windows = windows.float()
                targets = targets.float()
                weights = model(windows)
                loss = sharpe_loss(weights, targets)
                epoch_val_losses.append(loss.item())

        train_loss = np.mean(epoch_train_losses)
        val_loss   = np.mean(epoch_val_losses)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # save best model based on validation loss only
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_model.pt")

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs} | "
                  f"Train loss: {train_loss:.4f} | "
                  f"Val loss: {val_loss:.4f}")

    # load the best checkpoint
    model.load_state_dict(torch.load("best_model.pt"))
    print(f"\nBest validation loss: {best_val_loss:.4f}")
    return model, train_losses, val_losses


def evaluate_model(
        model: FourierFFN,
        test_residuals: pd.DataFrame,
        lookback: int = 30,
) -> np.ndarray:
    """
    Evaluates the trained model on the TEST set only.
    Model has never seen this data during training or validation.

    Returns daily portfolio returns as a numpy array.
    """
    dataset = ResidualWindowDataset(test_residuals, lookback=lookback)
    loader  = DataLoader(dataset, batch_size=1024, shuffle=False)

    model.eval()
    all_weights = []
    all_returns = []
    all_days    = []

    with torch.no_grad():
        for batch in loader:
            windows, targets, t_idx, n_idx = batch
            weights = model(windows.float())
            all_weights.append(weights.numpy())
            all_returns.append(targets.numpy())
            all_days.append(t_idx.numpy())

    all_weights = np.concatenate(all_weights)
    all_returns = np.concatenate(all_returns)
    all_days    = np.concatenate(all_days)

    # compute daily portfolio returns
    daily_returns = []
    for day in np.unique(all_days):
        mask = all_days == day
        w = all_weights[mask]
        r = all_returns[mask]

        # normalize: leverage constraint (|weights| sum to 1)
        abs_sum = np.abs(w).sum()
        if abs_sum > 0:
            w = w / abs_sum

        daily_returns.append((w * r).sum())

    daily_returns = np.array(daily_returns)

    # annualized metrics
    mean   = daily_returns.mean() * 252
    vol    = daily_returns.std() * np.sqrt(252)
    sharpe = mean / vol if vol > 0 else 0

    print(f"\n--- Fourier+FFN OUT OF SAMPLE (test set) ---")
    print(f"Annualized Mean Return : {mean:.2%}")
    print(f"Annualized Volatility  : {vol:.2%}")
    print(f"Annualized Sharpe Ratio: {sharpe:.2f}")
    return daily_returns


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

    from src.data.universe import get_sp500_tickers
    from src.data.prices import get_prices, get_returns
    from src.data.famafrench import get_ff_factors, get_risk_free_rate
    from src.factors.residuals import compute_residuals

    # --- load data ---
    tickers = get_sp500_tickers()
    prices  = get_prices(tickers, start="2013-01-01", end="2016-12-31")
    raw_returns = get_returns(prices)

    rf = get_risk_free_rate("2013-01-01", "2016-12-31")
    rf.index = rf.index.to_timestamp()
    common = raw_returns.index.intersection(rf.index)
    excess_returns = raw_returns.loc[common].subtract(rf.loc[common], axis=0)

    factors = get_ff_factors("2013-01-01", "2016-12-31", model="5factor")
    factors.index = factors.index.to_timestamp()
    factors = factors[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]]

    residuals = compute_residuals(excess_returns, factors, window=60)

    # --- chronological split ---
    T       = len(residuals)
    t_train = int(T * 0.6)
    t_val   = int(T * 0.8)

    train_resid = residuals.iloc[:t_train]
    val_resid   = residuals.iloc[t_train:t_val]
    test_resid  = residuals.iloc[t_val:]

    print(f"Train : {len(train_resid)} days "
          f"({train_resid.index[0].date()} → {train_resid.index[-1].date()})")
    print(f"Val   : {len(val_resid)} days "
          f"({val_resid.index[0].date()} → {val_resid.index[-1].date()})")
    print(f"Test  : {len(test_resid)} days "
          f"({test_resid.index[0].date()} → {test_resid.index[-1].date()})")

    # --- train ---
    model, train_losses, val_losses = train_model(
        train_residuals=train_resid,
        val_residuals=val_resid,
        lookback=30,
        n_epochs=100,
        batch_size=512,
        lr=0.001,
    )

    # --- evaluate on test set only ---
    daily_returns = evaluate_model(model, test_resid, lookback=30)