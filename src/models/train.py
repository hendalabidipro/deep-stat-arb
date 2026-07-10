"""
Training loop for Fourier+FFN and CNN+Transformer.
Trains end-to-end on the Sharpe ratio objective.

Key design decisions:
1. All splits are CHRONOLOGICAL — future cannot inform the past
2. Batching by consecutive 125-day blocks — matches paper Appendix B.D
3. Sharpe loss groups by day — economically correct objective
4. Vectorized batch building — fast numpy operations, no Python loops
5. Gradient clipping — prevents model collapse

Split:
    60% train   → model learns from this
    20% val     → used to pick best epoch (never trains on this)
    20% test    → evaluated once at the end (honest Sharpe)
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
from collections import defaultdict

from src.models.dataset import ResidualWindowDataset
from src.models.fourier_ffn import FourierFFN, sharpe_loss
from src.models.cnn_transformer import CNNTransformer


def get_device() -> str:
    """
    Detects the best available device.
    MPS  = Apple Silicon GPU (M1/M2/M3)
    CUDA = NVIDIA GPU
    CPU  = fallback
    """
    if torch.backends.mps.is_available():
        print("Device: Apple MPS GPU")
        return "mps"
    elif torch.cuda.is_available():
        print("Device: NVIDIA CUDA GPU")
        return "cuda"
    else:
        print("Device: CPU (no GPU found)")
        return "cpu"


def make_day_batches(
        dataset: ResidualWindowDataset,
        days_per_batch: int = 125,
        shuffle: bool = False,
) -> list:
    """
    Builds consecutive 125-day batches using vectorized numpy operations.
    Matches paper Appendix B.D batching strategy exactly.

    Paper quote:
        "Each batch contains the returns and residuals for all the stocks
        in a subwindow of 125 days of the original training window,
        with the subwindows being consecutive and non-overlapping."

    Why vectorized (not Python loops):
        57,000 samples per batch × Python loop = ~10 min per epoch
        57,000 samples per batch × numpy       = ~seconds per epoch
        Same result, 100x faster.

    Parameters
    ----------
    dataset        : ResidualWindowDataset
    days_per_batch : consecutive days per batch, paper uses 125
    shuffle        : shuffle block ORDER (not individual samples)
                     use True for training, False for validation

    Returns
    -------
    list of (windows, targets, t_idx, n_idx) tensors — one per batch
    """
    # get all valid (t, n) pairs as numpy arrays — no loop needed
    samples = np.array(dataset.samples)   # shape (n_samples, 2)
    t_all   = samples[:, 0]               # all day indices
    n_all   = samples[:, 1]               # all stock indices

    L = dataset.lookback
    T = dataset.cum_vals.shape[0]

    # build ALL windows at once using numpy fancy indexing
    # for each sample i: window = cum_vals[t_all[i]-L : t_all[i], n_all[i]]
    # window_indices shape: (n_samples, lookback)
    window_indices = (
        t_all[:, None] - L + np.arange(L)[None, :]
    )
    window_indices = np.clip(window_indices, 0, T - 1)

    # extract all windows simultaneously — one numpy operation
    all_windows = dataset.cum_vals[window_indices, n_all[:, None]]
    # shape: (n_samples, lookback)

    # extract all targets simultaneously
    all_targets = dataset.ret_vals[t_all, n_all]
    # shape: (n_samples,)

    # split days into consecutive blocks of days_per_batch
    sorted_days = np.sort(np.unique(t_all))
    total_days  = len(sorted_days)

    day_blocks = [
        sorted_days[i: i + days_per_batch]
        for i in range(0, total_days, days_per_batch)
    ]

    # optionally shuffle block order (for training variety)
    if shuffle:
        import random
        random.shuffle(day_blocks)

    # build one tensor tuple per block
    batches = []
    for block_days in day_blocks:
        # which samples belong to this day block
        mask = np.isin(t_all, block_days)

        if mask.sum() == 0:
            continue

        batches.append((
            torch.tensor(all_windows[mask], dtype=torch.float32),
            torch.tensor(all_targets[mask], dtype=torch.float32),
            torch.tensor(t_all[mask],       dtype=torch.long),
            torch.tensor(n_all[mask],       dtype=torch.long),
        ))

    print(f"  {len(batches)} batches of ~{days_per_batch} days "
          f"(~{len(batches[0][0]):,} samples per batch)")
    return batches


def train_model(
        train_residuals: pd.DataFrame,
        val_residuals: pd.DataFrame,
        model: torch.nn.Module,
        device: str,
        model_name: str = "Model",
        lookback: int = 30,
        n_epochs: int = 100,
        days_per_batch: int = 125,
        lr: float = 0.001,
        save_path: str = "best_model.pt",
):
    """
    Trains any model that takes (batch, lookback) → (batch,).
    Works for both FourierFFN and CNNTransformer.

    Parameters
    ----------
    train_residuals : DataFrame — residuals for training period only
    val_residuals   : DataFrame — residuals for validation period only
    model           : PyTorch model to train
    device          : "mps", "cuda", or "cpu"
    model_name      : label for print statements
    lookback        : window size, paper uses 30
    n_epochs        : passes through training data, paper uses 100
    days_per_batch  : consecutive days per batch, paper uses 125
    lr              : learning rate for Adam optimizer
    save_path       : where to save the best model checkpoint
    """
    # move model to device
    model = model.to(device)

    # build datasets
    train_dataset = ResidualWindowDataset(train_residuals, lookback=lookback)
    val_dataset   = ResidualWindowDataset(val_residuals,   lookback=lookback)

    # build vectorized day-based batches
    print(f"\nBuilding training batches...")
    train_batches = make_day_batches(
        train_dataset, days_per_batch=days_per_batch, shuffle=True
    )
    print(f"Building validation batches...")
    val_batches = make_day_batches(
        val_dataset, days_per_batch=days_per_batch, shuffle=False
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\nTraining {model_name} for {n_epochs} epochs on {device}...")
    print(f"Train samples : {len(train_dataset):,}")
    print(f"Val samples   : {len(val_dataset):,}")

    best_val_loss = float("inf")
    train_losses  = []
    val_losses    = []

    for epoch in range(n_epochs):

        # --- training phase ---
        model.train()
        epoch_train_losses = []

        for windows, targets, t_idx, n_idx in train_batches:
            # move data to device
            windows = windows.to(device)
            targets = targets.to(device)
            t_idx   = t_idx.to(device)

            optimizer.zero_grad()
            weights = model(windows)
            loss    = sharpe_loss(weights, targets, t_idx)
            loss.backward()

            # gradient clipping — prevents model collapse
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )

            optimizer.step()
            epoch_train_losses.append(loss.item())

        # --- validation phase ---
        model.eval()
        epoch_val_losses = []

        with torch.no_grad():
            for windows, targets, t_idx, n_idx in val_batches:
                windows = windows.to(device)
                targets = targets.to(device)
                t_idx   = t_idx.to(device)

                weights = model(windows)
                loss    = sharpe_loss(weights, targets, t_idx)
                epoch_val_losses.append(loss.item())

        train_loss = np.mean(epoch_train_losses)
        val_loss   = np.mean(epoch_val_losses)
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # save best model — based on validation loss only
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs} | "
                  f"Train loss: {train_loss:.4f} | "
                  f"Val loss  : {val_loss:.4f}")

    # load the best checkpoint
    model.load_state_dict(torch.load(save_path))
    print(f"Best validation loss: {best_val_loss:.4f}")
    return model, train_losses, val_losses


def evaluate_model(
        model: torch.nn.Module,
        test_residuals: pd.DataFrame,
        device: str,
        model_name: str = "Model",
        lookback: int = 30,
) -> np.ndarray:
    """
    Evaluates trained model on TEST set only.
    Model has never seen this data during training or validation.
    Returns daily portfolio returns as a numpy array.
    """
    dataset = ResidualWindowDataset(test_residuals, lookback=lookback)
    batches = make_day_batches(dataset, days_per_batch=125, shuffle=False)

    model.eval()
    all_weights = []
    all_returns = []
    all_days    = []

    with torch.no_grad():
        for windows, targets, t_idx, n_idx in batches:
            weights = model(windows.to(device))
            all_weights.append(weights.cpu().numpy())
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

    print(f"\n--- {model_name} OUT OF SAMPLE (test set) ---")
    print(f"Annualized Mean Return : {mean:.2%}")
    print(f"Annualized Volatility  : {vol:.2%}")
    print(f"Annualized Sharpe Ratio: {sharpe:.2f}")
    return daily_returns


def sanity_check(
        model: torch.nn.Module,
        test_residuals: pd.DataFrame,
        daily_returns: np.ndarray,
        device: str,
        model_name: str,
        lookback: int = 30,
):
    """
    Checks whether model weights are suspiciously one-sided.

    Healthy long-short strategy:
        % long       ≈ 50%      (not always long or always short)
        % short      ≈ 50%
        % pos days   ≈ 50-60%   (not winning 80%+ of days)
    """
    dataset = ResidualWindowDataset(test_residuals, lookback=lookback)
    batches = make_day_batches(dataset, days_per_batch=125, shuffle=False)

    model.eval()
    all_w = []

    with torch.no_grad():
        for windows, targets, t_idx, n_idx in batches:
            w = model(windows.to(device))
            all_w.append(w.cpu().numpy())

    all_w = np.concatenate(all_w)

    print(f"\n========== SANITY CHECK: {model_name} ==========")
    print(f"Weights — mean    : {all_w.mean():.4f}  (healthy: near 0)")
    print(f"Weights — std     : {all_w.std():.4f}")
    print(f"Weights — % long  : {(all_w > 0).mean():.1%}  "
          f"(healthy: ~50%)")
    print(f"Weights — % short : {(all_w < 0).mean():.1%}  "
          f"(healthy: ~50%)")
    print(f"\nDaily returns — mean  : {daily_returns.mean():.6f}")
    print(f"Daily returns — std   : {daily_returns.std():.6f}")
    print(f"Daily returns — min   : {daily_returns.min():.6f}")
    print(f"Daily returns — max   : {daily_returns.max():.6f}")
    print(f"Daily returns — % pos : {(daily_returns > 0).mean():.1%}  "
          f"(healthy: ~50-60%)")


if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

    from src.data.universe import get_sp500_tickers
    from src.data.prices import get_prices, get_returns
    from src.data.famafrench import get_ff_factors, get_risk_free_rate
    from src.factors.residuals import compute_residuals
    from src.backtest.report import compute_metrics, print_report

    # --- detect device ---
    device = get_device()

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
          f"({train_resid.index[0].date()} to "
          f"{train_resid.index[-1].date()})")
    print(f"Val   : {len(val_resid)} days "
          f"({val_resid.index[0].date()} to "
          f"{val_resid.index[-1].date()})")
    print(f"Test  : {len(test_resid)} days "
          f"({test_resid.index[0].date()} to "
          f"{test_resid.index[-1].date()})")

    # ================================
    # MODEL 1 — Fourier + FFN
    # ================================
    fourier_model = FourierFFN(lookback=30)

    fourier_model, _, _ = train_model(
        train_residuals=train_resid,
        val_residuals=val_resid,
        model=fourier_model,
        device=device,
        model_name="Fourier+FFN",
        lookback=30,
        n_epochs=100,
        days_per_batch=125,
        lr=0.001,
        save_path="best_fourier.pt",
    )

    fourier_returns = evaluate_model(
        fourier_model, test_resid,
        device=device,
        model_name="Fourier+FFN",
        lookback=30,
    )
    fourier_sharpe = (
        fourier_returns.mean() * 252 /
        (fourier_returns.std() * np.sqrt(252))
    )

    sanity_check(
        fourier_model, test_resid, fourier_returns,
        device=device, model_name="Fourier+FFN",
    )

    # ================================
    # MODEL 2 — CNN + Transformer
    # ================================
    cnn_model = CNNTransformer(lookback=30, D=8, Dsize=2, H=4)

    cnn_model, _, _ = train_model(
        train_residuals=train_resid,
        val_residuals=val_resid,
        model=cnn_model,
        device=device,
        model_name="CNN+Transformer",
        lookback=30,
        n_epochs=100,
        days_per_batch=125,
        lr=0.001,
        save_path="best_cnn.pt",
    )

    cnn_returns = evaluate_model(
        cnn_model, test_resid,
        device=device,
        model_name="CNN+Transformer",
        lookback=30,
    )
    cnn_sharpe = (
        cnn_returns.mean() * 252 /
        (cnn_returns.std() * np.sqrt(252))
    )

    sanity_check(
        cnn_model, test_resid, cnn_returns,
        device=device, model_name="CNN+Transformer",
    )

    # ================================
    # FINAL COMPARISON + REPORT
    # ================================
    print("\n========== FINAL COMPARISON (OOS test set) ==========")
    print(f"OU  + Threshold   Sharpe: -0.13  (run ou_threshold.py)")
    print(f"Fourier + FFN     Sharpe: {fourier_sharpe:.2f}")
    print(f"CNN + Transformer Sharpe: {cnn_sharpe:.2f}")
    print("======================================================")

    results = [
        compute_metrics(fourier_returns, "Fourier + FFN"),
        compute_metrics(cnn_returns,     "CNN + Transformer"),
    ]
    print_report(
        results,
        train_period=(
            f"{train_resid.index[0].date()} to "
            f"{train_resid.index[-1].date()}"
        ),
        test_period=(
            f"{test_resid.index[0].date()} to "
            f"{test_resid.index[-1].date()}"
        ),
    )