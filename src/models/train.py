"""
Training loop for Fourier+FFN and CNN+Transformer.
Trains end-to-end on the Sharpe ratio objective.

Key design decisions:
1. Data: Sharadar (survivorship-bias-free, 1354 tickers, 1998-2026)
2. Rolling window backtest: 5 windows, matches paper Appendix B.D
3. Batching: consecutive 125-day blocks, matches paper exactly
4. Sharpe loss: groups by day — economically correct
5. Fourier: MPS (fast), CNN: CPU (avoids MPS memory cap)
6. Gradient clipping: prevents model collapse

Rolling window structure:
    5 windows, each:
        Train:  ~4 years (last 20% = validation)
        OOS:    ~4 years (genuinely out-of-sample)
    Total OOS: 2006-2026 (~5,000 days)
    Every OOS day is genuinely out-of-sample — model
    never trained on future data.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import torch
import os
import sys

# add project root to path
PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)
sys.path.insert(0, PROJECT_ROOT)
os.makedirs(os.path.join(PROJECT_ROOT, "checkpoints"), exist_ok=True)

from src.models.dataset import ResidualWindowDataset
from src.models.fourier_ffn import FourierFFN, sharpe_loss
from src.models.cnn_transformer import CNNTransformer


# ── device detection ──────────────────────────────────────────

def get_device() -> str:
    if torch.backends.mps.is_available():
        print("Device: Apple MPS GPU")
        return "mps"
    elif torch.cuda.is_available():
        print("Device: NVIDIA CUDA GPU")
        return "cuda"
    else:
        print("Device: CPU")
        return "cpu"


# ── batch building ────────────────────────────────────────────

def make_day_batches(
        dataset: ResidualWindowDataset,
        days_per_batch: int = 125,
        shuffle: bool = False,
) -> list:
    """
    Builds consecutive day-block batches using vectorized numpy.
    Matches paper Appendix B.D exactly.

    Paper:
        "Each batch contains the returns and residuals for all
        the stocks in a subwindow of 125 days of the original
        training window, with the subwindows being consecutive
        and non-overlapping."
    """
    samples = np.array(dataset.samples)
    t_all   = samples[:, 0]
    n_all   = samples[:, 1]

    L = dataset.lookback
    T = dataset.cum_vals.shape[0]

    # build all windows at once — one numpy operation
    window_indices = (
        t_all[:, None] - L + np.arange(L)[None, :]
    )
    window_indices  = np.clip(window_indices, 0, T - 1)
    all_windows     = dataset.cum_vals[window_indices, n_all[:, None]]
    all_targets     = dataset.ret_vals[t_all, n_all]

    sorted_days = np.sort(np.unique(t_all))
    total_days  = len(sorted_days)

    day_blocks = [
        sorted_days[i: i + days_per_batch]
        for i in range(0, total_days, days_per_batch)
    ]

    if shuffle:
        import random
        random.shuffle(day_blocks)

    batches = []
    for block_days in day_blocks:
        mask = np.isin(t_all, block_days)
        if mask.sum() == 0:
            continue
        batches.append((
            torch.tensor(all_windows[mask], dtype=torch.float32),
            torch.tensor(all_targets[mask], dtype=torch.float32),
            torch.tensor(t_all[mask],       dtype=torch.long),
            torch.tensor(n_all[mask],       dtype=torch.long),
        ))

    if batches:
        print(f"  {len(batches)} batches of ~{days_per_batch} days "
              f"(~{len(batches[0][0]):,} samples per batch)")
    return batches


# ── training ──────────────────────────────────────────────────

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
        save_path: str = "checkpoints/best_model.pt",
) -> tuple:
    """
    Trains any model that takes (batch, lookback) → (batch,).
    Works for both FourierFFN and CNNTransformer.
    """
    model = model.to(device)

    train_dataset = ResidualWindowDataset(train_residuals,
                                          lookback=lookback)
    val_dataset   = ResidualWindowDataset(val_residuals,
                                          lookback=lookback)

    if len(train_dataset) == 0:
        raise ValueError("Empty training dataset")

    print(f"\nBuilding training batches...")
    train_batches = make_day_batches(
        train_dataset,
        days_per_batch=days_per_batch,
        shuffle=True,
    )
    print(f"Building validation batches...")
    val_batches = make_day_batches(
        val_dataset,
        days_per_batch=days_per_batch,
        shuffle=False,
    )

    if not train_batches or not val_batches:
        raise ValueError("Could not build batches — not enough data")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\nTraining {model_name} for {n_epochs} epochs "
          f"on {device}...")
    print(f"Train samples : {len(train_dataset):,}")
    print(f"Val samples   : {len(val_dataset):,}")

    best_val_loss = float("inf")
    train_losses  = []
    val_losses    = []

    for epoch in range(n_epochs):

        # training phase
        model.train()
        epoch_train_losses = []

        for windows, targets, t_idx, n_idx in train_batches:
            windows = windows.to(device)
            targets = targets.to(device)
            t_idx   = t_idx.to(device)

            optimizer.zero_grad()
            weights = model(windows)
            loss    = sharpe_loss(weights, targets, t_idx)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0
            )
            optimizer.step()
            epoch_train_losses.append(loss.item())

        # validation phase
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

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs} | "
                  f"Train: {train_loss:.4f} | "
                  f"Val:   {val_loss:.4f}")

    model.load_state_dict(torch.load(save_path,
                                      map_location=device))
    print(f"Best val loss: {best_val_loss:.4f}")
    return model, train_losses, val_losses


# ── evaluation ────────────────────────────────────────────────

def evaluate_model(
        model: torch.nn.Module,
        test_residuals: pd.DataFrame,
        device: str,
        model_name: str = "Model",
        lookback: int = 30,
) -> np.ndarray:
    """
    Evaluates trained model on test residuals.
    Returns daily portfolio returns as numpy array.
    """
    if len(test_residuals) < lookback + 1:
        print(f"  Not enough test days ({len(test_residuals)}), "
              f"skipping")
        return np.array([])

    dataset = ResidualWindowDataset(test_residuals, lookback=lookback)
    batches = make_day_batches(dataset, days_per_batch=125,
                                shuffle=False)

    if not batches:
        return np.array([])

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

    daily_returns = []
    for day in np.unique(all_days):
        mask    = all_days == day
        w       = all_weights[mask]
        r       = all_returns[mask]
        abs_sum = np.abs(w).sum()
        if abs_sum > 0:
            w = w / abs_sum
        daily_returns.append((w * r).sum())

    daily_returns = np.array(daily_returns)

    if len(daily_returns) == 0:
        return daily_returns

    mean   = daily_returns.mean() * 252
    vol    = daily_returns.std() * np.sqrt(252)
    sharpe = mean / vol if vol > 0 else 0

    print(f"\n--- {model_name} ---")
    print(f"  Ann. Return : {mean:.2%}")
    print(f"  Ann. Vol    : {vol:.2%}")
    print(f"  Sharpe      : {sharpe:.2f}")
    print(f"  % Pos Days  : {(daily_returns > 0).mean():.1%}")
    return daily_returns


# ── sanity check ──────────────────────────────────────────────

def sanity_check(
        model: torch.nn.Module,
        test_residuals: pd.DataFrame,
        daily_returns: np.ndarray,
        device: str,
        model_name: str,
        lookback: int = 30,
):
    """Checks model weights are not degenerate."""
    if len(daily_returns) == 0:
        return

    dataset = ResidualWindowDataset(test_residuals, lookback=lookback)
    batches = make_day_batches(dataset, days_per_batch=125,
                                shuffle=False)
    model.eval()
    all_w = []

    with torch.no_grad():
        for windows, targets, t_idx, n_idx in batches:
            w = model(windows.to(device))
            all_w.append(w.cpu().numpy())

    if not all_w:
        return

    all_w = np.concatenate(all_w)
    print(f"\n--- Sanity Check: {model_name} ---")
    print(f"  Weights mean : {all_w.mean():.4f}  (healthy: ~0)")
    print(f"  % Long       : {(all_w > 0).mean():.1%}  "
          f"(healthy: ~50%)")
    print(f"  % Short      : {(all_w < 0).mean():.1%}  "
          f"(healthy: ~50%)")
    print(f"  % Pos days   : {(daily_returns > 0).mean():.1%}  "
          f"(healthy: 50-65%)")


# ── main ──────────────────────────────────────────────────────

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    import nasdaqdatalink
    nasdaqdatalink.ApiConfig.api_key = os.environ['NASDAQ_API_KEY']

    from src.data.providers.sharadar_provider import get_sharadar_tickers
    from src.data.famafrench import get_ff_factors, get_risk_free_rate
    from src.factors.residuals import compute_residuals
    from src.backtest.report import compute_metrics, print_report

    # ── detect device ─────────────────────────────────────────
    device = get_device()

    # ── load Sharadar data ────────────────────────────────────
    print("\n" + "="*60)
    print("LOADING SHARADAR DATA")
    print("="*60)

    prices = pd.read_parquet(
        os.path.join(PROJECT_ROOT, "data/providers/data/sharadar/prices.parquet")
    )
    print(f"Prices loaded: {prices.shape[1]} tickers, "
          f"{prices.shape[0]} days")
    print(f"Date range: {prices.index[0].date()} → "
          f"{prices.index[-1].date()}")

    # ── compute excess returns ────────────────────────────────
    raw_returns = prices.pct_change().dropna(how="all")
    # free raw prices — no longer needed, saves ~800MB
    del prices
    import gc
    gc.collect()
    print("Prices freed from memory")
    rf = get_risk_free_rate("1998-01-01", "2026-07-21")
    rf.index = rf.index.to_timestamp()
    common = raw_returns.index.intersection(rf.index)
    excess_returns = raw_returns.loc[common].subtract(
        rf.loc[common], axis=0
    )
    print(f"Excess returns: {excess_returns.shape}")

    # ── Fama-French 5 factors ─────────────────────────────────
    factors = get_ff_factors("1998-01-01", "2026-07-21",
                              model="5factor")
    factors.index = factors.index.to_timestamp()
    factors = factors[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]]

    # ── compute residuals ─────────────────────────────────────
    resid_cache = os.path.join(PROJECT_ROOT, "data/sharadar/residuals.parquet")

    if os.path.exists(resid_cache):
        print("Loading residuals from cache...")
        residuals = pd.read_parquet(resid_cache)
        print(f"Residuals loaded: {residuals.shape}")
    else:
        residuals = compute_residuals(
            excess_returns, factors, window=60
        )
        print(f"Residuals computed: {residuals.shape}")

        # filter to top 550 BEFORE saving to disk
        print("\nFiltering to top 550 stocks (matching paper)...")
        nan_counts = residuals.isnull().sum()
        top_550 = nan_counts.nsmallest(550).index.tolist()
        residuals = residuals[top_550]
        print(f"Residuals after filter: {residuals.shape}")

        # save to disk — frees memory immediately
        print("Saving residuals to cache...")
        os.makedirs(os.path.dirname(resid_cache), exist_ok=True)
        residuals.to_parquet(resid_cache)
        print(f"Saved: {resid_cache}")

    # free excess_returns and factors from memory — no longer needed
    del excess_returns, factors
    import gc

    gc.collect()
    print("Memory freed after residuals computation")
    # ── rolling window backtest ───────────────────────────────
    # 5 windows, each ~4 years train + ~4 years OOS
    # Matches paper's rolling window methodology
    # Every OOS day is genuinely out-of-sample

    windows = [
        # (train_start, train_end, oos_start, oos_end)
        ("2002-01-01", "2005-12-31",
         "2006-01-01", "2009-12-31"),
        ("2006-01-01", "2009-12-31",
         "2010-01-01", "2013-12-31"),
        ("2010-01-01", "2013-12-31",
         "2014-01-01", "2017-12-31"),
        ("2014-01-01", "2017-12-31",
         "2018-01-01", "2021-12-31"),
        ("2018-01-01", "2021-12-31",
         "2022-01-01", "2026-07-21"),
    ]

    all_oos_returns   = []
    window_sharpes    = []
    window_summaries  = []

    print("\n" + "="*60)
    print("ROLLING WINDOW BACKTEST")
    print("5 windows × (~4yr train + ~4yr OOS)")
    print("CNN+Transformer on CPU — ~2-3 hours per window")
    print("Total estimated time: 10-15 hours")
    print("Recommend running overnight")
    print("="*60)

    for i, (t_start, t_end, oos_start, oos_end) in \
            enumerate(windows):

        print(f"\n{'='*60}")
        print(f"WINDOW {i+1}/5")
        print(f"  Train: {t_start} → {t_end}")
        print(f"  OOS:   {oos_start} → {oos_end}")
        print(f"{'='*60}")

        # slice residuals for this window
        full_train = residuals.loc[t_start:t_end]
        oos_resid  = residuals.loc[oos_start:oos_end]

        if len(full_train) < 200:
            print(f"  Skipping — only {len(full_train)} train days")
            continue
        if len(oos_resid) < 30:
            print(f"  Skipping — only {len(oos_resid)} OOS days")
            continue

        # validation = last 20% of training window
        n_val       = max(125, int(len(full_train) * 0.2))
        val_resid   = full_train.iloc[-n_val:]
        train_resid = full_train.iloc[:-n_val]

        print(f"  Train days : {len(train_resid)}")
        print(f"  Val days   : {len(val_resid)}")
        print(f"  OOS days   : {len(oos_resid)}")

        # ── train CNN+Transformer on CPU ──────────────────────
        cnn_model = CNNTransformer(
            lookback=30, D=8, Dsize=2, H=4
        )
        save_path = os.path.join(
            PROJECT_ROOT,
            f"checkpoints/cnn_window_{i+1}.pt"
        )

        cnn_model, _, _ = train_model(
            train_residuals = train_resid,
            val_residuals   = val_resid,
            model           = cnn_model,
            device          = "cpu",
            model_name      = f"CNN+Trans Window {i+1}",
            lookback        = 30,
            n_epochs        = 100,
            days_per_batch  = 125,
            lr              = 0.001,
            save_path       = save_path,
        )

        # ── evaluate on OOS ───────────────────────────────────
        oos_returns = evaluate_model(
            model          = cnn_model,
            test_residuals = oos_resid,
            device         = "cpu",
            model_name     = f"CNN+Trans OOS Window {i+1} "
                             f"({oos_start[:4]}-{oos_end[:4]})",
            lookback       = 30,
        )

        sanity_check(
            model          = cnn_model,
            test_residuals = oos_resid,
            daily_returns  = oos_returns,
            device         = "cpu",
            model_name     = f"Window {i+1}",
        )

        if len(oos_returns) > 0:
            all_oos_returns.extend(oos_returns.tolist())
            w_mean   = oos_returns.mean() * 252
            w_vol    = oos_returns.std() * np.sqrt(252)
            w_sharpe = w_mean / w_vol if w_vol > 0 else 0
            window_sharpes.append(w_sharpe)
            window_summaries.append({
                "window"  : f"W{i+1} ({oos_start[:4]}-{oos_end[:4]})",
                "sharpe"  : w_sharpe,
                "return"  : w_mean,
                "vol"     : w_vol,
                "days"    : len(oos_returns),
            })
            print(f"\n  Window {i+1} OOS Sharpe: {w_sharpe:.2f}")

    # ── final results ─────────────────────────────────────────
    print("\n" + "="*60)
    print("FINAL ROLLING WINDOW RESULTS")
    print("Data: Sharadar (survivorship-bias-free)")
    print("="*60)

    for s in window_summaries:
        print(f"  {s['window']:25s} | "
              f"Sharpe: {s['sharpe']:5.2f} | "
              f"Return: {s['return']:6.1%} | "
              f"Days: {s['days']}")

    if all_oos_returns:
        all_oos = np.array(all_oos_returns)
        mean_ret = all_oos.mean() * 252
        vol      = all_oos.std() * np.sqrt(252)
        sharpe   = mean_ret / vol if vol > 0 else 0

        print(f"  {'─'*55}")
        print(f"  {'OVERALL':25s} | "
              f"Sharpe: {sharpe:5.2f} | "
              f"Return: {mean_ret:6.1%} | "
              f"Days: {len(all_oos)}")
        print(f"{'='*60}")

        print(f"\nComparison:")
        print(f"  yfinance (biased):   Sharpe  6.39")
        print(f"  Sharadar (clean):    Sharpe {sharpe:.2f}")
        print(f"  Paper (CRSP/IPCA):   Sharpe  4.16")

        results = [
            compute_metrics(
                all_oos,
                "CNN+Transformer (Sharadar, 5-window rolling)"
            ),
        ]
        print_report(
            results,
            train_period="5 rolling 4-year windows",
            test_period="2006-2026 (genuinely OOS, post-paper)",
        )
    else:
        print("No OOS returns collected — check data and windows")