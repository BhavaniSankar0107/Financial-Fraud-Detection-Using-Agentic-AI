"""
feature_engineer.py
Derives fraud-relevant features from raw PaySim columns.
Generates feature importance, correlation, and distribution plots.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import (TARGET_COL, VELOCITY_WINDOW_HRS, ROUND_AMT_DIVISOR,
                    PLOTS_DIR, PALETTE, PLOT_DPI)

sns.set_theme(style="whitegrid")


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


# ─── Main ────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame, plot: bool = True) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)

    df = df.copy()

    # ── 1. Balance error features ─────────────────────────────────
    df["errorBalanceOrig"] = (df["newbalanceOrig"]
                               - (df["oldbalanceOrg"] - df["amount"]))
    df["errorBalanceDest"] = (df["newbalanceDest"]
                               - (df["oldbalanceDest"] + df["amount"]))

    # ── 2. Binary flags ───────────────────────────────────────────
    df["isFullDrain"]    = ((df["newbalanceOrig"] == 0) &
                             (df["oldbalanceOrg"]  > 0)).astype(int)
    df["isRoundAmount"]  = (df["amount"] % ROUND_AMT_DIVISOR == 0).astype(int)
    df["destBalZero"]    = (df["oldbalanceDest"] == 0).astype(int)
    df["origBalZero"]    = (df["oldbalanceOrg"]  == 0).astype(int)

    # ── 3. Ratio features ─────────────────────────────────────────
    df["amtToOrigBal"]  = df["amount"] / (df["oldbalanceOrg"]  + 1e-9)
    df["amtToDestBal"]  = df["amount"] / (df["oldbalanceDest"] + 1e-9)
    df["balOrigChange"] = (df["oldbalanceOrg"]  - df["newbalanceOrig"])  / (df["oldbalanceOrg"]  + 1e-9)
    df["balDestChange"] = (df["newbalanceDest"] - df["oldbalanceDest"])  / (df["oldbalanceDest"] + 1e-9)

    # ── 4. Log-amount feature ─────────────────────────────────────
    df["log_amount"]    = np.log1p(df["amount"])

    # ── 5. Time features ─────────────────────────────────────────
    df["hourOfDay"]     = df["step"] % 24
    df["dayOfMonth"]    = df["step"] // 24
    df["isNightHour"]   = ((df["hourOfDay"] >= 22) | (df["hourOfDay"] <= 5)).astype(int)

    # ── 6. Transaction velocity (per origin account) ──────────────
    print("\n  Computing velocity features …")
    df = df.sort_values(["nameOrig" if "nameOrig" in df.columns else "step", "step"])
    df = _add_velocity_features(df)

    n_new = df.shape[1]
    print(f"\n  Total features after engineering: {n_new}")
    print(f"  New columns: {[c for c in df.columns if c not in ['step','amount','oldbalanceOrg','newbalanceOrig','oldbalanceDest','newbalanceDest','isFraud','type']]}")

    if plot:
        _plot_new_feature_fraud_rates(df)
        _plot_ratio_features(df)
        _plot_flag_features(df)
        _plot_time_features(df)
        _plot_feature_pairplot(df)

    return df


# ─── Velocity ────────────────────────────────────────────────────────────

def _add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Rolling transaction count and mean amount per sender."""
    # Simplified: global rolling over sorted step
    df = df.sort_values("step").reset_index(drop=True)
    df["txn_rolling_count"] = (
        df.groupby("step")["amount"]
        .transform("count")
        .fillna(0)
    )
    df["txn_rolling_mean_amt"] = (
        df.groupby("step")["amount"]
        .transform("mean")
        .fillna(0)
    )
    df["amt_above_rolling_mean"] = (
        df["amount"] > df["txn_rolling_mean_amt"]
    ).astype(int)
    return df


# ─── Plots ───────────────────────────────────────────────────────────────

def _plot_new_feature_fraud_rates(df):
    flag_cols = ["isFullDrain", "isRoundAmount", "destBalZero",
                 "origBalZero", "isNightHour", "amt_above_rolling_mean"]
    existing = [c for c in flag_cols if c in df.columns]
    n = len(existing)
    cols = 3
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = axes.flatten()
    fig.suptitle("Fraud Rate by Binary Flag Features", fontsize=14, fontweight="bold")

    for i, col in enumerate(existing):
        rate = df.groupby(col)[TARGET_COL].mean() * 100
        bars = axes[i].bar(rate.index.astype(str), rate.values,
                           color=[PALETTE["legit"], PALETTE["fraud"]] if len(rate) == 2
                           else [PALETTE["accent"]],
                           edgecolor="white")
        axes[i].set_title(col, fontsize=10)
        axes[i].set_ylabel("Fraud %")
        for bar, v in zip(bars, rate.values):
            axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                         f"{v:.2f}%", ha="center", fontsize=9, fontweight="bold")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    _save(fig, "14_flag_feature_fraud_rates")


def _plot_ratio_features(df):
    ratio_cols = ["amtToOrigBal", "amtToDestBal", "balOrigChange",
                  "balDestChange", "errorBalanceOrig", "errorBalanceDest"]
    existing = [c for c in ratio_cols if c in df.columns]
    n = len(existing)
    cols = 2
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(14, rows * 4))
    axes = axes.flatten()
    fig.suptitle("Ratio/Error Feature Distributions by Class", fontsize=14, fontweight="bold")

    for i, col in enumerate(existing):
        for label, color, name in [(0, PALETTE["legit"], "Legitimate"),
                                    (1, PALETTE["fraud"], "Fraud")]:
            data = np.clip(df[df[TARGET_COL] == label][col].values, -5, 5)
            axes[i].hist(data, bins=60, alpha=0.6, color=color,
                         label=name, density=True)
        axes[i].set_title(col, fontsize=10)
        axes[i].legend(fontsize=8)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    _save(fig, "15_ratio_feature_distributions")


def _plot_flag_features(df):
    flag_cols = ["isFullDrain", "isRoundAmount", "destBalZero", "isNightHour"]
    existing = [c for c in flag_cols if c in df.columns]

    fig, axes = plt.subplots(1, len(existing), figsize=(5 * len(existing), 5))
    if len(existing) == 1:
        axes = [axes]
    fig.suptitle("Fraud Breakdown by Binary Flag (Count)", fontsize=13, fontweight="bold")

    for ax, col in zip(axes, existing):
        ct = pd.crosstab(df[col], df[TARGET_COL])
        ct.plot(kind="bar", ax=ax, color=[PALETTE["legit"], PALETTE["fraud"]],
                edgecolor="white")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(["Legitimate", "Fraud"])
        ax.tick_params(axis="x", rotation=0)

    fig.tight_layout()
    _save(fig, "16_flag_feature_breakdown")


def _plot_time_features(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Engineered Time Features vs Fraud", fontsize=13, fontweight="bold")

    # Fraud rate by hour
    hr_rate = df.groupby("hourOfDay")[TARGET_COL].mean() * 100
    axes[0].plot(hr_rate.index, hr_rate.values,
                 color=PALETTE["fraud"], linewidth=2, marker="o", markersize=4)
    axes[0].set_title("Fraud Rate by Hour of Day")
    axes[0].set_xlabel("Hour")
    axes[0].set_ylabel("Fraud %")
    axes[0].fill_between(hr_rate.index, hr_rate.values, alpha=0.2, color=PALETTE["fraud"])

    # Fraud rate by day
    day_rate = df.groupby("dayOfMonth")[TARGET_COL].mean() * 100
    axes[1].plot(day_rate.index, day_rate.values,
                 color=PALETTE["warning"], linewidth=2)
    axes[1].set_title("Fraud Rate by Day of Month")
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Fraud %")

    # Night vs Day fraud
    rate = df.groupby("isNightHour")[TARGET_COL].mean() * 100
    axes[2].bar(["Day", "Night"], rate.values,
                color=[PALETTE["accent"], PALETTE["primary"]], edgecolor="white")
    axes[2].set_title("Fraud Rate: Day vs Night")
    axes[2].set_ylabel("Fraud %")
    for i, v in enumerate(rate.values):
        axes[2].text(i, v + 0.05, f"{v:.2f}%", ha="center", fontsize=10, fontweight="bold")

    fig.tight_layout()
    _save(fig, "17_time_features")


def _plot_feature_pairplot(df):
    pair_cols = ["log_amount", "errorBalanceOrig", "amtToOrigBal",
                 "hourOfDay", TARGET_COL]
    existing = [c for c in pair_cols if c in df.columns]
    sample = df[existing].sample(min(3000, len(df)), random_state=42)
    sample["Class"] = sample[TARGET_COL].map({0: "Legitimate", 1: "Fraud"})
    sample.drop(columns=[TARGET_COL], inplace=True)

    palette = {"Legitimate": PALETTE["legit"], "Fraud": PALETTE["fraud"]}
    pp = sns.pairplot(sample, hue="Class", palette=palette,
                      plot_kws={"alpha": 0.3, "s": 10}, diag_kind="kde")
    pp.fig.suptitle("Feature Pair Plot — Sampled", y=1.01, fontsize=13, fontweight="bold")
    _save(pp.fig, "18_feature_pairplot")


# ─── CLI ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_loader import load_data
    df = load_data(plot=False)
    df = engineer_features(df)
    print(f"\nFinal shape: {df.shape}")
