"""
data_loader.py
Loads the PaySim CSV, performs EDA, and returns a cleaned DataFrame.
Generates comprehensive exploratory visualizations.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from config import RAW_DATA_PATH, FRAUD_TX_TYPES, DROP_COLS, TARGET_COL, PLOTS_DIR, PALETTE, PLOT_DPI

sns.set_theme(style="whitegrid", palette="muted")

# ─── Helpers ──────────────────────────────────────────────────────────────

def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


# ─── Main Loader ──────────────────────────────────────────────────────────

def load_data(plot: bool = True) -> pd.DataFrame:
    """Load PaySim CSV, filter relevant tx types, run EDA plots."""
    print("=" * 60)
    print("DATA LOADER")
    print("=" * 60)

    df = pd.read_csv(RAW_DATA_PATH)
    print(f"\n  Raw shape : {df.shape}")
    print(f"  Columns   : {list(df.columns)}")
    print(f"\n  dtypes:\n{df.dtypes.to_string()}")
    print(f"\n  Null counts:\n{df.isnull().sum().to_string()}")

    # ── Basic cleanup ──────────────────────────────────────────────────
    # Normalise transaction type casing
    df["type"] = df["type"].str.upper().str.replace("-", "_")

    # Filter to fraud-relevant types
    df = df[df["type"].isin(FRAUD_TX_TYPES)].copy()
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"\n  After filter ({FRAUD_TX_TYPES}): {df.shape}")
    print(f"\n  Fraud distribution:\n{df[TARGET_COL].value_counts().to_string()}")
    pct = df[TARGET_COL].mean() * 100
    print(f"  Fraud %: {pct:.4f}%")

    if plot:
        _plot_class_imbalance(df)
        _plot_transaction_types_raw(df)
        _plot_amount_distribution(df)
        _plot_time_analysis(df)
        _plot_balance_analysis(df)
        _plot_correlation_heatmap(df)
        _plot_fraud_vs_legit_amounts(df)

    return df


# ─── EDA Plots ────────────────────────────────────────────────────────────

def _plot_class_imbalance(df):
    counts = df[TARGET_COL].value_counts()
    labels = ["Legitimate", "Fraud"]
    colors = [PALETTE["legit"], PALETTE["fraud"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Class Imbalance — PaySim Dataset", fontsize=15, fontweight="bold")

    # Bar chart
    bars = axes[0].bar(labels, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    axes[0].set_title("Transaction Count by Class")
    axes[0].set_ylabel("Count")
    for bar, v in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                     f"{v:,}", ha="center", fontsize=11, fontweight="bold")

    # Pie chart
    axes[1].pie(counts.values, labels=labels, colors=colors, autopct="%1.3f%%",
                startangle=140, wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    axes[1].set_title("Class Distribution (%)")

    fig.tight_layout()
    _save(fig, "01_class_imbalance")


def _plot_transaction_types_raw(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Transaction Type Analysis", fontsize=15, fontweight="bold")

    # Count by type
    type_counts = df["type"].value_counts()
    axes[0].bar(type_counts.index, type_counts.values,
                color=[PALETTE["accent"], PALETTE["primary"]], edgecolor="white")
    axes[0].set_title("Transactions per Type")
    axes[0].set_ylabel("Count")

    # Fraud rate by type
    fraud_rate = df.groupby("type")[TARGET_COL].mean() * 100
    bars = axes[1].bar(fraud_rate.index, fraud_rate.values,
                       color=[PALETTE["warning"], PALETTE["fraud"]], edgecolor="white")
    axes[1].set_title("Fraud Rate per Transaction Type (%)")
    axes[1].set_ylabel("Fraud %")
    for bar, v in zip(bars, fraud_rate.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                     f"{v:.2f}%", ha="center", fontsize=10, fontweight="bold")

    fig.tight_layout()
    _save(fig, "02_transaction_types")


def _plot_amount_distribution(df):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Transaction Amount Distributions", fontsize=15, fontweight="bold")

    # Overall log-scale histogram
    axes[0].hist(np.log1p(df["amount"]), bins=60, color=PALETTE["accent"],
                 edgecolor="white", alpha=0.85)
    axes[0].set_title("log(1+amount) — All")
    axes[0].set_xlabel("log(1+amount)")
    axes[0].set_ylabel("Count")

    # By class
    for label, color, name in [(0, PALETTE["legit"], "Legitimate"),
                                 (1, PALETTE["fraud"], "Fraud")]:
        axes[1].hist(np.log1p(df[df[TARGET_COL] == label]["amount"]),
                     bins=50, color=color, alpha=0.65, label=name, edgecolor="white")
    axes[1].set_title("log(1+amount) by Class")
    axes[1].legend()
    axes[1].set_xlabel("log(1+amount)")

    # Box plot by class
    df_box = df[["amount", TARGET_COL]].copy()
    df_box["Class"] = df_box[TARGET_COL].map({0: "Legitimate", 1: "Fraud"})
    df_box["log_amount"] = np.log1p(df_box["amount"])
    axes[2].boxplot(
        [df_box[df_box["Class"] == c]["log_amount"].values for c in ["Legitimate", "Fraud"]],
        labels=["Legitimate", "Fraud"],
        patch_artist=True,
        boxprops=dict(facecolor=PALETTE["accent"], alpha=0.6),
        medianprops=dict(color=PALETTE["fraud"], linewidth=2)
    )
    axes[2].set_title("Box Plot — log(1+amount)")
    axes[2].set_ylabel("log(1+amount)")

    fig.tight_layout()
    _save(fig, "03_amount_distributions")


def _plot_time_analysis(df):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Time-Based Transaction Analysis", fontsize=15, fontweight="bold")

    df = df.copy()
    df["hour"] = df["step"] % 24
    df["day"]  = df["step"] // 24

    # Fraud count by hour
    hourly_fraud = df[df[TARGET_COL] == 1].groupby("hour").size()
    hourly_legit = df[df[TARGET_COL] == 0].groupby("hour").size()
    axes[0, 0].plot(hourly_legit.index, hourly_legit.values,
                    color=PALETTE["legit"], label="Legitimate", linewidth=2)
    axes[0, 0].plot(hourly_fraud.index, hourly_fraud.values,
                    color=PALETTE["fraud"], label="Fraud", linewidth=2)
    axes[0, 0].set_title("Transactions by Hour of Day")
    axes[0, 0].set_xlabel("Hour")
    axes[0, 0].legend()

    # Fraud rate by hour
    hr_rate = df.groupby("hour")[TARGET_COL].mean() * 100
    axes[0, 1].bar(hr_rate.index, hr_rate.values, color=PALETTE["warning"], edgecolor="white")
    axes[0, 1].set_title("Fraud Rate (%) by Hour")
    axes[0, 1].set_xlabel("Hour")
    axes[0, 1].set_ylabel("Fraud %")

    # Transactions by day
    daily = df.groupby(["day", TARGET_COL]).size().unstack(fill_value=0)
    daily.plot(ax=axes[1, 0], color=[PALETTE["legit"], PALETTE["fraud"]])
    axes[1, 0].set_title("Daily Transaction Volume")
    axes[1, 0].set_xlabel("Day")
    axes[1, 0].legend(["Legitimate", "Fraud"])

    # Cumulative fraud over time
    daily_fraud = df[df[TARGET_COL] == 1].groupby("day").size().cumsum()
    axes[1, 1].plot(daily_fraud.index, daily_fraud.values,
                    color=PALETTE["fraud"], linewidth=2.5)
    axes[1, 1].fill_between(daily_fraud.index, daily_fraud.values,
                             alpha=0.2, color=PALETTE["fraud"])
    axes[1, 1].set_title("Cumulative Fraud Cases Over Time")
    axes[1, 1].set_xlabel("Day")
    axes[1, 1].set_ylabel("Cumulative Count")

    fig.tight_layout()
    _save(fig, "04_time_analysis")


def _plot_balance_analysis(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Balance Analysis — Before vs After Transaction", fontsize=15, fontweight="bold")

    fraud_df = df[df[TARGET_COL] == 1]
    legit_df = df[df[TARGET_COL] == 0].sample(min(5000, len(df[df[TARGET_COL] == 0])),
                                               random_state=42)

    for ax, subset, label, color in [
        (axes[0], legit_df, "Legitimate", PALETTE["legit"]),
        (axes[1], fraud_df, "Fraud",      PALETTE["fraud"]),
    ]:
        ax.scatter(np.log1p(subset["oldbalanceOrg"]),
                   np.log1p(subset["newbalanceOrig"]),
                   alpha=0.3, s=10, color=color)
        ax.set_title(f"{label}: Old vs New Balance (Origin)")
        ax.set_xlabel("log(1+oldbalanceOrg)")
        ax.set_ylabel("log(1+newbalanceOrig)")

    fig.tight_layout()
    _save(fig, "05_balance_analysis")


def _plot_correlation_heatmap(df):
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    corr = df[num_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save(fig, "06_correlation_heatmap")


def _plot_fraud_vs_legit_amounts(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Fraud vs Legitimate — Amount Statistics", fontsize=15, fontweight="bold")

    stats = df.groupby(TARGET_COL)["amount"].describe().T
    stats.columns = ["Legitimate", "Fraud"]

    stats.drop("count").plot(kind="bar", ax=axes[0],
                             color=[PALETTE["legit"], PALETTE["fraud"]],
                             edgecolor="white")
    axes[0].set_title("Descriptive Stats of Amount")
    axes[0].tick_params(axis="x", rotation=30)

    # Violin plot
    df_plot = df[["amount", TARGET_COL]].copy()
    df_plot["Class"] = df_plot[TARGET_COL].map({0: "Legitimate", 1: "Fraud"})
    df_plot["log_amount"] = np.log1p(df_plot["amount"])
    parts = axes[1].violinplot(
        [df_plot[df_plot["Class"] == c]["log_amount"].values for c in ["Legitimate", "Fraud"]],
        positions=[1, 2], showmeans=True, showmedians=True
    )
    for pc, color in zip(parts["bodies"], [PALETTE["legit"], PALETTE["fraud"]]):
        pc.set_facecolor(color)
        pc.set_alpha(0.65)
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(["Legitimate", "Fraud"])
    axes[1].set_title("Violin Plot — log(1+amount)")
    axes[1].set_ylabel("log(1+amount)")

    fig.tight_layout()
    _save(fig, "07_fraud_amount_violin")


# ─── CLI ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = load_data(plot=True)
    print(f"\nFinal loaded DataFrame shape: {df.shape}")
