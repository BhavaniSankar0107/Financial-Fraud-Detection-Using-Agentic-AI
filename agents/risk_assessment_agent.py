"""
agents/risk_assessment_agent.py
Risk Assessment Agent: rule-based risk signals + MC Dropout uncertainty.
Generates risk scores and uncertainty visualizations.
Includes MC Dropout stability analysis (pass count sensitivity).
"""

import os
import numpy as np
import torch
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from models.attention_lstm import mc_dropout_predict
from config import (UNCERTAINTY_HIGH_THRESH, UNCERTAINTY_MED_THRESH,
                    AMOUNT_HIGH_PERCENTILE, RISK_MC_PASSES, SEQ_LEN,
                    RISK_UNCERTAINTY_MAX_SAMPLES, RISK_UNCERTAINTY_PRIORITY_THRESHOLD,
                    PLOTS_DIR, PALETTE, PLOT_DPI, PLOT_MAX_POINTS)

sns.set_theme(style="whitegrid")

RISK_LEVELS = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
RISK_COLORS = {"HIGH": PALETTE["fraud"], "MEDIUM": PALETTE["warning"], "LOW": PALETTE["legit"]}


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


class RiskAssessmentAgent:
    """
    Computes:
    - Rule-based risk level (HIGH / MEDIUM / LOW)
    - Model uncertainty via MC Dropout
    - Composite risk score
    """

    def __init__(self, amount_high_pct: float = None):
        self.amount_threshold = amount_high_pct  # set after fit_thresholds

    # ── Fit thresholds from training data ────────────────────────────────

    def fit_thresholds(self, X_train: np.ndarray, feature_names: list):
        """Compute percentile thresholds from training set."""
        if "amount" in feature_names:
            idx = feature_names.index("amount")
            self.amount_threshold = np.percentile(
                X_train[:, idx], AMOUNT_HIGH_PERCENTILE
            )
        elif "log_amount" in feature_names:
            idx = feature_names.index("log_amount")
            self.amount_threshold = np.percentile(
                X_train[:, idx], AMOUNT_HIGH_PERCENTILE
            )
        else:
            self.amount_threshold = float("inf")
        print(f"  [RiskAgent] amount threshold (p{AMOUNT_HIGH_PERCENTILE}): "
              f"{self.amount_threshold:.4f}")

    # ── Assess one batch ─────────────────────────────────────────────────

    def assess(self, X: np.ndarray, feature_names: list,
               fraud_proba: np.ndarray,
               lstm_model=None, plot: bool = False) -> list:
        """
        Returns a list of dicts:
          {risk_level, rule_signals, uncertainty, risk_score}
        """
        n = len(fraud_proba)
        if n == 0:
            return []

        # MC Dropout uncertainty (capped for speed on very large batches)
        std_p = np.zeros(n, dtype=np.float32)
        if lstm_model is not None:
            if n <= RISK_UNCERTAINTY_MAX_SAMPLES:
                _, std_raw = mc_dropout_predict(lstm_model, X, n_passes=RISK_MC_PASSES)
                std_p = _align_uncertainty(std_raw, n)
            else:
                sel = _select_risk_uncertainty_indices(
                    fraud_proba=fraud_proba,
                    n_total=n,
                    max_samples=RISK_UNCERTAINTY_MAX_SAMPLES,
                    threshold=RISK_UNCERTAINTY_PRIORITY_THRESHOLD,
                )
                valid_sel, std_sel = _mc_dropout_uncertainty_subset(
                    lstm_model=lstm_model,
                    X=X,
                    indices=sel,
                    n_passes=RISK_MC_PASSES,
                    seq_len=SEQ_LEN,
                    batch_size=512,
                )
                std_p[valid_sel] = std_sel

        feat_idx = {name: i for i, name in enumerate(feature_names)}

        def _feat_col(name, default=0.0):
            if name in feat_idx:
                return X[:, feat_idx[name]]
            return np.full(n, default, dtype=np.float32)

        is_full_drain = _feat_col("isFullDrain") > 0.5
        if "log_amount" in feat_idx:
            amt_feat = _feat_col("log_amount")
        else:
            amt_feat = _feat_col("amount")
        is_high_amt = amt_feat > self.amount_threshold
        is_round    = _feat_col("isRoundAmount") > 0.5
        is_night    = _feat_col("isNightHour") > 0.5
        dest_zero   = _feat_col("destBalZero") > 0.5

        high_rule = is_full_drain | (is_high_amt & (fraud_proba > 0.7))
        med_rule  = ~high_rule & (is_round | is_night | dest_zero)
        rule_risk = np.where(high_rule, "HIGH", np.where(med_rule, "MEDIUM", "LOW"))

        uncertainty_level = np.where(
            std_p > UNCERTAINTY_HIGH_THRESH, "HIGH",
            np.where(std_p > UNCERTAINTY_MED_THRESH, "MEDIUM", "LOW")
        )

        rule_score = np.where(rule_risk == "HIGH", 1.0,
                     np.where(rule_risk == "MEDIUM", 2.0/3.0, 1.0/3.0))
        unc_score  = np.minimum(std_p / max(UNCERTAINTY_HIGH_THRESH, 1e-9), 1.0)
        risk_score = 0.50 * fraud_proba + 0.30 * rule_score + 0.20 * unc_score

        final_risk = np.where(risk_score > 0.70, "HIGH",
                     np.where(risk_score > 0.40, "MEDIUM", "LOW"))

        results = []
        for i in range(n):
            results.append({
                "risk_level":        final_risk[i],
                "rule_risk":         rule_risk[i],
                "uncertainty_level": uncertainty_level[i],
                "risk_score":        round(float(risk_score[i]), 4),
                "uncertainty":       round(float(std_p[i]), 4),
                "fraud_proba":       round(float(fraud_proba[i]), 4),
                "rule_signals": {
                    "full_drain":  bool(is_full_drain[i]),
                    "high_amount": bool(is_high_amt[i]),
                    "round_amount":bool(is_round[i]),
                    "night_txn":   bool(is_night[i]),
                    "dest_zero":   bool(dest_zero[i]),
                },
            })

        if plot:
            plot_results = results
            if len(results) > PLOT_MAX_POINTS:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(results), size=PLOT_MAX_POINTS, replace=False)
                plot_results = [results[i] for i in idx]
            _plot_risk_distribution(plot_results)
            _plot_risk_score_hist(plot_results)
            _plot_signal_breakdown(plot_results)
            _plot_uncertainty_risk(plot_results)

        return results

    @staticmethod
    def summarize(results: list):
        risk_levels = [r["risk_level"] for r in results]
        counts = {k: risk_levels.count(k) for k in RISK_LEVELS}
        print("\n  Risk Assessment Summary:")
        for level, count in counts.items():
            pct = count / len(results) * 100
            print(f"    {level:6s}: {count:6,} ({pct:.2f}%)")
        return counts

    # ── MC Dropout stability analysis ─────────────────────────────────────

    @staticmethod
    def mc_dropout_stability_analysis(lstm_model,
                                       X_sample: np.ndarray,
                                       pass_counts: list = None) -> pd.DataFrame:
        """
        Tests how stable MC Dropout uncertainty estimates are as the number
        of stochastic forward passes increases (N = 5, 10, 20, 50).
        Reports mean and standard deviation of uncertainty across pass counts.
        Saves a plot to PLOTS_DIR.
        """
        if pass_counts is None:
            pass_counts = [5, 10, 20, 50]

        # Build up to 500 sequences for speed
        n_seq = min(500, max(0, len(X_sample) - SEQ_LEN + 1))
        if n_seq == 0:
            print("  [MC stability] Not enough samples for sequence analysis.")
            return pd.DataFrame()

        seqs = np.stack(
            [X_sample[i: i + SEQ_LEN] for i in range(n_seq)],
            axis=0
        ).astype(np.float32)
        seqs_t = torch.from_numpy(seqs)

        print("\n  MC Dropout Stability Analysis:")
        print(f"  {'N passes':>10}  {'Mean uncertainty':>18}  {'Std of uncertainty':>20}")

        rows = []
        for n_passes in pass_counts:
            mean_p, std_p = mc_dropout_predict(lstm_model, seqs_t, n_passes=n_passes)
            mean_unc = float(std_p.mean())
            std_unc  = float(std_p.std())
            print(f"  {n_passes:>10d}  {mean_unc:>18.6f}  {std_unc:>20.6f}")
            rows.append({
                "n_passes":            n_passes,
                "mean_uncertainty":    round(mean_unc, 6),
                "std_of_uncertainty":  round(std_unc, 6),
            })

        df = pd.DataFrame(rows)

        # Plot
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.errorbar(
            df["n_passes"],
            df["mean_uncertainty"],
            yerr=df["std_of_uncertainty"],
            marker="o", lw=2, capsize=5,
            color=PALETTE["accent"],
            label="Mean uncertainty ± std"
        )
        ax.axvline(
            RISK_MC_PASSES, color=PALETTE["warning"],
            linestyle="--", lw=1.8,
            label=f"Chosen N = {RISK_MC_PASSES} passes"
        )
        ax.set_title("MC Dropout Uncertainty Stability vs Number of Passes",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Number of MC Dropout Passes")
        ax.set_ylabel("Uncertainty (std of predicted probability)")
        ax.legend()
        ax.set_xticks(pass_counts)
        fig.tight_layout()
        _save(fig, "55b_mc_dropout_stability")

        return df


# ─── Helpers ─────────────────────────────────────────────────────────────

def _align_uncertainty(std_raw: np.ndarray, n_target: int) -> np.ndarray:
    std_raw = np.asarray(std_raw, dtype=np.float32)
    if len(std_raw) == 0:
        return np.zeros(n_target, dtype=np.float32)
    if len(std_raw) >= n_target:
        return std_raw[-n_target:]
    pad = np.full(n_target - len(std_raw), float(std_raw[0]), dtype=np.float32)
    return np.concatenate([pad, std_raw], axis=0)


def _select_risk_uncertainty_indices(fraud_proba: np.ndarray, n_total: int,
                                     max_samples: int, threshold: float) -> np.ndarray:
    if max_samples >= n_total:
        return np.arange(n_total, dtype=np.int64)
    high = np.where(fraud_proba >= threshold)[0]
    top  = np.argsort(fraud_proba)[::-1][:max_samples]
    chosen = np.unique(np.concatenate([high[:max_samples], top]))
    if len(chosen) < max_samples:
        remaining = np.setdiff1d(np.arange(n_total), chosen, assume_unique=False)
        chosen = np.concatenate([chosen, remaining[:max_samples - len(chosen)]])
    return np.array(chosen[:max_samples], dtype=np.int64)


def _mc_dropout_uncertainty_subset(lstm_model, X: np.ndarray, indices: np.ndarray,
                                   n_passes: int, seq_len: int, batch_size: int = 512):
    if len(indices) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)

    max_start = len(X) - seq_len
    valid = np.array([i for i in indices if 0 <= i <= max_start], dtype=np.int64)
    if len(valid) == 0:
        return valid, np.zeros(0, dtype=np.float32)

    seqs   = np.stack([X[i:i + seq_len] for i in valid], axis=0).astype(np.float32)
    device = next(lstm_model.parameters()).device
    ds     = torch.utils.data.TensorDataset(torch.from_numpy(seqs))
    dl     = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)

    n      = len(ds)
    mean_p = np.zeros(n, dtype=np.float64)
    m2     = np.zeros(n, dtype=np.float64)
    lstm_model.train()
    with torch.no_grad():
        for p in range(1, n_passes + 1):
            offset = 0
            for (xb,) in dl:
                logits, _, _ = lstm_model(xb.to(device))
                probs  = logits.sigmoid().cpu().numpy().astype(np.float64)
                b      = len(probs)
                delta  = probs - mean_p[offset:offset + b]
                mean_p[offset:offset + b] += delta / p
                delta2 = probs - mean_p[offset:offset + b]
                m2[offset:offset + b] += delta * delta2
                offset += b
    lstm_model.eval()
    var = m2 / max(n_passes, 1)
    return valid, np.sqrt(np.maximum(var, 0.0)).astype(np.float32)


# ─── Plots ───────────────────────────────────────────────────────────────

def _plot_risk_distribution(results):
    levels = [r["risk_level"] for r in results]
    order  = ["HIGH", "MEDIUM", "LOW"]
    counts = {l: levels.count(l) for l in order}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Risk Level Distribution", fontsize=14, fontweight="bold")

    bars = axes[0].bar(order, [counts[l] for l in order],
                       color=[RISK_COLORS[l] for l in order], edgecolor="white")
    axes[0].set_title("Count by Risk Level")
    axes[0].set_ylabel("Count")
    for bar, l in zip(bars, order):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + max(counts.values()) * 0.01,
                     f"{counts[l]:,}", ha="center", fontweight="bold")

    axes[1].pie([counts[l] for l in order], labels=order,
                colors=[RISK_COLORS[l] for l in order],
                autopct="%1.1f%%", startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    axes[1].set_title("Risk Level Pie Chart")

    fig.tight_layout()
    _save(fig, "38_risk_distribution")


def _plot_risk_score_hist(results):
    scores = [r["risk_score"] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Risk Score Analysis", fontsize=14, fontweight="bold")

    axes[0].hist(scores, bins=60, color=PALETTE["primary"], edgecolor="white", alpha=0.85)
    axes[0].set_title("Risk Score Distribution (All)")
    axes[0].set_xlabel("Risk Score"); axes[0].set_ylabel("Count")

    for level in ["HIGH", "MEDIUM", "LOW"]:
        s = [r["risk_score"] for r in results if r["risk_level"] == level]
        axes[1].hist(s, bins=40, alpha=0.65, color=RISK_COLORS[level],
                     label=level, density=True)
    axes[1].set_title("Risk Score Density by Level")
    axes[1].set_xlabel("Risk Score"); axes[1].set_ylabel("Density")
    axes[1].legend()

    fig.tight_layout()
    _save(fig, "39_risk_score_histogram")


def _plot_signal_breakdown(results):
    signal_keys = ["full_drain", "high_amount", "round_amount", "night_txn", "dest_zero"]
    rows = []
    for r in results:
        for sig in signal_keys:
            rows.append({"signal": sig,
                         "triggered": r["rule_signals"].get(sig, False),
                         "risk_level": r["risk_level"]})
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Rule-Based Signal Analysis", fontsize=14, fontweight="bold")

    rates = df.groupby("signal")["triggered"].mean() * 100
    axes[0].barh(rates.index, rates.values, color=PALETTE["accent"], edgecolor="white")
    axes[0].set_title("Signal Trigger Rate (%)")
    axes[0].set_xlabel("Trigger Rate (%)")

    pivot = df.groupby(["signal", "risk_level"])["triggered"].mean().unstack().fillna(0)
    sns.heatmap(pivot * 100, annot=True, fmt=".1f", cmap="YlOrRd", ax=axes[1])
    axes[1].set_title("Signal Activation (%) by Risk Level")

    fig.tight_layout()
    _save(fig, "40_signal_breakdown")


def _plot_uncertainty_risk(results):
    unc   = np.array([r["uncertainty"]  for r in results])
    score = np.array([r["risk_score"]   for r in results])
    proba = np.array([r["fraud_proba"]  for r in results])
    levels= [r["risk_level"]            for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Uncertainty vs Risk Score", fontsize=14, fontweight="bold")

    for level in ["HIGH", "MEDIUM", "LOW"]:
        mask = np.array([l == level for l in levels])
        axes[0].scatter(unc[mask], score[mask], s=8, alpha=0.4,
                        color=RISK_COLORS[level], label=level)
    axes[0].set_title("Uncertainty vs Risk Score")
    axes[0].set_xlabel("MC Dropout Std"); axes[0].set_ylabel("Risk Score")
    axes[0].legend(markerscale=3)

    for level in ["HIGH", "MEDIUM", "LOW"]:
        mask = np.array([l == level for l in levels])
        axes[1].scatter(proba[mask], score[mask], s=8, alpha=0.4,
                        color=RISK_COLORS[level], label=level)
    axes[1].set_title("Fraud Probability vs Risk Score")
    axes[1].set_xlabel("Fraud Probability"); axes[1].set_ylabel("Risk Score")
    axes[1].legend(markerscale=3)

    fig.tight_layout()
    _save(fig, "41_uncertainty_risk_scatter")