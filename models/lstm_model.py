"""
models/lstm_model.py
High-level wrapper around AttentionBiLSTM — training, evaluation, and plots.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              roc_curve, precision_recall_curve,
                              confusion_matrix, classification_report)

from models.attention_lstm import (AttentionBiLSTM, train_lstm,
                                   predict_proba, mc_dropout_predict,
                                   get_attention_weights, load_lstm,
                                   build_sequences)
from config import (FRAUD_THRESHOLD, MC_PASSES, SEQ_LEN,
                    PLOTS_DIR, PALETTE, PLOT_DPI)

sns.set_theme(style="whitegrid")


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


# ─── Main API ────────────────────────────────────────────────────────────

def train_and_evaluate_lstm(X_train, y_train, X_val, y_val,
                             X_test, y_test, plot: bool = True):
    """
    Full pipeline: train -> evaluate -> uncertainty analysis.
    Returns: model, test results dict.
    """
    model = train_lstm(X_train, y_train, X_val, y_val, plot=plot)
    results = evaluate_lstm(model, X_test, y_test, plot=plot)
    return model, results


def evaluate_lstm(model: AttentionBiLSTM, X_test, y_test, plot: bool = True):
    print("\n  BiLSTM Evaluation on Test Set:")

    proba = predict_proba(model, X_test)
    # Align labels with sequence outputs (seq_len - 1 offset)
    y_aligned = y_test[SEQ_LEN - 1:][:len(proba)]

    preds = (proba >= FRAUD_THRESHOLD).astype(int)
    auc   = roc_auc_score(y_aligned, proba)
    ap    = average_precision_score(y_aligned, proba)

    print(f"  ROC-AUC        : {auc:.4f}")
    print(f"  Avg Precision  : {ap:.4f}")
    print(f"\n{classification_report(y_aligned, preds, target_names=['Legit','Fraud'])}")

    # MC Dropout uncertainty
    mean_p, std_p = mc_dropout_predict(model, X_test, n_passes=MC_PASSES)
    mean_p  = mean_p[:len(y_aligned)]
    std_p   = std_p[:len(y_aligned)]

    if plot:
        _plot_lstm_roc_pr(y_aligned, proba)
        _plot_lstm_confusion(y_aligned, preds)
        _plot_lstm_prob_dist(y_aligned, proba)
        _plot_uncertainty(y_aligned, mean_p, std_p)
        _plot_attention_heatmap(model, X_test)
        _plot_uncertainty_vs_error(y_aligned, preds, std_p)

    return {
        "roc_auc": auc, "avg_precision": ap,
        "proba": proba, "preds": preds,
        "uncertainty_mean": mean_p, "uncertainty_std": std_p,
        "y_aligned": y_aligned,
    }


# ─── Plots ───────────────────────────────────────────────────────────────

def _plot_lstm_roc_pr(y_true, proba):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("BiLSTM — ROC & PR Curves (Test Set)", fontsize=13, fontweight="bold")

    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    axes[0].plot(fpr, tpr, color=PALETTE["accent"], lw=2, label=f"AUC={auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title("ROC Curve"); axes[0].legend()

    prec, rec, _ = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    axes[1].plot(rec, prec, color=PALETTE["fraud"], lw=2, label=f"AP={ap:.4f}")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title("PR Curve"); axes[1].legend()

    fig.tight_layout()
    _save(fig, "28_lstm_roc_pr")


def _plot_lstm_confusion(y_true, preds):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("BiLSTM — Confusion Matrix", fontsize=13, fontweight="bold")
    for ax, norm, title in [(axes[0], None, "Raw Counts"),
                             (axes[1], "true", "Normalized")]:
        cm = confusion_matrix(y_true, preds, normalize=norm)
        sns.heatmap(cm, annot=True, fmt=".2f" if norm else "d",
                    cmap="Blues",
                    xticklabels=["Legit","Fraud"],
                    yticklabels=["Legit","Fraud"], ax=ax)
        ax.set_title(title); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    fig.tight_layout()
    _save(fig, "29_lstm_confusion")


def _plot_lstm_prob_dist(y_true, proba):
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, color, name in [(0, PALETTE["legit"], "Legitimate"),
                                 (1, PALETTE["fraud"], "Fraud")]:
        ax.hist(proba[y_true == label], bins=60, alpha=0.65,
                color=color, label=name, density=True)
    ax.axvline(FRAUD_THRESHOLD, color=PALETTE["warning"],
               linestyle="--", lw=2, label=f"Threshold={FRAUD_THRESHOLD}")
    ax.set_title("BiLSTM — Probability Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Fraud Probability"); ax.set_ylabel("Density"); ax.legend()
    fig.tight_layout()
    _save(fig, "30_lstm_prob_distribution")


def _plot_uncertainty(y_true, mean_p, std_p):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("MC Dropout Uncertainty Analysis", fontsize=13, fontweight="bold")

    # Uncertainty distribution per class
    for label, color, name in [(0, PALETTE["legit"], "Legitimate"),
                                 (1, PALETTE["fraud"], "Fraud")]:
        axes[0].hist(std_p[y_true == label], bins=50, alpha=0.65,
                     color=color, label=name, density=True)
    axes[0].set_title("Uncertainty (std) Distribution")
    axes[0].set_xlabel("Std of Probability"); axes[0].legend()

    # Mean prob vs Uncertainty scatter
    axes[1].scatter(mean_p[y_true == 0], std_p[y_true == 0],
                    s=5, alpha=0.3, c=PALETTE["legit"], label="Legitimate")
    axes[1].scatter(mean_p[y_true == 1], std_p[y_true == 1],
                    s=5, alpha=0.3, c=PALETTE["fraud"], label="Fraud")
    axes[1].set_title("Mean Prob vs Uncertainty")
    axes[1].set_xlabel("Mean Probability"); axes[1].set_ylabel("Std")
    axes[1].legend(markerscale=3)

    # Uncertainty histogram (all)
    axes[2].hist(std_p, bins=60, color=PALETTE["primary"], edgecolor="white", alpha=0.8)
    axes[2].set_title("Overall Uncertainty Distribution")
    axes[2].set_xlabel("Uncertainty (std)"); axes[2].set_ylabel("Count")
    axes[2].axvline(std_p.mean(), color=PALETTE["warning"],
                    linestyle="--", lw=2, label=f"Mean={std_p.mean():.4f}")
    axes[2].legend()

    fig.tight_layout()
    _save(fig, "31_mc_dropout_uncertainty")


def _plot_attention_heatmap(model, X_test):
    try:
        attn = get_attention_weights(model, X_test[:100])  # first 100 seqs
        n = min(20, attn.shape[0])

        fig, ax = plt.subplots(figsize=(14, 6))
        sns.heatmap(attn[:n], cmap="YlOrRd", ax=ax,
                    xticklabels=[f"t-{SEQ_LEN-1-i}" for i in range(SEQ_LEN)],
                    yticklabels=[f"seq {i}" for i in range(n)])
        ax.set_title("Attention Weights Heatmap (First 20 Sequences)",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Time Step (t-0 = most recent)")
        ax.set_ylabel("Sequence")
        fig.tight_layout()
        _save(fig, "32_attention_heatmap")
    except Exception as e:
        print(f"  [warn] attention heatmap skipped: {e}")


def _plot_uncertainty_vs_error(y_true, preds, std_p):
    correct   = (preds == y_true)
    wrong     = ~correct

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(std_p[correct], bins=50, alpha=0.65, color=PALETTE["legit"],
            label="Correct", density=True)
    ax.hist(std_p[wrong],   bins=50, alpha=0.65, color=PALETTE["fraud"],
            label="Wrong",   density=True)
    ax.set_title("Uncertainty vs Prediction Correctness", fontsize=12, fontweight="bold")
    ax.set_xlabel("Uncertainty (std)"); ax.set_ylabel("Density"); ax.legend()
    fig.tight_layout()
    _save(fig, "33_uncertainty_vs_errors")
