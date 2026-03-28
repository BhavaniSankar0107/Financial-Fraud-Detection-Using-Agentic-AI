"""
agents/fraud_detection_agent.py
Fraud Detection Agent: ensembles XGBoost + BiLSTM, returns fraud probability.
Includes ensemble weight grid search to justify the chosen 60:40 split.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, recall_score, precision_score)

from models.xgb_model  import train_xgb, evaluate_xgb, load_xgb
from models.lstm_model  import train_and_evaluate_lstm, evaluate_lstm
from models.attention_lstm import predict_proba, load_lstm

from config import (XGB_WEIGHT, LSTM_WEIGHT, FRAUD_THRESHOLD,
                    SEQ_LEN, MODEL_DIR, PLOTS_DIR, PALETTE, PLOT_DPI)

sns.set_theme(style="whitegrid")


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


class FraudDetectionAgent:
    """
    Combines XGBoost (tabular) + BiLSTM (sequential) scores via
    a weighted ensemble. Produces fraud probability + label.
    The ensemble weight is chosen via a validation-set grid search.
    """

    def __init__(self):
        self.xgb_model     = None
        self.lstm_model    = None
        self.feature_names = None
        self.best_alpha    = XGB_WEIGHT   # updated by grid search

    # ── Training ─────────────────────────────────────────────────────────

    def train(self, X_train, y_train, X_val, y_val,
              feature_names=None, plot: bool = True):
        print("\n" + "=" * 60)
        print("FRAUD DETECTION AGENT — TRAINING")
        print("=" * 60)
        self.feature_names = feature_names

        # XGBoost
        self.xgb_model = train_xgb(
            X_train, y_train, X_val, y_val,
            feature_names=feature_names, plot=plot
        )
        # BiLSTM
        self.lstm_model, _ = train_and_evaluate_lstm(
            X_train, y_train, X_val, y_val,
            X_val, y_val, plot=plot
        )
        print("\n  Both models trained successfully.")

        # ── Ensemble weight grid search on validation set ────────────
        xgb_proba_val  = self.xgb_model.predict_proba(X_val)[:, 1]
        lstm_proba_val = predict_proba(self.lstm_model, X_val)
        # Align lengths for the grid search
        offset = SEQ_LEN - 1
        xgb_val_aligned = xgb_proba_val[offset: offset + len(lstm_proba_val)]
        y_val_aligned   = y_val[offset: offset + len(lstm_proba_val)]

        self.best_alpha = self._grid_search_ensemble_weights(
            xgb_val_aligned, lstm_proba_val, y_val_aligned, plot=plot
        )
        print(f"\n  Grid search best XGB weight: {self.best_alpha:.2f} "
              f"(config default: {XGB_WEIGHT:.2f})")

    # ── Ensemble weight grid search ───────────────────────────────────

    def _grid_search_ensemble_weights(self, xgb_proba_val: np.ndarray,
                                       lstm_proba_val: np.ndarray,
                                       y_val: np.ndarray,
                                       plot: bool = True) -> float:
        """
        Grid search over alpha (XGB weight) in {0.30 ... 0.90}.
        Returns the alpha that maximises validation F1.
        Saves a plot showing F1 / Recall / Precision vs alpha.
        """
        alphas = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
        f1s, recalls, precisions = [], [], []

        for alpha in alphas:
            proba = alpha * xgb_proba_val + (1 - alpha) * lstm_proba_val
            preds = (proba >= FRAUD_THRESHOLD).astype(int)
            f1s.append(f1_score(y_val, preds, zero_division=0))
            recalls.append(recall_score(y_val, preds, zero_division=0))
            precisions.append(precision_score(y_val, preds, zero_division=0))

        best_idx   = int(np.argmax(f1s))
        best_alpha = alphas[best_idx]

        print(f"\n  ── Ensemble Grid Search Results ──")
        print(f"  {'Alpha (XGB)':>12}  {'F1':>8}  {'Recall':>8}  {'Precision':>10}")
        for a, f, r, p in zip(alphas, f1s, recalls, precisions):
            marker = "  <-- best" if a == best_alpha else ""
            print(f"  {a:>12.2f}  {f:>8.4f}  {r:>8.4f}  {p:>10.4f}{marker}")

        if plot:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(alphas, f1s,        marker="o", lw=2, label="F1",
                    color=PALETTE["primary"])
            ax.plot(alphas, recalls,    marker="s", lw=2, label="Recall",
                    color=PALETTE["accent"])
            ax.plot(alphas, precisions, marker="^", lw=2, label="Precision",
                    color=PALETTE["fraud"])
            ax.axvline(best_alpha, color=PALETTE["warning"], linestyle="--",
                       lw=1.8, label=f"Best α = {best_alpha:.2f} (F1={f1s[best_idx]:.4f})")
            ax.set_title("Ensemble Grid Search: Performance vs XGBoost Weight (α)",
                         fontsize=12, fontweight="bold")
            ax.set_xlabel("XGBoost Weight (α)  |  BiLSTM weight = 1 − α")
            ax.set_ylabel("Score")
            ax.legend()
            ax.set_xticks(alphas)
            fig.tight_layout()
            _save(fig, "15_ensemble_grid_search")

        return best_alpha

    # ── Prediction (single batch) ─────────────────────────────────────

    def predict(self, X: np.ndarray, return_components: bool = False):
        """
        Returns fraud_probability (ensemble), fraud_label.
        Uses best_alpha from grid search (falls back to config XGB_WEIGHT).
        """
        xgb_proba  = self.xgb_model.predict_proba(X)[:, 1]
        lstm_proba = predict_proba(self.lstm_model, X)

        offset     = SEQ_LEN - 1
        xgb_align  = xgb_proba[offset: offset + len(lstm_proba)]
        ensemble   = self.best_alpha * xgb_align + (1 - self.best_alpha) * lstm_proba
        labels     = (ensemble >= FRAUD_THRESHOLD).astype(int)

        if return_components:
            return ensemble, labels, xgb_align, lstm_proba
        return ensemble, labels

    # ── Full evaluation ──────────────────────────────────────────────

    def evaluate(self, X_test, y_test, plot: bool = True):
        print("\n  Fraud Detection Agent — Full Evaluation")
        ens_proba, ens_labels, xgb_proba, lstm_proba = self.predict(
            X_test, return_components=True
        )
        offset     = SEQ_LEN - 1
        y_aligned  = y_test[offset: offset + len(ens_proba)]

        auc_ens  = roc_auc_score(y_aligned, ens_proba)
        auc_xgb  = roc_auc_score(y_aligned, xgb_proba)
        auc_lstm = roc_auc_score(y_aligned, lstm_proba)

        print(f"  Ensemble AUC : {auc_ens:.4f}")
        print(f"  XGB AUC      : {auc_xgb:.4f}")
        print(f"  LSTM AUC     : {auc_lstm:.4f}")

        if plot:
            _plot_ensemble_vs_components(y_aligned, ens_proba, xgb_proba, lstm_proba)
            _plot_score_correlation(xgb_proba, lstm_proba)
            _plot_threshold_analysis(y_aligned, ens_proba)

        return {
            "y_aligned":       y_aligned,
            "ensemble_proba":  ens_proba,
            "ensemble_labels": ens_labels,
            "xgb_proba":       xgb_proba,
            "lstm_proba":      lstm_proba,
            "auc_ensemble":    auc_ens,
            "auc_xgb":         auc_xgb,
            "auc_lstm":        auc_lstm,
        }

    # ── Persistence ──────────────────────────────────────────────────

    def load(self, input_dim: int, feature_names=None):
        self.xgb_model     = load_xgb()
        self.lstm_model    = load_lstm(input_dim)
        self.feature_names = feature_names
        print("  FraudDetectionAgent loaded from disk.")


# ─── Plots ───────────────────────────────────────────────────────────────

def _plot_ensemble_vs_components(y_true, ens_proba, xgb_proba, lstm_proba):
    from sklearn.metrics import roc_curve
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Ensemble vs Component Model ROC Curves", fontsize=14, fontweight="bold")

    models = [
        ("Ensemble",    ens_proba,  PALETTE["primary"]),
        ("XGBoost",     xgb_proba,  PALETTE["accent"]),
        ("BiLSTM+Attn", lstm_proba, PALETTE["fraud"]),
    ]

    for ax, (name, proba, color) in zip(axes, models):
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax.plot(fpr, tpr, color=color, lw=2.5, label=f"{name} AUC={auc:.4f}")
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.set_title(name); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
        ax.legend()

    fig.tight_layout()
    _save(fig, "34_ensemble_roc_comparison")

    fig2, ax2 = plt.subplots(figsize=(9, 7))
    ax2.set_title("All Models — ROC Overlay", fontsize=13, fontweight="bold")
    for name, proba, color in models:
        fpr, tpr, _ = roc_curve(y_true, proba)
        auc = roc_auc_score(y_true, proba)
        ax2.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc:.4f})")
    ax2.plot([0, 1], [0, 1], "k--", lw=1)
    ax2.set_xlabel("FPR"); ax2.set_ylabel("TPR"); ax2.legend()
    fig2.tight_layout()
    _save(fig2, "35_combined_roc_overlay")


def _plot_score_correlation(xgb_proba, lstm_proba):
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.scatter(xgb_proba, lstm_proba, s=5, alpha=0.3, color=PALETTE["accent"])
    ax.set_title("XGBoost vs LSTM Predicted Probabilities",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("XGBoost Score")
    ax.set_ylabel("BiLSTM Score")
    r = np.corrcoef(xgb_proba, lstm_proba)[0, 1]
    ax.text(0.05, 0.92, f"Pearson r = {r:.4f}",
            transform=ax.transAxes, fontsize=11, color=PALETTE["primary"])
    fig.tight_layout()
    _save(fig, "36_xgb_lstm_correlation")


def _plot_threshold_analysis(y_true, proba):
    thresholds = np.linspace(0.1, 0.9, 50)
    prec_l, rec_l, f1_l = [], [], []
    for t in thresholds:
        p = (proba >= t).astype(int)
        prec_l.append(precision_score(y_true, p, zero_division=0))
        rec_l.append(recall_score(y_true, p, zero_division=0))
        f1_l.append(f1_score(y_true, p, zero_division=0))

    best_idx = np.argmax(f1_l)
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.plot(thresholds, prec_l, label="Precision", color=PALETTE["accent"],   lw=2)
    ax.plot(thresholds, rec_l,  label="Recall",    color=PALETTE["legit"],    lw=2)
    ax.plot(thresholds, f1_l,   label="F1",        color=PALETTE["fraud"],    lw=2)
    ax.axvline(thresholds[best_idx], color=PALETTE["warning"],
               linestyle="--", lw=2,
               label=f"Best F1 threshold={thresholds[best_idx]:.2f}")
    ax.set_title("Ensemble — Precision / Recall / F1 vs Threshold",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.legend()
    ax.set_xlim(0.1, 0.9)
    fig.tight_layout()
    _save(fig, "37_threshold_analysis")