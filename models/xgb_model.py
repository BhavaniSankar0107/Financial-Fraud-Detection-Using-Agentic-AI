"""
models/xgb_model.py
XGBoost fraud classifier with detailed training diagnostics and plots.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from xgboost import XGBClassifier, plot_importance
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              roc_curve, precision_recall_curve,
                              confusion_matrix, classification_report)
from sklearn.calibration import CalibrationDisplay
from config import XGB_PARAMS, MODEL_DIR, PLOTS_DIR, PALETTE, PLOT_DPI, FRAUD_THRESHOLD

sns.set_theme(style="whitegrid")


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


# ─── Training ────────────────────────────────────────────────────────────

def train_xgb(X_train, y_train, X_val, y_val,
              feature_names=None, plot: bool = True):
    """Train XGBoost, plot learning curves and feature importance."""
    print("\n" + "=" * 60)
    print("XGB MODEL — TRAINING")
    print("=" * 60)

    eval_set = [(X_train, y_train), (X_val, y_val)]
    params = dict(XGB_PARAMS)
    params["early_stopping_rounds"] = 30

    # Scale pos weight for imbalance
    pos = int(y_train.sum())
    neg = len(y_train) - pos
    params["scale_pos_weight"] = neg / max(pos, 1)

    model = XGBClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=eval_set,
        verbose=50,
    )

    print(f"\n  Best iteration: {model.best_iteration}")
    print(f"  Best score    : {model.best_score:.6f}")

    # Save
    model_path = os.path.join(MODEL_DIR, "xgb_model.pkl")
    joblib.dump(model, model_path)
    print(f"  Model saved -> {model_path}")

    if plot and feature_names:
        _plot_learning_curves(model)
        _plot_feature_importance(model, feature_names)
        _plot_xgb_eval(model, X_val, y_val)

    return model


# ─── Evaluation ──────────────────────────────────────────────────────────

def evaluate_xgb(model, X_test, y_test, feature_names=None, plot: bool = True):
    print("\n  XGB Evaluation on Test Set:")
    proba = model.predict_proba(X_test)[:, 1]
    preds = (proba >= FRAUD_THRESHOLD).astype(int)

    auc   = roc_auc_score(y_test, proba)
    ap    = average_precision_score(y_test, proba)
    print(f"  ROC-AUC        : {auc:.4f}")
    print(f"  Avg Precision  : {ap:.4f}")
    print(f"\n{classification_report(y_test, preds, target_names=['Legit','Fraud'])}")

    if plot:
        _plot_roc_pr(y_test, proba, "xgb")
        _plot_confusion_matrix(y_test, preds, "xgb")
        _plot_probability_distribution(y_test, proba, "xgb")
        if feature_names:
            _plot_shap_approximation(model, X_test, feature_names)

    return {"roc_auc": auc, "avg_precision": ap, "proba": proba, "preds": preds}


# ─── Plots ───────────────────────────────────────────────────────────────

def _plot_learning_curves(model):
    results = model.evals_result()
    metric  = list(results["validation_0"].keys())[0]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(results["validation_0"][metric], label="Train",
            color=PALETTE["accent"], linewidth=2)
    ax.plot(results["validation_1"][metric], label="Validation",
            color=PALETTE["fraud"], linewidth=2)
    ax.axvline(model.best_iteration, color=PALETTE["warning"],
               linestyle="--", label=f"Best iter={model.best_iteration}")
    ax.set_title(f"XGBoost Learning Curves — {metric}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Boosting Rounds")
    ax.set_ylabel(metric)
    ax.legend()
    fig.tight_layout()
    _save(fig, "19_xgb_learning_curves")


def _plot_feature_importance(model, feature_names):
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle("XGBoost Feature Importance", fontsize=14, fontweight="bold")
    for ax, imp_type in zip(axes, ["weight", "gain", "cover"]):
        scores = model.get_booster().get_score(importance_type=imp_type)
        # Map fN back to feature names
        mapped = {}
        for k, v in scores.items():
            try:
                idx = int(k.replace("f", ""))
                mapped[feature_names[idx]] = v
            except Exception:
                mapped[k] = v
        sorted_items = sorted(mapped.items(), key=lambda x: x[1], reverse=True)[:20]
        names_sorted = [i[0] for i in sorted_items]
        vals_sorted  = [i[1] for i in sorted_items]
        ax.barh(names_sorted[::-1], vals_sorted[::-1],
                color=PALETTE["accent"], edgecolor="white")
        ax.set_title(f"Importance Type: {imp_type}")
        ax.set_xlabel("Score")
        ax.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    _save(fig, "20_xgb_feature_importance")


def _plot_xgb_eval(model, X_val, y_val):
    proba = model.predict_proba(X_val)[:, 1]
    fpr, tpr, _ = roc_curve(y_val, proba)
    auc = roc_auc_score(y_val, proba)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color=PALETTE["fraud"], lw=2, label=f"XGB (AUC={auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title("XGBoost — Validation ROC Curve", fontsize=13, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    _save(fig, "21_xgb_val_roc")


def _plot_roc_pr(y_true, proba, prefix):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"{prefix.upper()} — ROC & PR Curves", fontsize=13, fontweight="bold")

    # ROC
    fpr, tpr, _ = roc_curve(y_true, proba)
    auc = roc_auc_score(y_true, proba)
    axes[0].plot(fpr, tpr, color=PALETTE["fraud"], lw=2, label=f"AUC={auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend()

    # PR
    prec, rec, _ = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)
    axes[1].plot(rec, prec, color=PALETTE["accent"], lw=2, label=f"AP={ap:.4f}")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    fig.tight_layout()
    _save(fig, f"22_{prefix}_roc_pr")


def _plot_confusion_matrix(y_true, preds, prefix):
    cm = confusion_matrix(y_true, preds)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{prefix.upper()} — Confusion Matrix", fontsize=13, fontweight="bold")

    for ax, norm, title in [(axes[0], None,      "Raw Counts"),
                             (axes[1], "true",   "Row-Normalized")]:
        cm_plot = confusion_matrix(y_true, preds, normalize=norm)
        fmt = ".2f" if norm else "d"
        sns.heatmap(cm_plot, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=["Legit", "Fraud"],
                    yticklabels=["Legit", "Fraud"], ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.tight_layout()
    _save(fig, f"23_{prefix}_confusion_matrix")


def _plot_probability_distribution(y_true, proba, prefix):
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, color, name in [(0, PALETTE["legit"], "Legitimate"),
                                 (1, PALETTE["fraud"], "Fraud")]:
        ax.hist(proba[y_true == label], bins=60, alpha=0.65,
                color=color, label=name, density=True)
    ax.axvline(FRAUD_THRESHOLD, color=PALETTE["warning"],
               linestyle="--", lw=2, label=f"Threshold={FRAUD_THRESHOLD}")
    ax.set_title(f"{prefix.upper()} — Predicted Probability Distribution",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Fraud Probability")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    _save(fig, f"24_{prefix}_prob_distribution")


def _plot_shap_approximation(model, X_test, feature_names):
    """Use booster's score to approximate per-feature impact on test set."""
    scores = model.get_booster().get_score(importance_type="gain")
    mapped = {}
    for k, v in scores.items():
        try:
            idx = int(k.replace("f", ""))
            mapped[feature_names[idx]] = v
        except Exception:
            mapped[k] = v
    sorted_items = sorted(mapped.items(), key=lambda x: x[1], reverse=True)[:15]

    fig, ax = plt.subplots(figsize=(10, 6))
    names = [i[0] for i in sorted_items[::-1]]
    vals  = [i[1] for i in sorted_items[::-1]]
    ax.barh(names, vals, color=PALETTE["accent"], edgecolor="white")
    ax.set_title("XGBoost Feature Gain (Top 15) — Proxy for SHAP",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Gain")
    fig.tight_layout()
    _save(fig, "25_xgb_gain_top15")


# ─── Load helper ─────────────────────────────────────────────────────────

def load_xgb() -> XGBClassifier:
    path = os.path.join(MODEL_DIR, "xgb_model.pkl")
    return joblib.load(path)
