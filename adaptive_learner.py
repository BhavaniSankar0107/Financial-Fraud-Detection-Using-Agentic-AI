"""
adaptive_learner.py
Adaptive Learning Module — buffers new labeled samples and retrains/fine-tunes
XGBoost and updates the PrototypeStore when the buffer fills up.
"""

import os
import copy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import deque
from sklearn.metrics import roc_auc_score, f1_score
import joblib

from models.xgb_model       import train_xgb, load_xgb
from models.attention_lstm  import get_embeddings
from utils.prototype_store  import PrototypeStore
from config import (ADAPT_BUFFER_SIZE, ADAPT_RETRAIN_RATIO,
                    MODEL_DIR, PLOTS_DIR, PALETTE, PLOT_DPI, FRAUD_THRESHOLD)

sns.set_theme(style="whitegrid")


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


class AdaptiveLearner:
    """
    Watches a buffer of new labeled transactions. When the buffer reaches
    ADAPT_BUFFER_SIZE, it triggers an incremental update of the models.
    """

    def __init__(self, xgb_model, lstm_model,
                 proto_store: PrototypeStore,
                 X_train_archive: np.ndarray,
                 y_train_archive: np.ndarray,
                 feature_names: list):
        self.xgb_model        = xgb_model
        self.lstm_model       = lstm_model
        self.proto_store      = proto_store
        self.X_archive        = X_train_archive
        self.y_archive        = y_train_archive
        self.feature_names    = feature_names

        self.buffer_X         = deque(maxlen=ADAPT_BUFFER_SIZE * 2)
        self.buffer_y         = deque(maxlen=ADAPT_BUFFER_SIZE * 2)

        self.version          = 1
        self.performance_log  = []          # [(version, auc, f1)]
        self.retrain_count    = 0

    # ── Accept feedback ──────────────────────────────────────────────────

    def add_feedback(self, X_new: np.ndarray, y_new: np.ndarray):
        """Add confirmed labels to the buffer."""
        for x, y in zip(X_new, y_new):
            self.buffer_X.append(x)
            self.buffer_y.append(y)
        print(f"  [AdaptiveLearner] buffer: {len(self.buffer_X)} / {ADAPT_BUFFER_SIZE}")

        if len(self.buffer_X) >= ADAPT_BUFFER_SIZE:
            self._trigger_update()

    # ── Incremental update ───────────────────────────────────────────────

    def _trigger_update(self):
        print("\n  [AdaptiveLearner] Buffer full — triggering incremental update …")
        self.retrain_count += 1

        buf_X = np.array(self.buffer_X)
        buf_y = np.array(self.buffer_y)

        # Mix in a fraction of original training data
        n_archive = int(len(self.X_archive) * ADAPT_RETRAIN_RATIO)
        idx       = np.random.choice(len(self.X_archive), n_archive, replace=False)
        X_mix = np.vstack([self.X_archive[idx], buf_X])
        y_mix = np.concatenate([self.y_archive[idx], buf_y])
        shuffle = np.random.permutation(len(X_mix))
        X_mix, y_mix = X_mix[shuffle], y_mix[shuffle]

        # Split for validation
        split     = int(len(X_mix) * 0.8)
        X_tr, y_tr = X_mix[:split], y_mix[:split]
        X_vl, y_vl = X_mix[split:], y_mix[split:]

        # ── XGBoost retrain ─────────────────────────────────────────
        print("  Retraining XGBoost …")
        prev_xgb = copy.deepcopy(self.xgb_model)
        self.xgb_model = train_xgb(X_tr, y_tr, X_vl, y_vl,
                                    feature_names=self.feature_names, plot=False)

        # Evaluate before / after on buffer
        auc_before = self._eval(prev_xgb, buf_X, buf_y)
        auc_after  = self._eval(self.xgb_model, buf_X, buf_y)
        print(f"  XGB AUC before={auc_before:.4f}  after={auc_after:.4f}")

        if auc_after < auc_before - 0.01:   # rollback if worse
            print("  ⚠  Performance dropped — rolling back XGBoost.")
            self.xgb_model = prev_xgb
        else:
            self.version += 1
            _save_xgb(self.xgb_model, self.version)

        # ── Prototype store update ──────────────────────────────────
        print("  Updating prototype store …")
        embeds = get_embeddings(self.lstm_model, buf_X)
        if len(embeds) == len(buf_y):
            self.proto_store.update(embeds, buf_y[:len(embeds)])

        # Log performance
        f1 = f1_score(buf_y, (self.xgb_model.predict_proba(buf_X)[:, 1]
                               >= FRAUD_THRESHOLD).astype(int), zero_division=0)
        self.performance_log.append({
            "retrain": self.retrain_count,
            "version": self.version,
            "auc":     auc_after,
            "f1":      f1,
            "buf_fraud_pct": buf_y.mean() * 100,
        })
        _plot_adaptation_log(self.performance_log)

        # Clear buffer
        self.buffer_X.clear()
        self.buffer_y.clear()
        print(f"  Adaptation complete. Model version: {self.version}")

    # ── Eval helper ──────────────────────────────────────────────────────

    @staticmethod
    def _eval(model, X, y) -> float:
        if len(np.unique(y)) < 2:
            return 0.5
        proba = model.predict_proba(X)[:, 1]
        return roc_auc_score(y, proba)

    def get_performance_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.performance_log)


# ─── Helpers ─────────────────────────────────────────────────────────────

def _save_xgb(model, version: int):
    path = os.path.join(MODEL_DIR, f"xgb_model_v{version}.pkl")
    joblib.dump(model, path)
    print(f"  [AdaptiveLearner] saved model v{version} -> {path}")


def _plot_adaptation_log(log: list):
    if len(log) < 2:
        return
    df = pd.DataFrame(log)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Adaptive Learning — Performance Over Retrains",
                 fontsize=14, fontweight="bold")

    axes[0].plot(df["retrain"], df["auc"], marker="o",
                 color=PALETTE["accent"], linewidth=2, markersize=6)
    axes[0].set_title("AUC-ROC per Retrain")
    axes[0].set_xlabel("Retrain Count"); axes[0].set_ylabel("AUC")
    axes[0].set_ylim(0.5, 1.0)

    axes[1].plot(df["retrain"], df["f1"], marker="s",
                 color=PALETTE["legit"], linewidth=2, markersize=6)
    axes[1].set_title("F1 Score per Retrain")
    axes[1].set_xlabel("Retrain Count"); axes[1].set_ylabel("F1")

    axes[2].bar(df["retrain"], df["buf_fraud_pct"],
                color=PALETTE["fraud"], edgecolor="white", alpha=0.8)
    axes[2].set_title("Buffer Fraud % per Retrain")
    axes[2].set_xlabel("Retrain Count"); axes[2].set_ylabel("Fraud %")

    fig.tight_layout()
    _save(fig, "53_adaptive_learning_log")
