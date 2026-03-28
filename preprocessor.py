"""
preprocessor.py
Applies SMOTE oversampling, standard scaling, and train/test split.
Supports both stratified random split and temporal (time-ordered) split.
Generates before/after class distribution plots and PCA visualizations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from imblearn.over_sampling import SMOTE
import joblib

from config import (TARGET_COL, TEST_SIZE, RANDOM_STATE, SMOTE_SAMPLING,
                    MODEL_DIR, PLOTS_DIR, PALETTE, PLOT_DPI,
                    PREPROCESS_CACHE_PATH, ENABLE_PREPROCESS_CACHE,
                    TEMPORAL_SPLIT, TEMPORAL_TRAIN_STEPS)

sns.set_theme(style="whitegrid")


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


def _cache_signature(df: pd.DataFrame) -> str:
    cols = "|".join(df.columns.astype(str).tolist())
    fraud_sum = int(df[TARGET_COL].sum()) if TARGET_COL in df.columns else -1
    return f"rows={len(df)};cols={cols};fraud_sum={fraud_sum};temporal={TEMPORAL_SPLIT}"


# ─── Main ────────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame, plot: bool = True,
               use_cache: bool = ENABLE_PREPROCESS_CACHE,
               save_cache: bool = ENABLE_PREPROCESS_CACHE):
    """
    Returns: X_train, X_test, y_train, y_test, scaler, feature_names
    """
    print("\n" + "=" * 60)
    print("PREPROCESSOR")
    print("=" * 60)

    if use_cache and os.path.exists(PREPROCESS_CACHE_PATH):
        scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
        if os.path.exists(scaler_path):
            cache = np.load(PREPROCESS_CACHE_PATH, allow_pickle=True)
            expected_sig = _cache_signature(df)
            cached_sig = str(cache["cache_signature"].item()) if "cache_signature" in cache else ""
            if cached_sig == expected_sig:
                scaler = joblib.load(scaler_path)
                feature_cols = cache["feature_cols"].tolist()
                print(f"\n  Loaded cached stage-3 arrays -> {PREPROCESS_CACHE_PATH}")
                return (
                    cache["X_train_sc"],
                    cache["X_test_sc"],
                    cache["y_train_res"],
                    cache["y_test"],
                    scaler,
                    feature_cols,
                )
            print("\n  Cache signature mismatch; recomputing stage-3 outputs.")

    # ── Feature / label split ──────────────────────────────────────
    feature_cols = [c for c in df.select_dtypes(include=np.number).columns
                    if c != TARGET_COL and c != "step"]   # exclude step from features
    if "type" in df.columns:
        df = pd.get_dummies(df, columns=["type"], drop_first=False)
        type_cols = [c for c in df.columns if c.startswith("type_")]
        feature_cols += type_cols

    feature_cols = sorted(set(feature_cols))  # deterministic order
    X = df[feature_cols].values
    y = df[TARGET_COL].values

    print(f"\n  Features : {len(feature_cols)} -> {feature_cols}")
    print(f"  X shape  : {X.shape}")
    print(f"  y dist   : {dict(zip(*np.unique(y, return_counts=True)))}")

    # ── Train / test split ────────────────────────────────────────
    if TEMPORAL_SPLIT and "step" in df.columns:
        # Time-ordered split: train on earlier steps, test on later steps.
        # This simulates realistic deployment where the model is evaluated
        # on transactions occurring after the training window ends.
        train_mask = df["step"].values <= TEMPORAL_TRAIN_STEPS
        X_train, y_train = X[train_mask],  y[train_mask]
        X_test,  y_test  = X[~train_mask], y[~train_mask]
        print(f"\n  [Temporal split] Train: steps <= {TEMPORAL_TRAIN_STEPS} "
              f"-> {X_train.shape[0]:,} samples "
              f"({y_train.mean()*100:.3f}% fraud)")
        print(f"  [Temporal split] Test:  steps >  {TEMPORAL_TRAIN_STEPS} "
              f"-> {X_test.shape[0]:,} samples "
              f"({y_test.mean()*100:.3f}% fraud)")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )
        print(f"\n  [Stratified split] Train: {X_train.shape[0]:,}  "
              f"Test: {X_test.shape[0]:,}")

    if plot:
        _plot_before_smote(y_train, y_test)

    # ── SMOTE on train only ───────────────────────────────────────
    print(f"\n  Applying SMOTE (sampling_strategy={SMOTE_SAMPLING}) ...")
    sm = SMOTE(sampling_strategy=SMOTE_SAMPLING, random_state=RANDOM_STATE)
    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
    print(f"  After SMOTE: {dict(zip(*np.unique(y_train_res, return_counts=True)))}")

    # ── Scaling ──────────────────────────────────────────────────
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train_res)
    X_test_sc  = scaler.transform(X_test)

    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")
    joblib.dump(scaler, scaler_path)
    print(f"  Scaler saved -> {scaler_path}")

    if save_cache:
        np.savez_compressed(
            PREPROCESS_CACHE_PATH,
            X_train_sc=X_train_sc,
            X_test_sc=X_test_sc,
            y_train_res=y_train_res,
            y_test=y_test,
            feature_cols=np.array(feature_cols, dtype=object),
            cache_signature=np.array(_cache_signature(df), dtype=object),
        )
        print(f"  Preprocess cache saved -> {PREPROCESS_CACHE_PATH}")

    if plot:
        _plot_after_smote(y_train_res, y_train)
        _plot_feature_distributions(X_train_sc, X_test_sc, feature_cols)
        _plot_pca_2d(X_train_sc, y_train_res)
        _plot_pca_3d(X_train_sc, y_train_res)
        _plot_scaling_effect(X_train, X_train_sc, feature_cols)

    return X_train_sc, X_test_sc, y_train_res, y_test, scaler, feature_cols


# ─── SMOTE Sensitivity Analysis ──────────────────────────────────────────

def smote_sensitivity_analysis(X_raw: np.ndarray, y_raw: np.ndarray,
                                ratios: list = None) -> pd.DataFrame:
    """
    Trains a lightweight XGBoost for each SMOTE oversampling ratio and
    plots recall / precision / F1 vs ratio. Justifies the chosen ratio of 0.15.

    Returns a DataFrame with one row per ratio.
    """
    if ratios is None:
        ratios = [0.05, 0.10, 0.15, 0.20, 0.30]

    from xgboost import XGBClassifier
    from sklearn.metrics import f1_score, recall_score, precision_score

    # Use a fixed stratified split for the sensitivity sweep
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_raw, y_raw, test_size=0.2, stratify=y_raw, random_state=RANDOM_STATE
    )

    print("\n  SMOTE Sensitivity Analysis:")
    print(f"  {'Ratio':>6}  {'Fraud% after':>13}  {'F1':>8}  {'Recall':>8}  {'Precision':>10}")

    rows = []
    for ratio in ratios:
        sm = SMOTE(sampling_strategy=ratio, random_state=RANDOM_STATE)
        Xr, yr = sm.fit_resample(X_tr, y_tr)
        sc = StandardScaler()
        Xr_sc  = sc.fit_transform(Xr)
        Xte_sc = sc.transform(X_te)

        clf = XGBClassifier(
            n_estimators=100, max_depth=5, learning_rate=0.1,
            use_label_encoder=False, eval_metric="aucpr",
            random_state=RANDOM_STATE, n_jobs=-1, verbosity=0
        )
        clf.fit(Xr_sc, yr)
        proba = clf.predict_proba(Xte_sc)[:, 1]
        preds = (proba >= 0.5).astype(int)

        f1  = f1_score(y_te, preds, zero_division=0)
        rec = recall_score(y_te, preds, zero_division=0)
        pre = precision_score(y_te, preds, zero_division=0)
        fraud_pct = yr.mean() * 100

        marker = " <-- chosen" if abs(ratio - SMOTE_SAMPLING) < 1e-9 else ""
        print(f"  {ratio:>6.2f}  {fraud_pct:>13.2f}%  {f1:>8.4f}  "
              f"{rec:>8.4f}  {pre:>10.4f}{marker}")

        rows.append({
            "ratio": ratio,
            "fraud_pct_after": round(fraud_pct, 2),
            "F1": round(f1, 4),
            "Recall": round(rec, 4),
            "Precision": round(pre, 4),
        })

    df_results = pd.DataFrame(rows)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"F1": PALETTE["primary"], "Recall": PALETTE["accent"],
               "Precision": PALETTE["fraud"]}
    for metric, color in colors.items():
        ax.plot(df_results["ratio"], df_results[metric],
                marker="o", lw=2, label=metric, color=color)
    ax.axvline(SMOTE_SAMPLING, color=PALETTE["warning"], linestyle="--",
               lw=1.8, label=f"Chosen ratio = {SMOTE_SAMPLING}")
    ax.set_title("SMOTE Oversampling Ratio Sensitivity Analysis",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("SMOTE Sampling Ratio")
    ax.set_ylabel("Score")
    ax.legend()
    ax.set_xticks(ratios)
    fig.tight_layout()
    _save(fig, "07b_smote_sensitivity")

    return df_results


# ─── Plots ───────────────────────────────────────────────────────────────

def _plot_before_smote(y_train, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Class Distribution Before SMOTE", fontsize=14, fontweight="bold")
    for ax, y, title in [(axes[0], y_train, "Train Set"),
                          (axes[1], y_test,  "Test Set")]:
        counts = np.bincount(y)
        ax.bar(["Legitimate", "Fraud"], counts,
               color=[PALETTE["legit"], PALETTE["fraud"]], edgecolor="white")
        ax.set_title(title)
        ax.set_ylabel("Count")
        for i, v in enumerate(counts):
            ax.text(i, v + 100, f"{v:,}\n({v/y.shape[0]*100:.2f}%)",
                    ha="center", fontsize=9)
    fig.tight_layout()
    _save(fig, "08_before_smote")


def _plot_after_smote(y_res, y_orig):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Class Distribution After SMOTE", fontsize=14, fontweight="bold")

    for ax, y, title in [(axes[0], y_orig, "Before SMOTE"),
                          (axes[1], y_res,  "After SMOTE")]:
        counts = np.bincount(y)
        bars = ax.bar(["Legitimate", "Fraud"], counts,
                      color=[PALETTE["legit"], PALETTE["fraud"]], edgecolor="white")
        ax.set_title(title)
        ax.set_ylabel("Count")
        for bar, v in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                    f"{v:,}", ha="center", fontsize=9, fontweight="bold")

    fig.tight_layout()
    _save(fig, "09_after_smote")


def _plot_feature_distributions(X_train, X_test, feature_cols):
    n = min(len(feature_cols), 12)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3))
    axes = axes.flatten()
    fig.suptitle("Feature Distributions (Scaled) — Train vs Test",
                 fontsize=14, fontweight="bold")

    for i in range(n):
        axes[i].hist(X_train[:, i], bins=40, alpha=0.6, color=PALETTE["accent"],
                     label="Train", density=True)
        axes[i].hist(X_test[:, i],  bins=40, alpha=0.6, color=PALETTE["warning"],
                     label="Test", density=True)
        axes[i].set_title(feature_cols[i], fontsize=8)
        axes[i].legend(fontsize=6)
        axes[i].tick_params(labelsize=6)

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    _save(fig, "10_feature_distributions")


def _plot_pca_2d(X, y):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xp = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(9, 7))
    for label, color, name in [(0, PALETTE["legit"], "Legitimate"),
                                 (1, PALETTE["fraud"], "Fraud")]:
        idx = y == label
        ax.scatter(Xp[idx, 0], Xp[idx, 1], s=5, alpha=0.35,
                   color=color, label=name)
    ax.set_title("PCA 2D — After SMOTE (Scaled Features)", fontsize=13, fontweight="bold")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.legend(markerscale=4)
    fig.tight_layout()
    _save(fig, "11_pca_2d")


def _plot_pca_3d(X, y):
    from mpl_toolkits.mplot3d import Axes3D  # noqa
    pca = PCA(n_components=3, random_state=RANDOM_STATE)
    Xp = pca.fit_transform(X)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for label, color, name in [(0, PALETTE["legit"], "Legitimate"),
                                 (1, PALETTE["fraud"], "Fraud")]:
        idx = y == label
        ax.scatter(Xp[idx, 0], Xp[idx, 1], Xp[idx, 2],
                   s=4, alpha=0.3, c=color, label=name)
    ax.set_title("PCA 3D — After SMOTE", fontsize=13, fontweight="bold")
    ax.legend(markerscale=4)
    fig.tight_layout()
    _save(fig, "12_pca_3d")


def _plot_scaling_effect(X_raw, X_scaled, feature_cols):
    n = min(6, len(feature_cols))
    fig, axes = plt.subplots(n, 2, figsize=(12, n * 2.5))
    fig.suptitle("Scaling Effect: Raw vs Standardized", fontsize=14, fontweight="bold")

    for i in range(n):
        axes[i, 0].hist(X_raw[:, i],    bins=40, color=PALETTE["primary"], alpha=0.8)
        axes[i, 0].set_title(f"Raw: {feature_cols[i]}", fontsize=8)
        axes[i, 1].hist(X_scaled[:, i], bins=40, color=PALETTE["accent"],  alpha=0.8)
        axes[i, 1].set_title(f"Scaled: {feature_cols[i]}", fontsize=8)

    fig.tight_layout()
    _save(fig, "13_scaling_effect")


# ─── CLI ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from data_loader import load_data
    from feature_engineer import engineer_features
    df = load_data(plot=False)
    df = engineer_features(df)
    X_train, X_test, y_train, y_test, scaler, feats = preprocess(df)
    print(f"\nX_train: {X_train.shape}, X_test: {X_test.shape}")