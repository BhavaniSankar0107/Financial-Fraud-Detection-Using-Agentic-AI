"""
evaluator.py
Comprehensive evaluation module:
- Precision, Recall, F1, AUC-ROC, Average Precision
- AOPC (explanation quality)
- Expected Calibration Error (ECE)
- Prototype fidelity metrics
- Confusion matrices at multiple thresholds
- Precision-Recall curve with verdict operating points
- Detection Error Tradeoff (DET) curve
- Statistical significance tests (McNemar + bootstrap CI)
- Baseline comparisons (plain XGB, RF)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (roc_auc_score, average_precision_score,
                              f1_score, precision_score, recall_score,
                              roc_curve, precision_recall_curve,
                              confusion_matrix, ConfusionMatrixDisplay,
                              det_curve, brier_score_loss,
                              classification_report)
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import calibration_curve
import joblib

from config import (FRAUD_THRESHOLD, MODEL_DIR, PLOTS_DIR,
                    RANDOM_STATE, PALETTE, PLOT_DPI,
                    EVAL_MAX_SAMPLES, RF_BASELINE_MAX_TRAIN_SAMPLES,
                    AOPC_MAX_SAMPLES)
from utils.visualizer import (plot_model_comparison, plot_calibration_curve,
                               plot_metric_radar, plot_error_analysis)

sns.set_theme(style="whitegrid")


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


# ─── Main Evaluator ──────────────────────────────────────────────────────

class Evaluator:
    """Orchestrates evaluation of all models and produces a final report."""

    def __init__(self, feature_names: list):
        self.feature_names = feature_names
        self.results       = {}     # {model_name: {metrics, proba}}

    # ── Register model predictions ───────────────────────────────────────

    def add(self, name: str, y_true: np.ndarray, proba: np.ndarray,
            threshold: float = FRAUD_THRESHOLD):
        preds = (proba >= threshold).astype(int)
        metrics = compute_metrics(y_true, proba, threshold)
        self.results[name] = {"metrics": metrics, "proba": proba,
                               "preds": preds, "y_true": y_true}
        print(f"\n  [{name}] Metrics:")
        for k, v in metrics.items():
            print(f"    {k:20s}: {v:.4f}")

    # ── Train and evaluate baselines ─────────────────────────────────────

    def add_baseline_rf(self, X_train, y_train, X_test, y_test):
        print("\n  Training Random Forest baseline ...")
        rf = RandomForestClassifier(n_estimators=200, max_depth=8,
                                    n_jobs=-1, random_state=RANDOM_STATE,
                                    class_weight="balanced")
        rf.fit(X_train, y_train)
        proba = rf.predict_proba(X_test)[:, 1]
        self.add("RF Baseline", y_test, proba)
        joblib.dump(rf, os.path.join(MODEL_DIR, "rf_baseline.pkl"))
        return rf

    # ── Full report ──────────────────────────────────────────────────────

    def full_report(self, X_test=None, plot: bool = True):
        print("\n" + "=" * 60)
        print("FULL EVALUATION REPORT")
        print("=" * 60)

        rows = []
        for name, r in self.results.items():
            row = {"Model": name}
            row.update(r["metrics"])
            rows.append(row)
        df_metrics = pd.DataFrame(rows).set_index("Model")
        print("\n  Summary Table:")
        print(df_metrics.round(4).to_string())

        if plot:
            ref_y = list(self.results.values())[0]["y_true"]
            proba_dict = {}
            for name, r in self.results.items():
                n = min(len(r["proba"]), len(ref_y))
                proba_dict[name] = r["proba"][:n]
            ref_y = ref_y[:min(len(ref_y), min(len(v) for v in proba_dict.values()))]
            if len(ref_y) > EVAL_MAX_SAMPLES:
                rng = np.random.default_rng(RANDOM_STATE)
                idx = rng.choice(len(ref_y), size=EVAL_MAX_SAMPLES, replace=False)
                idx.sort()
                ref_y      = ref_y[idx]
                proba_dict = {k: v[idx] for k, v in proba_dict.items()}

            plot_model_comparison({k: v[:len(ref_y)] for k, v in proba_dict.items()}, ref_y)
            plot_calibration_curve(proba_dict, ref_y)
            plot_metric_radar({name: r["metrics"] for name, r in self.results.items()})

            _plot_confusion_matrix_grid(self.results)
            _plot_f1_vs_threshold_all(self.results)
            _plot_auc_bar(df_metrics)
            _plot_brier_scores(self.results)

            # ── New: confusion at multiple thresholds ──────────────────
            first = list(self.results.values())[0]
            plot_confusion_at_thresholds(first["y_true"], first["proba"])

            # ── New: DET curve ─────────────────────────────────────────
            plot_det_curve(self.results)

            if X_test is not None:
                for name, r in self.results.items():
                    n = min(len(r["y_true"]), len(X_test), EVAL_MAX_SAMPLES)
                    try:
                        plot_error_analysis(
                            r["y_true"][:n], r["proba"][:n],
                            X_test[:n], self.feature_names, label=name
                        )
                    except Exception as e:
                        print(f"  [warn] error analysis skipped for {name}: {e}")

        return df_metrics

    # ── AOPC — Explanation quality ────────────────────────────────────────

    def explanation_quality_aopc(self, model, X_test: np.ndarray,
                                  feature_importance: np.ndarray,
                                  k_steps: int = 5) -> float:
        """
        AOPC: Area Over the Perturbation Curve.
        Measures how quickly model confidence drops as top features are zeroed.
        Higher AOPC = better explanation faithfulness.
        """
        print("\n  Computing AOPC (explanation quality) ...")
        ranked = np.argsort(feature_importance)[::-1]

        base_proba = model.predict_proba(X_test)[:, 1].mean()
        drops = []
        X_perturbed = X_test.copy()

        for k in range(1, min(k_steps + 1, len(ranked))):
            X_perturbed[:, ranked[:k]] = 0.0
            new_proba = model.predict_proba(X_perturbed)[:, 1].mean()
            drops.append(base_proba - new_proba)

        aopc = np.mean(drops) if drops else 0.0
        print(f"  AOPC: {aopc:.4f}")
        _plot_aopc(drops, k_steps)
        return aopc

    # ── ECE — Uncertainty calibration ────────────────────────────────────

    @staticmethod
    def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
        """Compute ECE — lower is better calibration."""
        bins = np.linspace(0, 1, n_bins + 1)
        ece  = 0.0
        n    = len(y_true)
        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (proba >= lo) & (proba < hi)
            if mask.sum() == 0:
                continue
            acc  = y_true[mask].mean()
            conf = proba[mask].mean()
            ece += (mask.sum() / n) * abs(acc - conf)
        print(f"  ECE: {ece:.4f}")
        return ece

    # ── Prototype fidelity ────────────────────────────────────────────────

    def prototype_fidelity(self, proto_store, embeds_test: np.ndarray,
                            y_test: np.ndarray) -> dict:
        """
        Measures prototype retrieval quality on the test set.

        Metrics:
          prototype_fidelity : fraction of queries where the majority class
                               among retrieved prototypes matches the true label.
          prototype_diversity: mean std of cosine similarities within the
                               retrieved fraud prototype sets (higher = more
                               diverse coverage of fraud patterns).
        """
        from sklearn.metrics import accuracy_score

        print("\n  Computing prototype fidelity metrics ...")
        rng = np.random.default_rng(42)
        n   = len(embeds_test)
        idx = rng.choice(n, size=min(5000, n), replace=False)
        embeds_s = embeds_test[idx]
        y_s      = y_test[idx]

        pred_labels    = []
        all_fraud_sims = []

        for emb in embeds_s:
            result    = proto_store.query(emb)
            fp        = result.get("fraud_prototypes", [])
            lp        = result.get("legit_prototypes", [])
            fraud_sim = np.mean([p["similarity"] for p in fp]) if fp else 0.0
            legit_sim = np.mean([p["similarity"] for p in lp]) if lp else 0.0
            pred_labels.append(1 if fraud_sim > legit_sim else 0)
            if fp:
                all_fraud_sims.append([p["similarity"] for p in fp])

        pred_labels = np.array(pred_labels)
        fidelity    = accuracy_score(y_s, pred_labels)
        diversity   = (np.mean([np.std(s) for s in all_fraud_sims])
                       if all_fraud_sims else 0.0)

        print(f"  Prototype fidelity (kNN accuracy): {fidelity:.4f}")
        print(f"  Prototype diversity (mean std):    {diversity:.4f}")

        # Plot fidelity breakdown by true label
        df_fid = pd.DataFrame({"true": y_s, "pred": pred_labels})
        correct = (df_fid["true"] == df_fid["pred"]).mean() * 100
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.bar(["Correct", "Incorrect"],
               [correct, 100 - correct],
               color=[PALETTE["legit"], PALETTE["fraud"]], edgecolor="white")
        ax.set_title(f"Prototype Retrieval Fidelity = {fidelity:.4f}",
                     fontsize=12, fontweight="bold")
        ax.set_ylabel("Percentage (%)")
        for i, v in enumerate([correct, 100 - correct]):
            ax.text(i, v + 0.5, f"{v:.1f}%", ha="center", fontweight="bold")
        fig.tight_layout()
        _save(fig, "68_prototype_fidelity")

        return {
            "prototype_fidelity":  round(fidelity, 4),
            "prototype_diversity": round(float(diversity), 4),
        }

    # ── Statistical significance tests ────────────────────────────────────

    def significance_tests(self, reference_model: str = "Ensemble (XGB+LSTM)") -> pd.DataFrame:
        """
        For each non-reference model:
          - McNemar's test on prediction disagreements
          - Bootstrap 95% CI on AUC difference vs reference

        Requires: pip install statsmodels
        """
        try:
            from statsmodels.stats.contingency_tables import mcnemar
        except ImportError:
            print("  [warn] statsmodels not installed. Run: pip install statsmodels")
            return pd.DataFrame()

        if reference_model not in self.results:
            print(f"  [warn] reference model '{reference_model}' not found")
            return pd.DataFrame()

        ref = self.results[reference_model]
        y   = ref["y_true"]

        print(f"\n  Statistical Significance Tests (reference: {reference_model})")
        print(f"  {'Model':<28} {'McNemar p':>12} {'ΔAUC 95% CI':>28}")

        rows = []
        for name, r in self.results.items():
            if name == reference_model:
                continue

            # McNemar test
            n_common     = min(len(y), len(r["preds"]))
            ref_correct  = (ref["preds"][:n_common] == y[:n_common])
            cmp_correct  = (r["preds"][:n_common]   == y[:n_common])
            b = int(( ref_correct & ~cmp_correct).sum())
            c = int((~ref_correct &  cmp_correct).sum())
            try:
                result_mn = mcnemar([[0, b], [c, 0]], exact=False, correction=True)
                p_val     = result_mn.pvalue
            except Exception:
                p_val = float("nan")

            # Bootstrap 95% CI for AUC difference
            rng    = np.random.default_rng(42)
            n      = n_common
            diffs  = []
            for _ in range(1000):
                boot_idx = rng.integers(0, n, size=n)
                y_b = y[:n][boot_idx]
                if len(np.unique(y_b)) < 2:
                    continue
                auc_ref = roc_auc_score(y_b, ref["proba"][:n][boot_idx])
                auc_cmp = roc_auc_score(y_b, r["proba"][:n][boot_idx])
                diffs.append(auc_ref - auc_cmp)

            ci_lo = np.percentile(diffs, 2.5)  if diffs else float("nan")
            ci_hi = np.percentile(diffs, 97.5) if diffs else float("nan")

            print(f"  {name:<28} {p_val:>12.4f}   [{ci_lo:+.4f}, {ci_hi:+.4f}]")
            rows.append({
                "model":       name,
                "mcnemar_p":   round(p_val, 4),
                "delta_auc_ci_lo": round(ci_lo, 4),
                "delta_auc_ci_hi": round(ci_hi, 4),
            })

        return pd.DataFrame(rows)

    # ── Ablation study ───────────────────────────────────────────────────

    def ablation_study(self, ablation_configs: list) -> pd.DataFrame:
        """
        Accepts a list of dicts:
          [{"Config": "...", "AUC-ROC": ..., "Recall": ...,
            "ECE": ..., "Alert Volume": ...}, ...]
        Plots and returns the ablation DataFrame.
        """
        df = pd.DataFrame(ablation_configs).set_index("Config")
        print("\n  Ablation Study Results:")
        print(df.round(4).to_string())

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle("Ablation Study — Agent Contribution",
                     fontsize=14, fontweight="bold")
        metric_color = [("AUC-ROC", PALETTE["primary"]),
                        ("Recall",  PALETTE["accent"]),
                        ("Alert Volume", PALETTE["fraud"])]

        for ax, (col, color) in zip(axes, metric_color):
            if col not in df.columns:
                ax.set_visible(False)
                continue
            bars = ax.bar(df.index, df[col], color=color, alpha=0.85, edgecolor="white")
            ax.set_title(col, fontweight="bold")
            ax.tick_params(axis="x", rotation=30, labelsize=7)
            for bar in bars:
                val = bar.get_height()
                label = f"{val:.4f}" if col != "Alert Volume" else f"{int(val):,}"
                ax.text(bar.get_x() + bar.get_width()/2,
                        val * 1.005, label,
                        ha="center", fontsize=7, fontweight="bold")

        fig.tight_layout()
        _save(fig, "70_ablation_study")
        return df


# ─── Standalone metrics ───────────────────────────────────────────────────

def compute_metrics(y_true, proba, threshold=FRAUD_THRESHOLD) -> dict:
    preds = (proba >= threshold).astype(int)
    return {
        "roc_auc":       roc_auc_score(y_true, proba),
        "avg_precision": average_precision_score(y_true, proba),
        "f1":            f1_score(y_true, preds, zero_division=0),
        "precision":     precision_score(y_true, preds, zero_division=0),
        "recall":        recall_score(y_true, preds, zero_division=0),
        "brier":         brier_score_loss(y_true, proba),
    }


# ─── New evaluation plots ─────────────────────────────────────────────────

def plot_confusion_at_thresholds(y_true: np.ndarray, proba: np.ndarray,
                                  thresholds: list = None):
    """
    Side-by-side confusion matrices at the default threshold (0.50)
    and the BLOCK threshold (0.85), showing absolute counts.
    """
    if thresholds is None:
        thresholds = [FRAUD_THRESHOLD, 0.85]

    fig, axes = plt.subplots(1, len(thresholds),
                             figsize=(6 * len(thresholds), 5))
    fig.suptitle("Confusion Matrices at Selected Decision Thresholds",
                 fontsize=13, fontweight="bold")
    if len(thresholds) == 1:
        axes = [axes]

    for ax, t in zip(axes, thresholds):
        preds = (proba >= t).astype(int)
        cm    = confusion_matrix(y_true, preds)
        disp  = ConfusionMatrixDisplay(cm, display_labels=["Legit", "Fraud"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        ax.set_title(
            f"Threshold = {t:.2f}\n"
            f"TP={tp:,}  FP={fp:,}  TN={tn:,}  FN={fn:,}\n"
            f"Precision={prec:.3f}  Recall={rec:.3f}",
            fontsize=9
        )

    fig.tight_layout()
    _save(fig, "66_confusion_at_thresholds")


def plot_pr_operating_points(y_true: np.ndarray, proba: np.ndarray,
                              verdict_thresholds: dict = None,
                              label: str = "Ensemble"):
    """
    Full Precision-Recall curve with operating points marked for each
    verdict tier threshold.

    verdict_thresholds = {"BLOCK": 0.85, "FLAG_FOR_REVIEW": 0.70,
                          "MANUAL_REVIEW": 0.50}
    """
    if verdict_thresholds is None:
        verdict_thresholds = {
            "BLOCK":         0.85,
            "FLAG_FOR_REVIEW": 0.70,
            "MANUAL_REVIEW": 0.50,
        }

    prec_arr, rec_arr, thresh_arr = precision_recall_curve(y_true, proba)
    ap = average_precision_score(y_true, proba)

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(rec_arr, prec_arr, lw=2, color=PALETTE["primary"],
            label=f"{label} (AUPRC = {ap:.4f})")
    ax.fill_between(rec_arr, prec_arr, alpha=0.08, color=PALETTE["primary"])

    op_colors = {
        "BLOCK":           PALETTE["fraud"],
        "FLAG_FOR_REVIEW": PALETTE["warning"],
        "MANUAL_REVIEW":   PALETTE["accent"],
    }
    for name, thr in verdict_thresholds.items():
        idx = np.searchsorted(thresh_arr, thr, side="left")
        idx = min(idx, len(prec_arr) - 2)
        color = op_colors.get(name, PALETTE["muted"])
        ax.scatter(rec_arr[idx], prec_arr[idx], s=180, zorder=5, color=color,
                   label=(f"{name} @ t={thr:.2f}  "
                          f"P={prec_arr[idx]:.3f}  R={rec_arr[idx]:.3f}"))

    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve with Verdict Operating Points",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.tight_layout()
    _save(fig, "65_pr_operating_points")


def plot_det_curve(results: dict):
    """
    Detection Error Tradeoff (DET) curve: False Match Rate vs False Non-Match Rate.
    More informative than ROC under class imbalance.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = [PALETTE["primary"], PALETTE["accent"], PALETTE["fraud"], PALETTE["warning"]]

    for (name, r), color in zip(results.items(), colors):
        try:
            fmr, fnmr, _ = det_curve(r["y_true"], r["proba"])
            ax.plot(fmr * 100, fnmr * 100, lw=2, label=name, color=color)
        except Exception as e:
            print(f"  [warn] DET curve skipped for {name}: {e}")

    ax.set_xlabel("False Match Rate (%)")
    ax.set_ylabel("False Non-Match Rate (%)")
    ax.set_title("Detection Error Tradeoff (DET) Curve",
                 fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.4)
    fig.tight_layout()
    _save(fig, "67_det_curve")


# ─── Existing evaluation plots (unchanged) ───────────────────────────────

def _plot_confusion_matrix_grid(results: dict):
    n    = len(results)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
    axes = np.array(axes).flatten()
    fig.suptitle("Confusion Matrices — All Models", fontsize=14, fontweight="bold")

    for i, (name, r) in enumerate(results.items()):
        cm = confusion_matrix(r["y_true"], r["preds"], normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=["Legit", "Fraud"],
                    yticklabels=["Legit", "Fraud"], ax=axes[i])
        axes[i].set_title(name)
        axes[i].set_xlabel("Predicted"); axes[i].set_ylabel("Actual")

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    _save(fig, "60_confusion_matrix_grid")


def _plot_f1_vs_threshold_all(results: dict):
    fig, ax = plt.subplots(figsize=(12, 6))
    colors  = [PALETTE["primary"], PALETTE["accent"], PALETTE["fraud"],
               PALETTE["warning"], PALETTE["legit"]]
    thresholds = np.linspace(0.05, 0.95, 40)

    for (name, r), color in zip(results.items(), colors):
        y = r["y_true"]
        p = r["proba"]
        if len(y) > EVAL_MAX_SAMPLES:
            y = y[:EVAL_MAX_SAMPLES]
            p = p[:EVAL_MAX_SAMPLES]
        f1s = [f1_score(y, (p >= t).astype(int), zero_division=0)
               for t in thresholds]
        ax.plot(thresholds, f1s, color=color, lw=2, label=name)

    ax.axvline(FRAUD_THRESHOLD, color="black", linestyle="--", lw=1.5,
               label=f"Default threshold={FRAUD_THRESHOLD}")
    ax.set_title("F1 Score vs Decision Threshold — All Models",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Threshold"); ax.set_ylabel("F1 Score"); ax.legend()
    fig.tight_layout()
    _save(fig, "61_f1_threshold_all")


def _plot_auc_bar(df_metrics: pd.DataFrame):
    if "roc_auc" not in df_metrics.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")

    metrics_to_plot = ["roc_auc", "avg_precision", "f1", "precision", "recall"]
    metrics_to_plot = [m for m in metrics_to_plot if m in df_metrics.columns]

    x      = np.arange(len(df_metrics))
    width  = 0.15
    colors = [PALETTE["primary"], PALETTE["accent"], PALETTE["fraud"],
              PALETTE["warning"], PALETTE["legit"]]

    for i, metric in enumerate(metrics_to_plot):
        vals = df_metrics[metric].values
        axes[0].bar(x + i * width, vals, width, label=metric,
                    color=colors[i % len(colors)], edgecolor="white", alpha=0.85)

    axes[0].set_xticks(x + width * len(metrics_to_plot) / 2)
    axes[0].set_xticklabels(df_metrics.index, rotation=20, fontsize=9)
    axes[0].set_title("All Metrics per Model")
    axes[0].set_ylabel("Score")
    axes[0].legend(fontsize=8)

    if "brier" in df_metrics.columns:
        axes[1].bar(df_metrics.index, df_metrics["brier"],
                    color=PALETTE["warning"], edgecolor="white", alpha=0.85)
        axes[1].set_title("Brier Score (Lower = Better)")
        axes[1].set_ylabel("Brier Score")
        axes[1].tick_params(axis="x", rotation=20)

    fig.tight_layout()
    _save(fig, "62_auc_comparison_bar")


def _plot_brier_scores(results: dict):
    names  = list(results.keys())
    briers = [brier_score_loss(r["y_true"], r["proba"]) for r in results.values()]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, briers, color=[PALETTE["accent"]] * len(names), edgecolor="white")
    ax.set_title("Brier Score per Model (Lower = Better Calibration)",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("Brier Score")
    ax.tick_params(axis="x", rotation=20)
    for bar, v in zip(bars, briers):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    _save(fig, "63_brier_scores")


def _plot_aopc(drops: list, k_steps: int):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(range(1, len(drops) + 1), drops, marker="o",
            color=PALETTE["fraud"], lw=2, markersize=7)
    ax.fill_between(range(1, len(drops) + 1), drops,
                    alpha=0.2, color=PALETTE["fraud"])
    ax.set_title("AOPC Curve — Explanation Faithfulness",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Number of Top Features Perturbed")
    ax.set_ylabel("Drop in Average Fraud Probability")
    ax.set_xticks(range(1, len(drops) + 1))
    ax.axhline(0, color="gray", linestyle="--", lw=1)
    ax.text(0.65, 0.85, f"AOPC = {np.mean(drops):.4f}",
            transform=ax.transAxes, fontsize=12, color=PALETTE["primary"],
            fontweight="bold")
    fig.tight_layout()
    _save(fig, "64_aopc_curve")


# ─── CLI ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Run evaluator via orchestrator.py")