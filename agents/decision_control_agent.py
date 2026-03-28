"""
agents/decision_control_agent.py
Decision Control Agent — aggregates all agent outputs into a final verdict.
Produces per-transaction decisions and batch summary visualizations.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from config import FRAUD_THRESHOLD, PLOTS_DIR, PALETTE, PLOT_DPI, PLOT_MAX_POINTS

sns.set_theme(style="whitegrid")

VERDICTS      = ["BLOCK", "FLAG_FOR_REVIEW", "MANUAL_REVIEW", "APPROVE"]
VERDICT_COLORS = {
    "BLOCK":           "#E74C3C",
    "FLAG_FOR_REVIEW": "#F39C12",
    "MANUAL_REVIEW":   "#3498DB",
    "APPROVE":         "#2ECC71",
}


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


class DecisionControlAgent:
    """
    Combines:
    - fraud_label + fraud_probability (FraudDetectionAgent)
    - risk_level + uncertainty        (RiskAssessmentAgent)
    - explanation                     (ExplanationAgent)
    -> Final verdict per transaction
    """

    UNCERTAINTY_THRESH = 0.15   # above this -> escalate uncertain cases

    def __init__(self):
        self.decision_log = []

    # ── Core decision logic ───────────────────────────────────────────────

    def decide(self, fraud_proba: np.ndarray,
               fraud_labels: np.ndarray,
               risk_results: list[dict],
               explanations: list[dict] = None,
               plot: bool = True) -> list[dict]:
        """
        Returns list of decision dicts with verdict + full context.
        """
        print("\n" + "=" * 60)
        print("DECISION CONTROL AGENT")
        print("=" * 60)

        n = len(fraud_proba)
        decisions = []

        for i in range(n):
            p     = float(fraud_proba[i])
            label = int(fraud_labels[i])
            risk  = risk_results[i] if i < len(risk_results) else {}
            expl  = explanations[i]  if explanations and i < len(explanations) else {}

            risk_level  = risk.get("risk_level", "LOW")
            uncertainty = risk.get("uncertainty", 0.0)
            risk_score  = risk.get("risk_score", 0.0)

            # ── Decision table ─────────────────────────────────────
            if label == 1 and risk_level == "HIGH":
                verdict = "BLOCK"
            elif label == 1 and risk_level == "MEDIUM":
                verdict = "FLAG_FOR_REVIEW"
            elif label == 1 and risk_level == "LOW":
                verdict = "FLAG_FOR_REVIEW"
            elif label == 0 and uncertainty > self.UNCERTAINTY_THRESH:
                verdict = "MANUAL_REVIEW"
            else:
                verdict = "APPROVE"

            decision = {
                "sample_idx":     i,
                "fraud_proba":    round(p, 4),
                "fraud_label":    label,
                "risk_level":     risk_level,
                "risk_score":     risk_score,
                "uncertainty":    uncertainty,
                "verdict":        verdict,
                "explanation":    expl,
            }
            decisions.append(decision)

        self.decision_log.extend(decisions)

        # ── Console summary ────────────────────────────────────────
        summary = self._summarize(decisions)
        if plot:
            plot_decisions = decisions
            if len(decisions) > PLOT_MAX_POINTS:
                rng = np.random.default_rng(42)
                idx = rng.choice(len(decisions), size=PLOT_MAX_POINTS, replace=False)
                plot_decisions = [decisions[i] for i in idx]
            _plot_verdict_distribution(plot_decisions)
            _plot_verdict_risk_heatmap(plot_decisions)
            _plot_proba_by_verdict(plot_decisions)
            _plot_decision_sankey_approx(plot_decisions)
            _plot_uncertainty_by_verdict(plot_decisions)

        return decisions

    # ── Summarize ─────────────────────────────────────────────────────────

    def _summarize(self, decisions: list[dict]) -> dict:
        totals = {v: 0 for v in VERDICTS}
        for d in decisions:
            totals[d["verdict"]] = totals.get(d["verdict"], 0) + 1

        print("\n  Verdict Distribution:")
        for v, c in totals.items():
            pct = c / len(decisions) * 100
            print(f"    {v:20s}: {c:6,}  ({pct:.2f}%)")
        return totals

    def get_log_df(self) -> pd.DataFrame:
        rows = [{
            "sample_idx": d["sample_idx"],
            "fraud_proba": d["fraud_proba"],
            "fraud_label": d["fraud_label"],
            "risk_level":  d["risk_level"],
            "risk_score":  d["risk_score"],
            "uncertainty": d["uncertainty"],
            "verdict":     d["verdict"],
        } for d in self.decision_log]
        return pd.DataFrame(rows)


# ─── Plots ───────────────────────────────────────────────────────────────

def _plot_verdict_distribution(decisions):
    counts = {v: 0 for v in VERDICTS}
    for d in decisions:
        counts[d["verdict"]] = counts.get(d["verdict"], 0) + 1

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Verdict Distribution", fontsize=14, fontweight="bold")

    bars = axes[0].bar(VERDICTS, [counts[v] for v in VERDICTS],
                       color=[VERDICT_COLORS[v] for v in VERDICTS],
                       edgecolor="white", linewidth=1.5)
    axes[0].set_title("Count per Verdict")
    axes[0].set_ylabel("Count")
    for bar, v in zip(bars, VERDICTS):
        axes[0].text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + max(counts.values())*0.01,
                     f"{counts[v]:,}", ha="center", fontweight="bold", fontsize=9)

    axes[1].pie([counts[v] for v in VERDICTS], labels=VERDICTS,
                colors=[VERDICT_COLORS[v] for v in VERDICTS],
                autopct="%1.1f%%", startangle=140,
                wedgeprops={"edgecolor":"white","linewidth":1.5})
    axes[1].set_title("Verdict Proportions")

    fig.tight_layout()
    _save(fig, "48_verdict_distribution")


def _plot_verdict_risk_heatmap(decisions):
    df = pd.DataFrame([{
        "verdict": d["verdict"], "risk_level": d["risk_level"]
    } for d in decisions])
    pivot = pd.crosstab(df["risk_level"], df["verdict"])
    order_risk    = ["HIGH", "MEDIUM", "LOW"]
    order_verdict = [v for v in VERDICTS if v in pivot.columns]
    pivot = pivot.reindex(index=[r for r in order_risk if r in pivot.index],
                          columns=order_verdict, fill_value=0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Risk Level × Verdict", fontsize=14, fontweight="bold")

    sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", ax=axes[0])
    axes[0].set_title("Raw Counts")
    axes[0].set_xlabel("Verdict"); axes[0].set_ylabel("Risk Level")

    pivot_norm = pivot.div(pivot.sum(axis=1), axis=0).fillna(0)
    sns.heatmap(pivot_norm, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1])
    axes[1].set_title("Row-Normalized (% per Risk Level)")
    axes[1].set_xlabel("Verdict"); axes[1].set_ylabel("Risk Level")

    fig.tight_layout()
    _save(fig, "49_verdict_risk_heatmap")


def _plot_proba_by_verdict(decisions):
    df = pd.DataFrame([{
        "verdict": d["verdict"], "fraud_proba": d["fraud_proba"]
    } for d in decisions])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Fraud Probability by Verdict", fontsize=14, fontweight="bold")

    # Box plot
    groups = [df[df["verdict"] == v]["fraud_proba"].values for v in VERDICTS
              if v in df["verdict"].values]
    present = [v for v in VERDICTS if v in df["verdict"].values]
    bp = axes[0].boxplot(groups, labels=present, patch_artist=True,
                         medianprops=dict(color="white", linewidth=2))
    for patch, v in zip(bp["boxes"], present):
        patch.set_facecolor(VERDICT_COLORS[v])
        patch.set_alpha(0.75)
    axes[0].set_title("Probability Box Plot by Verdict")
    axes[0].set_ylabel("Fraud Probability")
    axes[0].tick_params(axis="x", rotation=20)

    # Violin plot
    data  = [df[df["verdict"] == v]["fraud_proba"].values for v in present]
    parts = axes[1].violinplot(data, positions=range(len(present)),
                               showmeans=True, showmedians=True)
    for pc, v in zip(parts["bodies"], present):
        pc.set_facecolor(VERDICT_COLORS[v])
        pc.set_alpha(0.65)
    axes[1].set_xticks(range(len(present)))
    axes[1].set_xticklabels(present, rotation=20)
    axes[1].set_title("Probability Violin Plot by Verdict")
    axes[1].set_ylabel("Fraud Probability")

    fig.tight_layout()
    _save(fig, "50_proba_by_verdict")


def _plot_decision_sankey_approx(decisions):
    """Stacked bar approximation of decision flow."""
    df = pd.DataFrame([{
        "fraud_label": "Fraud" if d["fraud_label"] else "Legit",
        "risk_level":  d["risk_level"],
        "verdict":     d["verdict"]
    } for d in decisions])

    pivot = pd.crosstab(df["fraud_label"], df["verdict"])
    order = [v for v in VERDICTS if v in pivot.columns]

    fig, ax = plt.subplots(figsize=(12, 6))
    bottom = np.zeros(len(pivot))
    for v in order:
        vals = pivot[v].values if v in pivot.columns else np.zeros(len(pivot))
        bars = ax.bar(pivot.index, vals, bottom=bottom,
                      label=v, color=VERDICT_COLORS[v], edgecolor="white", alpha=0.85)
        bottom += vals

    ax.set_title("Decision Flow: True Label -> Verdict (Stacked)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("True Label"); ax.set_ylabel("Count")
    ax.legend(title="Verdict", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    _save(fig, "51_decision_flow_stacked")


def _plot_uncertainty_by_verdict(decisions):
    df = pd.DataFrame([{
        "verdict": d["verdict"], "uncertainty": d["uncertainty"]
    } for d in decisions])

    fig, ax = plt.subplots(figsize=(11, 6))
    present = [v for v in VERDICTS if v in df["verdict"].values]
    data    = [df[df["verdict"] == v]["uncertainty"].values for v in present]
    bp = ax.boxplot(data, labels=present, patch_artist=True,
                    medianprops=dict(color="white", linewidth=2))
    for patch, v in zip(bp["boxes"], present):
        patch.set_facecolor(VERDICT_COLORS[v])
        patch.set_alpha(0.75)
    ax.set_title("Model Uncertainty by Verdict", fontsize=13, fontweight="bold")
    ax.set_xlabel("Verdict"); ax.set_ylabel("Uncertainty (MC Dropout Std)")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    _save(fig, "52_uncertainty_by_verdict")
