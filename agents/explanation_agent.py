"""
agents/explanation_agent.py
Explanation Generation Agent:
  1. Prototype-based explanations (nearest fraud/legit examples)
  2. Attention-based feature highlighting
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

from utils.prototype_store import PrototypeStore
from config import (SEQ_LEN, PLOTS_DIR, PALETTE, PLOT_DPI,
                    EXPLANATION_MAX_SAMPLES, EXPLANATION_PRIORITY_THRESHOLD,
                    EXPLANATION_RANDOM_SAMPLES)

sns.set_theme(style="whitegrid")


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


class ExplanationAgent:
    """Produces interpretable explanations for each fraud decision."""

    def __init__(self, proto_store: PrototypeStore, lstm_model,
                 feature_names: list):
        self.proto_store   = proto_store
        self.lstm_model    = lstm_model
        self.feature_names = feature_names

    # ── Core explanation method ──────────────────────────────────────────

    def explain(self, X: np.ndarray, fraud_proba: np.ndarray,
                plot_samples: int = 5) -> list[dict]:
        """
        X           : raw (scaled) feature matrix
        fraud_proba : ensemble probability for each sample
        Returns a list aligned by sequence index; non-selected entries are None.
        """
        print("[ExplanationAgent] generating explanations (prioritized subset) ...")

        n = max(0, len(X) - SEQ_LEN + 1)
        if n == 0:
            return []

        max_samples = min(EXPLANATION_MAX_SAMPLES, n)
        selected = self._select_explanation_indices(
            fraud_proba=fraud_proba[:n],
            n_total=n,
            max_samples=max_samples,
            threshold=EXPLANATION_PRIORITY_THRESHOLD,
            random_samples=EXPLANATION_RANDOM_SAMPLES,
        )
        print(f"  Explaining {len(selected):,} / {n:,} sequences")

        embeds, attns = self._extract_embeddings_and_attention(
            self.lstm_model, X, selected, seq_len=SEQ_LEN, batch_size=512
        )

        explanations = [None] * n
        compact_explanations = []

        for row_idx, seq_idx in enumerate(selected):
            proto_result = self.proto_store.query(embeds[row_idx])
            attn_vec = attns[row_idx]

            seq_end = min(seq_idx + SEQ_LEN, len(X))
            feat_slice = X[seq_idx: seq_end]
            attn_col = attn_vec[:len(feat_slice)]
            if len(feat_slice) == len(attn_col):
                feat_importance = np.abs(feat_slice * attn_col[:, None]).mean(axis=0)
            else:
                feat_importance = np.abs(feat_slice).mean(axis=0)

            feat_rank = np.argsort(feat_importance)[::-1][:10]
            top_feats = {
                self.feature_names[j]: round(float(feat_importance[j]), 5)
                for j in feat_rank
                if j < len(self.feature_names)
            }

            fp = proto_result["fraud_prototypes"]
            lp = proto_result["legit_prototypes"]
            avg_fraud_sim = np.mean([p["similarity"] for p in fp]) if fp else 0.0
            avg_legit_sim = np.mean([p["similarity"] for p in lp]) if lp else 0.0

            decision_reason = (
                "HIGH similarity to known fraud patterns"
                if avg_fraud_sim > avg_legit_sim else
                "Higher similarity to legitimate transactions"
            )

            explanation = {
                "sample_idx": int(seq_idx),
                "fraud_probability": round(float(fraud_proba[min(seq_idx, len(fraud_proba)-1)]), 4),
                "attention_weights": attn_vec.tolist(),
                "top_features": top_feats,
                "fraud_proto_sim": round(float(avg_fraud_sim), 4),
                "legit_proto_sim": round(float(avg_legit_sim), 4),
                "decision_reason": decision_reason,
                "prototype_detail": {"fraud": fp[:3], "legit": lp[:3]},
            }
            explanations[seq_idx] = explanation
            compact_explanations.append(explanation)

        if plot_samples > 0 and compact_explanations:
            idxs = np.random.choice(len(compact_explanations),
                                    min(plot_samples, len(compact_explanations)),
                                    replace=False)
            for idx in idxs:
                e = compact_explanations[idx]
                self._plot_single_explanation(e, e["sample_idx"])
            _plot_global_feature_importance(compact_explanations, self.feature_names)
            _plot_prototype_similarity_dist(compact_explanations)
            _plot_attention_overview(attns)

        return explanations

    def _select_explanation_indices(self, fraud_proba: np.ndarray, n_total: int,
                                    max_samples: int, threshold: float,
                                    random_samples: int) -> np.ndarray:
        return _select_explanation_indices(
            fraud_proba=fraud_proba,
            n_total=n_total,
            max_samples=max_samples,
            threshold=threshold,
            random_samples=random_samples,
        )

    def _extract_embeddings_and_attention(self, model, X: np.ndarray,
                                          indices: np.ndarray,
                                          seq_len: int = SEQ_LEN,
                                          batch_size: int = 512):
        return _extract_embeddings_and_attention(
            model=model,
            X=X,
            indices=indices,
            seq_len=seq_len,
            batch_size=batch_size,
        )

    def _plot_single_explanation(self, expl: dict, idx: int):
        fig = plt.figure(figsize=(16, 6))
        gs  = fig.add_gridspec(1, 3, wspace=0.35)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])
        ax3 = fig.add_subplot(gs[2])

        fig.suptitle(
            f"Explanation — Sample #{idx} | "
            f"Fraud Prob={expl['fraud_probability']:.3f} | "
            f"{expl['decision_reason']}",
            fontsize=11, fontweight="bold"
        )

        # ── Attention weights (bar) ────────────────────────────────
        attn = np.array(expl["attention_weights"])
        ax1.bar(range(len(attn)), attn, color=PALETTE["accent"], edgecolor="white")
        ax1.set_title("Attention Weights (Time Steps)")
        ax1.set_xlabel("Step (most recent = last)")
        ax1.set_ylabel("Weight")

        # ── Top features (horizontal bar) ─────────────────────────
        feats = expl["top_features"]
        names = list(feats.keys())[:10]
        vals  = [feats[k] for k in names]
        cmap  = cm.get_cmap("RdYlGn_r")
        norm_vals = np.array(vals)
        norm_vals = (norm_vals - norm_vals.min()) / (norm_vals.max() - norm_vals.min() + 1e-9)
        colors = [cmap(v) for v in norm_vals]
        ax2.barh(names[::-1], vals[::-1], color=colors[::-1], edgecolor="white")
        ax2.set_title("Top Feature Importance")
        ax2.set_xlabel("Attention-weighted Score")
        ax2.tick_params(axis="y", labelsize=8)

        # ── Prototype similarity ───────────────────────────────────
        ax3.bar(["Fraud Sim", "Legit Sim"],
                [expl["fraud_proto_sim"], expl["legit_proto_sim"]],
                color=[PALETTE["fraud"], PALETTE["legit"]], edgecolor="white")
        ax3.set_title("Prototype Similarity")
        ax3.set_ylabel("Cosine Similarity")

        fig.tight_layout()
        _save(fig, f"44_explanation_sample_{idx}")


# ─── Global Explanation Plots ─────────────────────────────────────────────

def _select_explanation_indices(fraud_proba: np.ndarray, n_total: int,
                                max_samples: int, threshold: float,
                                random_samples: int) -> np.ndarray:
    if max_samples >= n_total:
        return np.arange(n_total, dtype=np.int64)

    high_idx = np.where(fraud_proba >= threshold)[0]
    top_idx = np.argsort(fraud_proba)[::-1][:max_samples]
    chosen = []

    if len(high_idx) > 0:
        high_sorted = high_idx[np.argsort(fraud_proba[high_idx])[::-1]]
        chosen.extend(high_sorted[:max_samples].tolist())
    chosen.extend(top_idx.tolist())
    chosen = list(dict.fromkeys(chosen))

    if len(chosen) < max_samples and random_samples > 0:
        rng = np.random.default_rng(42)
        pool = np.setdiff1d(np.arange(n_total), np.array(chosen, dtype=np.int64), assume_unique=False)
        need = min(max_samples - len(chosen), random_samples, len(pool))
        if need > 0:
            chosen.extend(rng.choice(pool, size=need, replace=False).tolist())

    if len(chosen) < max_samples:
        remaining = np.setdiff1d(np.arange(n_total), np.array(chosen, dtype=np.int64), assume_unique=False)
        need = min(max_samples - len(chosen), len(remaining))
        if need > 0:
            chosen.extend(remaining[:need].tolist())

    return np.array(sorted(chosen[:max_samples]), dtype=np.int64)


def _extract_embeddings_and_attention(model, X: np.ndarray, indices: np.ndarray,
                                      seq_len: int = SEQ_LEN,
                                      batch_size: int = 512):
    if len(indices) == 0:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0, seq_len), dtype=np.float32)

    max_start = len(X) - seq_len
    valid = np.array([i for i in indices if 0 <= i <= max_start], dtype=np.int64)
    if len(valid) == 0:
        return np.zeros((0, 1), dtype=np.float32), np.zeros((0, seq_len), dtype=np.float32)

    seqs = np.stack([X[i:i + seq_len] for i in valid], axis=0).astype(np.float32)
    device = next(model.parameters()).device
    model.eval()
    embeds, attns = [], []
    with torch.no_grad():
        for start in range(0, len(seqs), batch_size):
            xb = torch.from_numpy(seqs[start:start + batch_size]).to(device)
            _, attn, ctx = model(xb)
            embeds.append(ctx.cpu().numpy())
            attns.append(attn.cpu().numpy())
    return np.vstack(embeds), np.vstack(attns)


def _plot_global_feature_importance(explanations, feature_names):
    """Aggregate top-feature scores across all explanations."""
    agg = {f: 0.0 for f in feature_names}
    for expl in explanations:
        for f, v in expl["top_features"].items():
            if f in agg:
                agg[f] += v
    sorted_items = sorted(agg.items(), key=lambda x: x[1], reverse=True)[:15]
    names = [i[0] for i in sorted_items[::-1]]
    vals  = [i[1] for i in sorted_items[::-1]]

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.barh(names, vals, color=PALETTE["accent"], edgecolor="white")
    ax.set_title("Global Attention-Weighted Feature Importance (Aggregated)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Cumulative Attention Score")
    ax.tick_params(axis="y", labelsize=9)
    fig.tight_layout()
    _save(fig, "45_global_feature_importance")


def _plot_prototype_similarity_dist(explanations):
    fraud_sims = [e["fraud_proto_sim"] for e in explanations]
    legit_sims = [e["legit_proto_sim"] for e in explanations]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Prototype Similarity Distribution", fontsize=13, fontweight="bold")

    axes[0].hist(fraud_sims, bins=50, color=PALETTE["fraud"],  edgecolor="white", alpha=0.8)
    axes[0].set_title("Similarity to Fraud Prototypes")
    axes[0].set_xlabel("Cosine Similarity")

    axes[1].hist(legit_sims, bins=50, color=PALETTE["legit"],  edgecolor="white", alpha=0.8)
    axes[1].set_title("Similarity to Legit Prototypes")
    axes[1].set_xlabel("Cosine Similarity")

    fig.tight_layout()
    _save(fig, "46_prototype_similarity_dist")


def _plot_attention_overview(attns: np.ndarray):
    """Mean attention weight across all sequences per time step."""
    mean_attn = attns.mean(axis=0)
    std_attn  = attns.std(axis=0)
    steps     = range(len(mean_attn))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Global Attention Analysis (All Sequences)", fontsize=13, fontweight="bold")

    axes[0].bar(steps, mean_attn, color=PALETTE["primary"], edgecolor="white", alpha=0.85)
    axes[0].errorbar(steps, mean_attn, yerr=std_attn, fmt="none",
                     color=PALETTE["fraud"], capsize=3)
    axes[0].set_title("Mean ± Std Attention Weight per Time Step")
    axes[0].set_xlabel("Step"); axes[0].set_ylabel("Attention Weight")

    # Heatmap of first 50 sequences
    sample = attns[:50]
    sns.heatmap(sample, cmap="YlOrRd", ax=axes[1],
                xticklabels=[f"t{i}" for i in range(attns.shape[1])],
                yticklabels=False)
    axes[1].set_title("Attention Weight Heatmap (First 50 Sequences)")
    axes[1].set_xlabel("Time Step")

    fig.tight_layout()
    _save(fig, "47_global_attention_overview")
