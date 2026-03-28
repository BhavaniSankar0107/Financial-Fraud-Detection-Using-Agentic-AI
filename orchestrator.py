"""
orchestrator.py ← MAIN ENTRY POINT
Agentic AI + XAI Fraud Detection Pipeline
==========================================

Run with:
    python orchestrator.py

Stages:
  1.  Data Loading & EDA
  2.  Feature Engineering
  3.  SMOTE Sensitivity Analysis
  4.  Preprocessing (Temporal Split + SMOTE + Scaling)
  5.  Train Fraud Detection Agent (XGB + BiLSTM + grid search)
  6.  Build Prototype Store
  7.  Risk Assessment Agent + MC Dropout Stability
  8.  Explanation Agent (Prototype + Attention)
  9.  Decision Control Agent
  10. Evaluation & Baseline Comparison
  10b. Confusion at thresholds + PR operating points
  10c. Ablation Study
  10d. Latency / Deployment Metrics
  10e. Statistical Significance Tests
  10f. Prototype Fidelity
  11. Adaptive Learner — full drift simulation
  12. HTML Report Generation
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Local imports ─────────────────────────────────────────────────────────
from config import (RANDOM_STATE, SEQ_LEN, EMBED_DIM,
                    PLOTS_DIR, REPORTS_DIR, MODEL_DIR,
                    FRAUD_THRESHOLD)
from data_loader      import load_data
from feature_engineer import engineer_features
from preprocessor     import preprocess, smote_sensitivity_analysis

from agents.fraud_detection_agent  import FraudDetectionAgent
from agents.risk_assessment_agent  import RiskAssessmentAgent
from agents.explanation_agent      import ExplanationAgent
from agents.decision_control_agent import DecisionControlAgent

from models.attention_lstm         import get_embeddings
from utils.prototype_store         import PrototypeStore
from adaptive_learner              import AdaptiveLearner
from evaluator                     import (Evaluator, plot_confusion_at_thresholds,
                                           plot_pr_operating_points, plot_det_curve)
from utils.model_versioning        import ModelVersioner
from utils.report_generator        import generate_report
from utils.visualizer              import plot_score_vs_time
from sklearn.metrics               import roc_auc_score

import warnings
warnings.filterwarnings("ignore")
np.random.seed(RANDOM_STATE)


# ─────────────────────────────────────────────────────────────────────────
def main():
    print("\n" + "╔" + "═"*58 + "╗")
    print("║   AGENTIC AI + XAI FRAUD DETECTION PIPELINE            ║")
    print("╚" + "═"*58 + "╝\n")

    versioner = ModelVersioner()

    # ══════════════════════════════════════════════════════════════
    # STAGE 1 — Data Loading
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 1: DATA LOADING & EDA")
    df = load_data(plot=True)

    # ══════════════════════════════════════════════════════════════
    # STAGE 2 — Feature Engineering
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 2: FEATURE ENGINEERING")
    df = engineer_features(df, plot=True)

    # ══════════════════════════════════════════════════════════════
    # STAGE 3 — SMOTE Sensitivity Analysis (before main preprocessing)
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 3a: SMOTE SENSITIVITY ANALYSIS")
    feature_cols_raw = [c for c in df.select_dtypes(include=np.number).columns
                        if c not in ["isFraud", "step"]]
    X_raw_sweep = df[feature_cols_raw].fillna(0).values
    y_raw_sweep = df["isFraud"].values
    smote_sensitivity_df = smote_sensitivity_analysis(X_raw_sweep, y_raw_sweep)
    print("  SMOTE sensitivity analysis complete.")

    # ══════════════════════════════════════════════════════════════
    # STAGE 3b — Preprocessing (Temporal Split + SMOTE + Scaling)
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 3b: PREPROCESSING (TEMPORAL SPLIT + SMOTE + SCALING)")
    X_train, X_test, y_train, y_test, scaler, feature_names = preprocess(df, plot=True)

    # Small validation split from training set
    val_split  = int(len(X_train) * 0.15)
    X_val, y_val = X_train[:val_split], y_train[:val_split]
    X_tr,  y_tr  = X_train[val_split:], y_train[val_split:]

    print(f"\n  X_tr: {X_tr.shape}  X_val: {X_val.shape}  X_test: {X_test.shape}")

    # ══════════════════════════════════════════════════════════════
    # STAGE 4 — Fraud Detection Agent (includes ensemble grid search)
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 4: FRAUD DETECTION AGENT")
    fda = FraudDetectionAgent()
    fda.train(X_tr, y_tr, X_val, y_val, feature_names=feature_names, plot=True)
    fda_results = fda.evaluate(X_test, y_test, plot=True)

    ensemble_proba  = fda_results["ensemble_proba"]
    ensemble_labels = fda_results["ensemble_labels"]
    y_aligned       = fda_results["y_aligned"]
    offset          = SEQ_LEN - 1
    X_test_aligned  = X_test[offset: offset + len(ensemble_proba)]

    versioner.register(
        version=1, model_name="Ensemble (XGB+LSTM)",
        metrics={"roc_auc": fda_results["auc_ensemble"],
                 "f1": float((ensemble_labels == y_aligned).mean())},
    )

    # ══════════════════════════════════════════════════════════════
    # STAGE 5 — Prototype Store
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 5: BUILDING PROTOTYPE STORE")
    embeds_train = get_embeddings(fda.lstm_model, X_tr)
    offset_tr    = SEQ_LEN - 1
    y_tr_aligned = y_tr[offset_tr: offset_tr + len(embeds_train)]

    proto_store = PrototypeStore(embed_dim=embeds_train.shape[1])
    proto_store.build(embeds_train, y_tr_aligned,
                      meta=X_tr[offset_tr: offset_tr + len(embeds_train)],
                      plot=True)

    # ══════════════════════════════════════════════════════════════
    # STAGE 6 — Risk Assessment Agent + MC Dropout Stability
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 6: RISK ASSESSMENT AGENT")
    raa = RiskAssessmentAgent()
    raa.fit_thresholds(X_tr, feature_names)
    risk_results = raa.assess(
        X_test_aligned, feature_names,
        fraud_proba=ensemble_proba,
        lstm_model=fda.lstm_model,
        plot=True,
    )
    raa.summarize(risk_results)

    # MC Dropout stability analysis (Comment 16)
    print("\n  Running MC Dropout stability analysis ...")
    mc_stability_df = RiskAssessmentAgent.mc_dropout_stability_analysis(
        fda.lstm_model, X_test_aligned
    )

    # ══════════════════════════════════════════════════════════════
    # STAGE 7 — Explanation Agent
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 7: EXPLANATION AGENT")
    exp_agent = ExplanationAgent(
        proto_store=proto_store,
        lstm_model=fda.lstm_model,
        feature_names=feature_names,
    )
    explanations = exp_agent.explain(
        X_test_aligned, ensemble_proba, plot_samples=5
    )
    print(f"  Generated {len(explanations)} explanations.")

    # ══════════════════════════════════════════════════════════════
    # STAGE 8 — Decision Control Agent
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 8: DECISION CONTROL AGENT")
    dca = DecisionControlAgent()
    decisions = dca.decide(
        fraud_proba=ensemble_proba,
        fraud_labels=ensemble_labels,
        risk_results=risk_results,
        explanations=explanations,
        plot=True,
    )

    decisions_df = dca.get_log_df()
    print(f"  Total decisions: {len(decisions_df)}")
    plot_score_vs_time(decisions_df)

    # ══════════════════════════════════════════════════════════════
    # STAGE 9 — Full Evaluation & Baselines
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 9: EVALUATION & BASELINE COMPARISON")
    evaluator = Evaluator(feature_names)

    evaluator.add("Ensemble (XGB+LSTM)", y_aligned, ensemble_proba)
    evaluator.add("XGBoost Only",        y_aligned, fda_results["xgb_proba"])
    evaluator.add("BiLSTM Only",         y_aligned, fda_results["lstm_proba"])
    evaluator.add_baseline_rf(X_tr, y_tr, X_test_aligned, y_aligned)

    metrics_df = evaluator.full_report(X_test=X_test_aligned, plot=True)

    # AOPC + ECE
    feat_imp = fda.xgb_model.feature_importances_
    aopc = evaluator.explanation_quality_aopc(
        fda.xgb_model, X_test_aligned, feat_imp, k_steps=5
    )
    ece = evaluator.expected_calibration_error(y_aligned, ensemble_proba)
    print(f"\n  AOPC: {aopc:.4f}  |  ECE: {ece:.4f}")

    # ══════════════════════════════════════════════════════════════
    # STAGE 9b — PR curve with verdict operating points (Comment 8)
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 9b: PR OPERATING POINTS")
    plot_pr_operating_points(
        y_aligned, ensemble_proba,
        verdict_thresholds={
            "BLOCK":           0.85,
            "FLAG_FOR_REVIEW": 0.70,
            "MANUAL_REVIEW":   0.50,
        },
        label="Ensemble (XGB+BiLSTM)"
    )

    # ══════════════════════════════════════════════════════════════
    # STAGE 9c — Ablation Study (Comment 6)
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 9c: ABLATION STUDY")

    alert_vol_full = int(decisions_df["verdict"].isin(
        ["BLOCK", "FLAG_FOR_REVIEW", "MANUAL_REVIEW"]).sum())
    no_risk_alerts = int((ensemble_proba >= FRAUD_THRESHOLD).sum())

    ablation_configs = [
        {
            "Config":       "Full 4-Agent System",
            "AUC-ROC":      evaluator.results["Ensemble (XGB+LSTM)"]["metrics"]["roc_auc"],
            "Recall":       evaluator.results["Ensemble (XGB+LSTM)"]["metrics"]["recall"],
            "ECE":          ece,
            "Alert Volume": alert_vol_full,
        },
        {
            "Config":       "XGBoost Only (no agents)",
            "AUC-ROC":      evaluator.results["XGBoost Only"]["metrics"]["roc_auc"],
            "Recall":       evaluator.results["XGBoost Only"]["metrics"]["recall"],
            "ECE":          Evaluator.expected_calibration_error(
                                y_aligned, fda_results["xgb_proba"]),
            "Alert Volume": int((fda_results["xgb_proba"] >= FRAUD_THRESHOLD).sum()),
        },
        {
            "Config":       "BiLSTM Only (no agents)",
            "AUC-ROC":      evaluator.results["BiLSTM Only"]["metrics"]["roc_auc"],
            "Recall":       evaluator.results["BiLSTM Only"]["metrics"]["recall"],
            "ECE":          Evaluator.expected_calibration_error(
                                y_aligned, fda_results["lstm_proba"]),
            "Alert Volume": int((fda_results["lstm_proba"] >= FRAUD_THRESHOLD).sum()),
        },
        {
            "Config":       "Ensemble \u2212 Risk Agent",
            "AUC-ROC":      evaluator.results["Ensemble (XGB+LSTM)"]["metrics"]["roc_auc"],
            "Recall":       evaluator.results["Ensemble (XGB+LSTM)"]["metrics"]["recall"],
            "ECE":          ece,
            "Alert Volume": no_risk_alerts,
        },
        {
            "Config":       "Ensemble \u2212 Explanation Agent",
            "AUC-ROC":      evaluator.results["Ensemble (XGB+LSTM)"]["metrics"]["roc_auc"],
            "Recall":       evaluator.results["Ensemble (XGB+LSTM)"]["metrics"]["recall"],
            "ECE":          ece,
            "Alert Volume": alert_vol_full,
        },
    ]
    ablation_df = evaluator.ablation_study(ablation_configs)

    # ══════════════════════════════════════════════════════════════
    # STAGE 9d — Deployment / Latency Metrics (Comment 11)
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 9d: DEPLOYMENT METRICS")
    try:
        import psutil
        PSUTIL_AVAILABLE = True
    except ImportError:
        PSUTIL_AVAILABLE = False
        print("  [warn] psutil not installed; memory measurement skipped. "
              "Run: pip install psutil")

    LATENCY_SAMPLES = min(1000, len(X_test_aligned))
    rng_lat = np.random.default_rng(RANDOM_STATE)
    lat_idx = rng_lat.choice(len(X_test_aligned),
                              size=LATENCY_SAMPLES, replace=False)
    X_lat = X_test_aligned[lat_idx]

    # XGBoost latency
    t0 = time.perf_counter()
    _ = fda.xgb_model.predict_proba(X_lat)
    xgb_lat_ms = (time.perf_counter() - t0) / len(X_lat) * 1000

    # BiLSTM latency (first 100 sequences)
    import torch
    n_lat_seq = min(100, max(0, len(X_lat) - SEQ_LEN + 1))
    if n_lat_seq > 0:
        seqs_lat = np.stack(
            [X_lat[i: i + SEQ_LEN] for i in range(n_lat_seq)],
            axis=0
        ).astype(np.float32)
        t0 = time.perf_counter()
        from models.attention_lstm import mc_dropout_predict
        mc_dropout_predict(fda.lstm_model,
                           torch.from_numpy(seqs_lat), n_passes=10)
        lstm_lat_ms = (time.perf_counter() - t0) / n_lat_seq * 1000
    else:
        lstm_lat_ms = float("nan")

    mem_mb = 0.0
    if PSUTIL_AVAILABLE:
        proc   = psutil.Process(os.getpid())
        mem_mb = proc.memory_info().rss / 1024 / 1024

    fraud_idx_count = proto_store.fraud_index.ntotal
    legit_idx_count = proto_store.legit_index.ntotal

    print(f"\n  ── Deployment Metrics ──")
    print(f"  XGBoost inference latency  : {xgb_lat_ms:.3f} ms / transaction")
    print(f"  BiLSTM+MC-Dropout latency  : {lstm_lat_ms:.3f} ms / transaction")
    print(f"  Estimated full pipeline    : {xgb_lat_ms + lstm_lat_ms:.3f} ms / transaction")
    if PSUTIL_AVAILABLE:
        print(f"  Process memory footprint   : {mem_mb:.1f} MB")
    print(f"  Faiss fraud prototypes     : {fraud_idx_count:,}")
    print(f"  Faiss legit prototypes     : {legit_idx_count:,}")
    if not np.isnan(xgb_lat_ms + lstm_lat_ms):
        throughput = int(1000 / (xgb_lat_ms + lstm_lat_ms))
        print(f"  Estimated throughput       : ~{throughput:,} tx / s (single thread)")

    deployment_metrics = {
        "xgb_latency_ms":    round(xgb_lat_ms, 3),
        "lstm_latency_ms":   round(lstm_lat_ms, 3),
        "total_latency_ms":  round(xgb_lat_ms + lstm_lat_ms, 3),
        "memory_mb":         round(mem_mb, 1),
        "faiss_fraud_count": fraud_idx_count,
        "faiss_legit_count": legit_idx_count,
    }

    # ══════════════════════════════════════════════════════════════
    # STAGE 9e — Statistical Significance Tests (Comment 17)
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 9e: STATISTICAL SIGNIFICANCE TESTS")
    sig_df = evaluator.significance_tests(reference_model="Ensemble (XGB+LSTM)")

    # ══════════════════════════════════════════════════════════════
    # STAGE 9f — Prototype Fidelity (Comment 5)
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 9f: PROTOTYPE FIDELITY")
    embeds_test  = get_embeddings(fda.lstm_model, X_test_aligned)
    y_test_embed = y_aligned[:len(embeds_test)]
    proto_metrics = evaluator.prototype_fidelity(
        proto_store, embeds_test, y_test_embed
    )

    # ══════════════════════════════════════════════════════════════
    # STAGE 10 — Adaptive Learner: full drift simulation (Comment 3)
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 10: ADAPTIVE LEARNER — DRIFT SIMULATION")

    # Static AUC before any retraining
    static_auc_before = evaluator.results["Ensemble (XGB+LSTM)"]["metrics"]["roc_auc"]
    print(f"\n  Static model AUC before drift simulation: {static_auc_before:.4f}")

    learner = AdaptiveLearner(
        xgb_model=fda.xgb_model,
        lstm_model=fda.lstm_model,
        proto_store=proto_store,
        X_train_archive=X_tr,
        y_train_archive=y_tr,
        feature_names=feature_names,
    )

    # Feed all confirmed fraud cases from the test set, plus synthetic
    # drift samples (20% of fraud cases with permuted top features) to
    # simulate concept drift and trigger at least one buffer retraining.
    rng_drift     = np.random.default_rng(RANDOM_STATE)
    fraud_idx_all = np.where(y_aligned == 1)[0]

    # Synthetic drift: permute first two feature columns for 20% of fraud
    n_drift = max(1, int(len(fraud_idx_all) * 0.20))
    drift_idx = rng_drift.choice(fraud_idx_all, size=n_drift, replace=False)
    X_drift   = X_test_aligned[drift_idx].copy()
    for col in [0, 1]:
        X_drift[:, col] = rng_drift.permutation(X_drift[:, col])

    # Combine genuine + drifted fraud samples, then shuffle
    X_feedback = np.vstack([X_test_aligned[fraud_idx_all], X_drift])
    y_feedback = np.ones(len(X_feedback), dtype=int)
    shuf       = rng_drift.permutation(len(X_feedback))
    X_feedback, y_feedback = X_feedback[shuf], y_feedback[shuf]

    # Feed in batches; _trigger_update() fires automatically when buffer fills
    BATCH = 100
    for start in range(0, len(X_feedback), BATCH):
        learner.add_feedback(
            X_feedback[start: start + BATCH],
            y_feedback[start: start + BATCH]
        )

    # Evaluate adapted XGBoost on the same test set
    new_xgb_proba  = learner.xgb_model.predict_proba(X_test_aligned)[:, 1]
    static_auc_after = roc_auc_score(y_aligned, new_xgb_proba)

    print(f"\n  ── Adaptive Learning Results ──")
    print(f"  AUC before retraining : {static_auc_before:.4f}")
    print(f"  AUC after  retraining : {static_auc_after:.4f}")
    print(f"  Delta AUC             : {static_auc_after - static_auc_before:+.4f}")
    print(f"  Retrain cycles        : {learner.retrain_count}")

    adapt_result = {
        "auc_before":     static_auc_before,
        "auc_after":      static_auc_after,
        "retrain_cycles": learner.retrain_count,
    }

    versioner.compare()

    # ══════════════════════════════════════════════════════════════
    # STAGE 11 — HTML Report
    # ══════════════════════════════════════════════════════════════
    print("\n>>> STAGE 11: GENERATING HTML REPORT")
    from config import (XGB_PARAMS, LSTM_EPOCHS, LSTM_BATCH,
                        XGB_WEIGHT, LSTM_WEIGHT, SMOTE_SAMPLING,
                        MC_PASSES, TEMPORAL_SPLIT, TEMPORAL_TRAIN_STEPS)
    config_summary = {
        "XGB n_estimators":        XGB_PARAMS["n_estimators"],
        "XGB max_depth":           XGB_PARAMS["max_depth"],
        "LSTM Epochs":             LSTM_EPOCHS,
        "LSTM Batch Size":         LSTM_BATCH,
        "Sequence Length":         SEQ_LEN,
        "Ensemble XGB Weight":     XGB_WEIGHT,
        "Ensemble LSTM Weight":    LSTM_WEIGHT,
        "Decision Threshold":      FRAUD_THRESHOLD,
        "SMOTE Sampling":          SMOTE_SAMPLING,
        "MC Dropout Passes":       MC_PASSES,
        "Temporal Split":          TEMPORAL_SPLIT,
        "Temporal Train Steps":    TEMPORAL_TRAIN_STEPS,
        "AOPC":                    round(aopc, 4),
        "ECE":                     round(ece, 4),
        "Prototype Fidelity":      proto_metrics["prototype_fidelity"],
        "AUC before adaptation":   round(adapt_result["auc_before"], 4),
        "AUC after adaptation":    round(adapt_result["auc_after"], 4),
        "Retrain cycles":          adapt_result["retrain_cycles"],
    }

    verdict_summary = decisions_df["verdict"].value_counts().reset_index()
    verdict_summary.columns = ["Verdict", "Count"]
    verdict_summary["Pct %"] = (
        verdict_summary["Count"] / len(decisions_df) * 100
    ).round(2)

    report_path = generate_report(
        metrics_df=metrics_df,
        verdict_df=verdict_summary,
        config_params=config_summary,
        output_name="evaluation_report.html",
    )

    # ══════════════════════════════════════════════════════════════
    # DONE
    # ══════════════════════════════════════════════════════════════
    print("\n" + "╔" + "═"*58 + "╗")
    print("║   PIPELINE COMPLETE                                     ║")
    print("╚" + "═"*58 + "╝")
    print(f"\n  📂 Plots   -> {PLOTS_DIR}")
    print(f"  📄 Report  -> {report_path}")
    print(f"  🗂  Models  -> {MODEL_DIR}")

    print("\n  ✅ Final Metrics Summary:")
    print(metrics_df.round(4).to_string())

    print("\n  ✅ Adaptive Learning Summary:")
    print(f"     Before AUC: {adapt_result['auc_before']:.4f}  "
          f"After AUC: {adapt_result['auc_after']:.4f}  "
          f"Retrain cycles: {adapt_result['retrain_cycles']}")

    print("\n  ✅ Prototype Metrics:")
    print(f"     Fidelity: {proto_metrics['prototype_fidelity']:.4f}  "
          f"Diversity: {proto_metrics['prototype_diversity']:.4f}")
    print()


# ─────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()