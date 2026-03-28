"""
config.py - Central configuration for Agentic AI Fraud Detection System
"""

import os

# ─── Paths ─────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "data")
MODEL_DIR       = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR     = os.path.join(BASE_DIR, "results")
PLOTS_DIR       = os.path.join(RESULTS_DIR, "plots")
REPORTS_DIR     = os.path.join(RESULTS_DIR, "reports")
PROTO_DIR       = os.path.join(BASE_DIR, "prototype_store")
PREPROCESS_CACHE_PATH = os.path.join(MODEL_DIR, "preprocessed_stage3.npz")

RAW_DATA_PATH   = os.path.join(DATA_DIR, "paysim.csv")

for d in [DATA_DIR, MODEL_DIR, RESULTS_DIR, PLOTS_DIR, REPORTS_DIR, PROTO_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Data ──────────────────────────────────────────────────────────────────
FRAUD_TX_TYPES      = ["TRANSFER", "CASH_OUT"]
TARGET_COL          = "isFraud"
DROP_COLS           = ["nameOrig", "nameDest", "isFlaggedFraud"]
TEST_SIZE           = 0.20
RANDOM_STATE        = 42
SMOTE_SAMPLING      = 0.15          # fraud : non-fraud ratio after SMOTE

# ─── Temporal Split ────────────────────────────────────────────────────────
# When TEMPORAL_SPLIT=True, transactions with step <= TEMPORAL_TRAIN_STEPS
# are used for training and the rest for testing, simulating realistic
# deployment where the model is evaluated on future unseen transactions.
TEMPORAL_SPLIT        = True         # set False to revert to stratified split
TEMPORAL_TRAIN_STEPS  = 520          # steps 0-520 (~70% of 744 total steps)

# ─── Feature Engineering ───────────────────────────────────────────────────
VELOCITY_WINDOW_HRS = 3             # rolling window for velocity features
ROUND_AMT_DIVISOR   = 1000

# ─── XGBoost ───────────────────────────────────────────────────────────────
XGB_PARAMS = {
    "n_estimators":     400,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "use_label_encoder":False,
    "eval_metric":      "aucpr",
    "random_state":     RANDOM_STATE,
    "n_jobs":           -1,
}

# ─── LSTM / Attention ──────────────────────────────────────────────────────
SEQ_LEN         = 10            # transactions per sequence window
LSTM_HIDDEN     = 128
LSTM_LAYERS     = 2
ATTENTION_DIM   = 64
DROPOUT_RATE    = 0.3
LSTM_EPOCHS     = 20
LSTM_BATCH      = 256
LSTM_LR         = 1e-3
LSTM_MAX_TRAIN_SEQS_PER_EPOCH = 80000
LSTM_MAX_VAL_SEQS_PER_EPOCH   = 20000
LSTM_RESUME_TRAINING          = True
LSTM_CHECKPOINT_PATH          = os.path.join(MODEL_DIR, "attention_lstm_checkpoint.pt")
LSTM_HISTORY_PATH             = os.path.join(MODEL_DIR, "attention_lstm_history.json")

# Cache stage-3 outputs to skip repeated preprocessing when rerunning later stages.
ENABLE_PREPROCESS_CACHE = True

# --- Runtime speed controls ---
EXPLANATION_MAX_SAMPLES          = 12000
EXPLANATION_PRIORITY_THRESHOLD   = 0.70
EXPLANATION_RANDOM_SAMPLES       = 1000
PLOT_MAX_POINTS                  = 100000
EVAL_MAX_SAMPLES                = 200000
RF_BASELINE_MAX_TRAIN_SAMPLES   = 300000
AOPC_MAX_SAMPLES                = 120000

# Stage-6 speed controls
RISK_MC_PASSES                 = 10
RISK_UNCERTAINTY_MAX_SAMPLES   = 120000
RISK_UNCERTAINTY_PRIORITY_THRESHOLD = 0.70

# ─── Ensemble ──────────────────────────────────────────────────────────────
XGB_WEIGHT      = 0.60
LSTM_WEIGHT     = 0.40
FRAUD_THRESHOLD = 0.50          # probability cut-off for fraud label

# ─── Risk / Uncertainty ────────────────────────────────────────────────────
MC_PASSES               = 10
UNCERTAINTY_HIGH_THRESH = 0.20
UNCERTAINTY_MED_THRESH  = 0.10
AMOUNT_HIGH_PERCENTILE  = 99

# ─── Prototype Store ──────────────────────────────────────────────────────
N_PROTOTYPES    = 5             # top-k similar prototypes to retrieve
EMBED_DIM       = LSTM_HIDDEN * 2   # BiLSTM -> concatenated fwd+bwd

# ─── Adaptive Learning ────────────────────────────────────────────────────
ADAPT_BUFFER_SIZE   = 500
ADAPT_RETRAIN_RATIO = 0.10      # fraction of old data mixed in

# ─── Evaluation ───────────────────────────────────────────────────────────
EVAL_METRICS    = ["precision", "recall", "f1", "roc_auc", "avg_precision"]
BASELINE_MODELS = ["xgb_only", "rf_shap"]

# ─── Plotting ─────────────────────────────────────────────────────────────
PLOT_DPI    = 150
PLOT_FORMAT = "png"
PALETTE     = {
    "fraud":    "#E74C3C",
    "legit":    "#2ECC71",
    "primary":  "#2C3E50",
    "accent":   "#3498DB",
    "warning":  "#F39C12",
    "muted":    "#95A5A6",
}