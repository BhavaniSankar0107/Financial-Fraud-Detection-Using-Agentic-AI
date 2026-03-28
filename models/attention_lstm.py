"""
models/attention_lstm.py
Bidirectional LSTM with soft-attention mechanism and MC Dropout.
Supports sequence-level fraud classification and uncertainty estimation.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, SubsetRandomSampler
import matplotlib.pyplot as plt
import seaborn as sns
from config import (SEQ_LEN, LSTM_HIDDEN, LSTM_LAYERS, ATTENTION_DIM,
                    DROPOUT_RATE, LSTM_EPOCHS, LSTM_BATCH, LSTM_LR,
                    MODEL_DIR, PLOTS_DIR, PALETTE, PLOT_DPI, MC_PASSES,
                    EMBED_DIM, LSTM_MAX_TRAIN_SEQS_PER_EPOCH,
                    LSTM_MAX_VAL_SEQS_PER_EPOCH, LSTM_RESUME_TRAINING,
                    LSTM_CHECKPOINT_PATH, LSTM_HISTORY_PATH)

sns.set_theme(style="whitegrid")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _save(fig, name):
    path = os.path.join(PLOTS_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  [plot] saved -> {path}")


# ─── Architecture ────────────────────────────────────────────────────────

class SoftAttention(nn.Module):
    """Additive attention over LSTM hidden states."""
    def __init__(self, hidden_dim: int, attn_dim: int):
        super().__init__()
        self.W = nn.Linear(hidden_dim * 2, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, hidden_states):
        # hidden_states: (batch, seq_len, hidden*2)
        energy  = torch.tanh(self.W(hidden_states))         # (B, T, A)
        scores  = self.v(energy).squeeze(-1)                # (B, T)
        weights = F.softmax(scores, dim=1)                  # (B, T)
        context = (weights.unsqueeze(-1) * hidden_states).sum(dim=1)  # (B, H*2)
        return context, weights


class AttentionBiLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden: int = LSTM_HIDDEN,
                 n_layers: int = LSTM_LAYERS, attn_dim: int = ATTENTION_DIM,
                 dropout: float = DROPOUT_RATE):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_dim, hidden, num_layers=n_layers,
            batch_first=True, bidirectional=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.attention  = SoftAttention(hidden, attn_dim)
        self.drop       = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        lstm_out, _       = self.bilstm(x)                  # (B, T, H*2)
        lstm_out          = self.drop(lstm_out)
        context, attn_wts = self.attention(lstm_out)         # (B, H*2), (B, T)
        logit             = self.classifier(context)         # (B, 1)
        return logit.squeeze(-1), attn_wts, context          # context = embedding


# ─── Dataset builder ─────────────────────────────────────────────────────

def build_sequences(X: np.ndarray, y: np.ndarray,
                    seq_len: int = SEQ_LEN):
    """Slide a window over sorted transactions to create sequences."""
    n = X.shape[0]
    if n < seq_len:
        raise ValueError(f"Not enough samples ({n}) for seq_len={seq_len}")

    seqs, labels = [], []
    for i in range(n - seq_len + 1):
        seqs.append(X[i: i + seq_len])
        labels.append(y[i + seq_len - 1])   # label is last step's label

    Xs = np.array(seqs, dtype=np.float32)    # (N, T, F)
    ys = np.array(labels, dtype=np.float32)  # (N,)
    return Xs, ys


# ─── Training ────────────────────────────────────────────────────────────

def train_lstm(X_train: np.ndarray, y_train: np.ndarray,
               X_val: np.ndarray, y_val: np.ndarray,
               plot: bool = True) -> AttentionBiLSTM:
    print("\n" + "=" * 60)
    print("BiLSTM + ATTENTION — TRAINING")
    print("=" * 60)
    print(f"  Device: {DEVICE}")

    Xs_tr, ys_tr = build_sequences(X_train, y_train)
    Xs_vl, ys_vl = build_sequences(X_val, y_val)
    input_dim = Xs_tr.shape[2]
    print(f"  Train seqs: {Xs_tr.shape} | Val seqs: {Xs_vl.shape}")
    print(f"  Input dim : {input_dim}")

    train_ds = TensorDataset(torch.from_numpy(Xs_tr), torch.from_numpy(ys_tr))
    val_ds   = TensorDataset(torch.from_numpy(Xs_vl), torch.from_numpy(ys_vl))

    model = AttentionBiLSTM(input_dim).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Params: {n_params:,}")

    pos_weight = torch.tensor([(ys_tr == 0).sum() / max((ys_tr == 1).sum(), 1)],
                               dtype=torch.float32).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LSTM_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )


    history = {"train_loss": [], "val_loss": [], "val_auc": [],
               "train_acc": [], "val_acc": [], "lr": []}

    best_val_loss = float("inf")
    best_state    = None
    start_epoch = 1

    n_train = len(train_ds)
    n_val = len(val_ds)
    train_samples = min(LSTM_MAX_TRAIN_SEQS_PER_EPOCH, n_train) if LSTM_MAX_TRAIN_SEQS_PER_EPOCH > 0 else n_train
    val_samples = min(LSTM_MAX_VAL_SEQS_PER_EPOCH, n_val) if LSTM_MAX_VAL_SEQS_PER_EPOCH > 0 else n_val
    rng = np.random.default_rng(seed=42)
    print(f"  Epoch sample cap: train={train_samples:,}/{n_train:,} val={val_samples:,}/{n_val:,}")

    if LSTM_RESUME_TRAINING and os.path.exists(LSTM_CHECKPOINT_PATH):
        ckpt = torch.load(LSTM_CHECKPOINT_PATH, map_location=DEVICE)
        if (
            ckpt.get("input_dim") == input_dim
            and ckpt.get("train_seqs") == n_train
            and ckpt.get("val_seqs") == n_val
        ):
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            history = ckpt.get("history", history)
            best_val_loss = ckpt.get("best_val_loss", best_val_loss)
            best_state = ckpt.get("best_state")
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            print(f"  Resuming from checkpoint epoch {start_epoch - 1}: {LSTM_CHECKPOINT_PATH}")
        else:
            print("  [warn] Existing LSTM checkpoint doesn't match current data; starting fresh.")

    for epoch in range(start_epoch, LSTM_EPOCHS + 1):
        train_idx = rng.choice(n_train, size=train_samples, replace=False) if train_samples < n_train else np.arange(n_train)
        val_idx = rng.choice(n_val, size=val_samples, replace=False) if val_samples < n_val else np.arange(n_val)
        train_dl = DataLoader(
            train_ds,
            batch_size=LSTM_BATCH,
            sampler=SubsetRandomSampler(train_idx.tolist()),
            num_workers=0,
        )
        val_dl = DataLoader(
            val_ds,
            batch_size=LSTM_BATCH,
            sampler=SubsetRandomSampler(val_idx.tolist()),
            num_workers=0,
        )
        # ── Train ──────────────────────────────────────────────
        model.train()
        t_loss, t_correct, t_total = 0.0, 0, 0
        for xb, yb in train_dl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            logits, _, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss   += loss.item() * len(yb)
            t_correct += ((logits.sigmoid() >= 0.5) == yb.bool()).sum().item()
            t_total   += len(yb)

        # ── Validate ───────────────────────────────────────────
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        all_proba, all_labels = [], []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                logits, _, _ = model(xb)
                loss = criterion(logits, yb)
                v_loss   += loss.item() * len(yb)
                proba     = logits.sigmoid()
                v_correct += ((proba >= 0.5) == yb.bool()).sum().item()
                v_total   += len(yb)
                all_proba.extend(proba.cpu().numpy())
                all_labels.extend(yb.cpu().numpy())

        from sklearn.metrics import roc_auc_score
        val_auc = roc_auc_score(all_labels, all_proba)

        tr_l = t_loss / t_total
        vl_l = v_loss / v_total
        tr_a = t_correct / t_total * 100
        vl_a = v_correct / v_total * 100
        lr_now = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(tr_l)
        history["val_loss"].append(vl_l)
        history["val_auc"].append(val_auc)
        history["train_acc"].append(tr_a)
        history["val_acc"].append(vl_a)
        history["lr"].append(lr_now)

        scheduler.step(vl_l)

        if vl_l < best_val_loss:
            best_val_loss = vl_l
            best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        torch.save(
            {
                "epoch": epoch,
                "input_dim": input_dim,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "history": history,
                "best_val_loss": best_val_loss,
                "best_state": best_state,
                "train_seqs": n_train,
                "val_seqs": n_val,
            },
            LSTM_CHECKPOINT_PATH,
        )

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Ep {epoch:3d}/{LSTM_EPOCHS} | "
                  f"TR loss={tr_l:.4f} acc={tr_a:.2f}% | "
                  f"VL loss={vl_l:.4f} acc={vl_a:.2f}% AUC={val_auc:.4f} | "
                  f"LR={lr_now:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    _save_model(model, input_dim)
    with open(LSTM_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f)

    if plot:
        _plot_training_history(history)
        _plot_attention_weights_sample(model, Xs_vl[:1])

    return model


# ─── Inference helpers ────────────────────────────────────────────────────

def predict_proba(model: AttentionBiLSTM,
                  X: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Returns probability for each sequence sample."""
    model.eval()
    Xs, _ = build_sequences(X, np.zeros(len(X)))
    ds  = TensorDataset(torch.from_numpy(Xs))
    dl  = DataLoader(ds, batch_size=512, shuffle=False)
    probs = []
    with torch.no_grad():
        for (xb,) in dl:
            logits, _, _ = model(xb.to(DEVICE))
            probs.extend(logits.sigmoid().cpu().numpy())
    return np.array(probs)


def get_embeddings(model: AttentionBiLSTM,
                   X: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Extract LSTM context vectors (embeddings) for each sequence."""
    model.eval()
    Xs, _ = build_sequences(X, np.zeros(len(X)))
    ds = TensorDataset(torch.from_numpy(Xs))
    dl = DataLoader(ds, batch_size=512, shuffle=False)
    embeds = []
    with torch.no_grad():
        for (xb,) in dl:
            _, _, ctx = model(xb.to(DEVICE))
            embeds.extend(ctx.cpu().numpy())
    return np.array(embeds)


def mc_dropout_predict(model: AttentionBiLSTM,
                       X: np.ndarray, n_passes: int = MC_PASSES,
                       seq_len: int = SEQ_LEN):
    """Monte Carlo Dropout in mini-batches to avoid OOM on large test sets.

    Accepts either raw feature rows with shape ``(N, F)`` or prebuilt
    sequences with shape ``(N, T, F)``.
    """
    model.train()  # keep dropout active

    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()
    X = np.asarray(X, dtype=np.float32)

    if X.ndim == 2:
        Xs, _ = build_sequences(X, np.zeros(len(X)), seq_len=seq_len)
    elif X.ndim == 3:
        Xs = X
    else:
        raise ValueError(
            f"mc_dropout_predict expects 2D rows or 3D sequences, got shape {X.shape}"
        )

    ds = TensorDataset(torch.from_numpy(Xs))
    dl = DataLoader(ds, batch_size=512, shuffle=False)

    n = len(ds)
    mean_prob = np.zeros(n, dtype=np.float64)
    m2 = np.zeros(n, dtype=np.float64)

    with torch.no_grad():
        for p in range(1, n_passes + 1):
            offset = 0
            for (xb,) in dl:
                logits, _, _ = model(xb.to(DEVICE))
                probs = logits.sigmoid().cpu().numpy().astype(np.float64)
                b = len(probs)

                delta = probs - mean_prob[offset: offset + b]
                mean_prob[offset: offset + b] += delta / p
                delta2 = probs - mean_prob[offset: offset + b]
                m2[offset: offset + b] += delta * delta2
                offset += b

    var = m2 / max(n_passes, 1)
    std_prob = np.sqrt(np.maximum(var, 0.0))
    model.eval()
    return mean_prob.astype(np.float32), std_prob.astype(np.float32)


def get_attention_weights(model: AttentionBiLSTM,
                          X: np.ndarray, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Returns attention weights for each sequence."""
    model.eval()
    Xs, _ = build_sequences(X, np.zeros(len(X)))
    ds = TensorDataset(torch.from_numpy(Xs))
    dl = DataLoader(ds, batch_size=512, shuffle=False)
    weights = []
    with torch.no_grad():
        for (xb,) in dl:
            _, attn, _ = model(xb.to(DEVICE))
            weights.extend(attn.cpu().numpy())
    return np.array(weights)  # (N, seq_len)


# ─── Plots ───────────────────────────────────────────────────────────────

def _plot_training_history(history):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("BiLSTM + Attention — Training History", fontsize=14, fontweight="bold")
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0, 0].plot(epochs, history["train_loss"], label="Train", color=PALETTE["accent"], lw=2)
    axes[0, 0].plot(epochs, history["val_loss"],   label="Val",   color=PALETTE["fraud"],  lw=2)
    axes[0, 0].set_title("Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()

    axes[0, 1].plot(epochs, history["train_acc"], label="Train", color=PALETTE["accent"], lw=2)
    axes[0, 1].plot(epochs, history["val_acc"],   label="Val",   color=PALETTE["fraud"],  lw=2)
    axes[0, 1].set_title("Accuracy (%)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend()

    axes[1, 0].plot(epochs, history["val_auc"], color=PALETTE["primary"], lw=2)
    axes[1, 0].set_title("Validation AUC-ROC")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("AUC")

    axes[1, 1].semilogy(epochs, history["lr"], color=PALETTE["warning"], lw=2)
    axes[1, 1].set_title("Learning Rate Schedule")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("LR (log scale)")

    fig.tight_layout()
    _save(fig, "26_lstm_training_history")


def _plot_attention_weights_sample(model, X_sample):
    """Visualise attention weights for one sample sequence."""
    model.eval()
    Xt = torch.from_numpy(X_sample.astype(np.float32)).to(DEVICE)
    with torch.no_grad():
        _, attn, _ = model(Xt)
    attn_np = attn.cpu().numpy()[0]  # (seq_len,)

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.bar(range(len(attn_np)), attn_np, color=PALETTE["fraud"], edgecolor="white")
    ax.set_title("Attention Weights — Sample Sequence", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time Step in Sequence")
    ax.set_ylabel("Attention Weight")
    fig.tight_layout()
    _save(fig, "27_attention_sample")


# ─── Persistence ─────────────────────────────────────────────────────────

def _save_model(model, input_dim):
    path = os.path.join(MODEL_DIR, "attention_lstm.pt")
    torch.save({"state_dict": model.state_dict(), "input_dim": input_dim}, path)
    print(f"  LSTM saved -> {path}")


def load_lstm(input_dim: int) -> AttentionBiLSTM:
    path = os.path.join(MODEL_DIR, "attention_lstm.pt")
    ckpt = torch.load(path, map_location=DEVICE)
    model = AttentionBiLSTM(ckpt["input_dim"]).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
