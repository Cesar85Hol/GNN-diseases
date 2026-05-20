# train_quick_split_lazylist_multiclass.py
from __future__ import annotations

import os
import json
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Sequence
import inspect

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split


@dataclass
class TrainConfig:
    model_name: str
    epochs: int = 30
    lr: float = 5e-4
    weight_decay: float = 5e-4
    accum_steps: int = 1
    val_frac: float = 0.2
    seed: int = 42
    early_stop: int = 8
    optimizer_name: str = "AdamW"
    class_weight_mode: str = "balanced"  # "inverse" | "effective_num" | "none" | "balanced"
    effective_beta: float = 0.999             # used if effective_num
    label_smoothing: float = 0.0              # optional
    grad_clip: float = 1.0                    # 0 to disable
    extra: Optional[Dict[str, Any]] = None


def _to_device_data(data, device):
    return data.to(device)


def forward_model_universal(model, data):
    # Ensure batch exists (single-graph case)
    if not hasattr(data, "batch") or data.batch is None:
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)

    candidates = {}
    if hasattr(data, "edge_attr") and data.edge_attr is not None:
        candidates["edge_attr"] = data.edge_attr
    if hasattr(data, "edge_weight") and data.edge_weight is not None:
        candidates["edge_weight"] = data.edge_weight
    if hasattr(data, "edge_type") and data.edge_type is not None:
        candidates["edge_type"] = data.edge_type

    sig = inspect.signature(model.forward)
    allowed = set(sig.parameters.keys())
    has_var_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    kwargs = candidates if has_var_kwargs else {k: v for k, v in candidates.items() if k in allowed}

    if "edge_attr" in kwargs and kwargs["edge_attr"] is not None:
        ea = kwargs["edge_attr"]
        if ea.dim() == 1:
            kwargs["edge_attr"] = ea.view(-1, 1)

    return model(data.x, data.edge_index, data.batch, **kwargs)


def compute_class_weights(
    y: np.ndarray,
    mode: str,
    beta: float = 0.999,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Returns weights per class (shape [C]).

    Modes:
    - none: all ones
    - inverse: 1 / freq (normalized to mean=1)
    - balanced: total / (C * count_c)   <-- la tua modalità
    - effective_num: (1-beta)/(1-beta^n_c) (Cui et al. 2019)
    """
    classes, counts = np.unique(y, return_counts=True)
    C = int(classes.max()) + 1  # assumes labels 0..C-1

    cnt = np.zeros(C, dtype=np.float64)
    cnt[classes] = counts
    total = cnt.sum()

    if mode == "none":
        w = np.ones(C, dtype=np.float32)

    elif mode == "inverse":
        w = np.zeros(C, dtype=np.float64)
        for c in range(C):
            w[c] = 1.0 / max(cnt[c], 1.0)
        w = w / w.mean()

    elif mode == "balanced":
        # === LA TUA FORMULA ===
        # total / (C * count_c)
        w = total / (C * cnt + eps)
        w = w / w.mean()  # opzionale ma consigliato

    elif mode == "effective_num":
        w = np.zeros(C, dtype=np.float64)
        for c in range(C):
            n = cnt[c]
            if n <= 0:
                w[c] = 0.0
            else:
                w[c] = (1.0 - beta) / (1.0 - (beta ** n))
        w = w / w.mean()

    else:
        raise ValueError(f"Unknown class_weight_mode: {mode}")

    return w.astype(np.float32)


def train_quick_split(
    model: torch.nn.Module,
    dataset: Sequence,
    #labels: Sequence[int],
    device: str,
    config: TrainConfig,
    #loss_fn: torch.nn.Module,
    #optimizer_cls=torch.optim.AdamW,
    log_dir: str = "logs_quick",
    run_name: Optional[str] = None,
    save_best_model: bool = True,
    

) -> Dict[str, Any]:
    """
    Fast train/val split training (no CV) with:
      - class imbalance handling via weighted CE (inverse or effective_num)
      - optional label smoothing
      - gradient clipping
      - epoch logging to CSV + final JSON summary (+ checkpoint)
    """
    os.makedirs(log_dir, exist_ok=True)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    ts = time.strftime("%Y%m%d_%H%M%S")
    if run_name is None:
        run_name = f"{config.model_name}_{ts}"

    csv_path = os.path.join(log_dir, f"{run_name}.csv")
    json_path = os.path.join(log_dir, f"{run_name}.json")
    ckpt_path = os.path.join(log_dir, f"{run_name}.pt")

    # Extract labels from dataset
    labels = np.array([int(d.y.item()) for d in dataset], dtype=int)
    indices = np.arange(len(dataset))

    train_idx, val_idx = train_test_split(
        indices,
        test_size=config.val_frac,
        stratify=labels,
        random_state=config.seed,
    )

    # Compute class weights on TRAIN only (important)
    train_labels = labels[train_idx]
    class_w = compute_class_weights(
        train_labels, mode=config.class_weight_mode, beta=config.effective_beta
    )
    class_w_t = torch.tensor(class_w, dtype=torch.float32, device=device)

    # Loss: weighted CrossEntropy
    loss_fn = nn.CrossEntropyLoss(
        weight=class_w_t,
        label_smoothing=float(config.label_smoothing) if config.label_smoothing else 0.0
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

    # CSV header (include info about imbalance)
    with open(csv_path, "w") as f:
        f.write(
            "epoch,train_loss,val_balanced_acc,val_macro_f1,val_micro_f1,val_weighted_f1,"
            "pred_class0,pred_class1,pred_class2,train_n,val_n\n"
        )

    best_bal = -1.0
    best_epoch = -1
    best_state = None
    patience = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []

        # Shuffle train indices each epoch (important; train_test_split keeps fixed order)
        perm = np.random.permutation(train_idx)

        for i, idx in enumerate(perm):
            data = _to_device_data(dataset[int(idx)], device)
            y = data.y.to(device)
            if y.dim() == 0:
                y = y.view(1)

            logits = forward_model_universal(model, data)
            loss = loss_fn(logits, y)
            loss.backward()

            if config.grad_clip and config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)

            if (i + 1) % config.accum_steps == 0:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            losses.append(float(loss.item()))

        if len(perm) % config.accum_steps != 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_loss = float(np.mean(losses)) if losses else float("nan")

        # Validation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for idx in val_idx:
                data = _to_device_data(dataset[int(idx)], device)
                logits = forward_model_universal(model, data)
                pred = int(logits.argmax(dim=1).item())
                y_true.append(int(data.y.item()))
                y_pred.append(pred)

        val_bal = float(balanced_accuracy_score(y_true, y_pred))
        val_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        val_micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
        val_weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

        # Track prediction collapse (useful debugging)
        pred_counts = np.bincount(np.array(y_pred, dtype=int), minlength=int(class_w.shape[0]))
        pred_counts = pred_counts / max(pred_counts.sum(), 1)

        with open(csv_path, "a") as f:
            # if 3 classes show first 3; if more, still logs first 3 safely
            p0 = float(pred_counts[0]) if len(pred_counts) > 0 else 0.0
            p1 = float(pred_counts[1]) if len(pred_counts) > 1 else 0.0
            p2 = float(pred_counts[2]) if len(pred_counts) > 2 else 0.0
            f.write(
                f"{epoch},{train_loss:.6f},{val_bal:.6f},{val_macro_f1:.6f},"
                f"{val_micro_f1:.6f},{val_weighted_f1:.6f},"
                f"{p0:.4f},{p1:.4f},{p2:.4f},{len(train_idx)},{len(val_idx)}\n"
            )

        print(
            f"[Epoch {epoch:03d}] loss={train_loss:.4f} | val_bal={val_bal:.4f} | "
            f"macro_f1={val_macro_f1:.4f} | pred_frac={pred_counts[:3]}"
        )

        # Early stopping on balanced accuracy
        if val_bal > best_bal:
            best_bal = val_bal
            best_epoch = epoch
            patience = 0
            if save_best_model:
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= config.early_stop:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, best val_bal={best_bal:.4f})")
                break

    # Restore best state
    if save_best_model and best_state is not None:
        model.load_state_dict(best_state)
        torch.save(
            {
                "model_state_dict": best_state,
                "config": asdict(config),
                "best_epoch": best_epoch,
                "best_val_balanced_acc": best_bal,
                "class_weights": class_w.tolist(),
            },
            ckpt_path,
        )

    # Final validation metrics (best model)
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for idx in val_idx:
            data = _to_device_data(dataset[int(idx)], device)
            logits = forward_model_universal(model, data)
            pred = int(logits.argmax(dim=1).item())
            y_true.append(int(data.y.item()))
            y_pred.append(pred)

    final_bal = float(balanced_accuracy_score(y_true, y_pred))
    final_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    final_micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))
    final_weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_true, y_pred).tolist()

    summary = {
        "run_name": run_name,
        "timestamp": ts,
        "config": asdict(config),
        "model_class": model.__class__.__name__,
        "device": device,
        "n_samples_total": int(len(dataset)),
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "train_class_counts": {int(k): int(v) for k, v in zip(*np.unique(train_labels, return_counts=True))},
        "class_weights": class_w.tolist(),
        "best_epoch_by_val_balanced_acc": int(best_epoch),
        "best_val_balanced_acc": float(best_bal),
        "final_val_balanced_acc": float(final_bal),
        "final_val_macro_f1": float(final_macro_f1),
        "final_val_micro_f1": float(final_micro_f1),
        "final_val_weighted_f1": float(final_weighted_f1),
        "confusion_matrix": cm,
        "csv_log": csv_path,
        "best_checkpoint": ckpt_path if (save_best_model and os.path.exists(ckpt_path)) else None,
    }

    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved logs:\n- CSV:  {csv_path}\n- JSON: {json_path}")
    if summary["best_checkpoint"]:
        print(f"- CKPT: {summary['best_checkpoint']}")

    return summary