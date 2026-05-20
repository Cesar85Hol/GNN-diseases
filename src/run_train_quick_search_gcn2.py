#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import json
import math
import time
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
from itertools import product

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score

from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm
# === YOUR PROJECT IMPORTS ===
# dataset lazy loader
from graph_csv_lazy_list import LazyGraphList

# graph builder (you already use it)
from utils_multiclass import create_Graph_from_Lioness_with_expr

# your multiclass GCN classifier
# (in your project this may live in GNN_classificators.py or train_graph_classification_server_multiclass.py)
from train_graph_classification_server_multiclass import GCNGraphClassifier,get_device
from GNN_classificators import GCN2GraphClassifier

# -----------------------------
# Config
# -----------------------------
@dataclass
class SearchConfig:
    data_dir: str
    labels_json: str
    expr_path: str

    out_dir: str = "hparam_search_out_know-like"
    seed: int = 42

    # speed controls
    val_frac: float = 0.2
    max_trials: int = 24
    stage1_epochs: int = 8
    stage2_epochs: int = 20
    stage3_epochs: int = 40
    topk_stage1: int = 8
    topk_stage2: int = 3

    batch_size: int = 1
    accum_steps: int = 4
    num_workers: int = 2
    pin_memory: bool = True
    early_stop: int = 8  # patience on val_bal_acc

    device: str = "auto"  # "auto" | "cuda" | "cpu"

    # graph params (you can grid them too if you want)
    force_threshold: float = 0.0
    global_mean: float = 0.23308519403035835 #0.3174052765717145 #0.5582687
    global_std: float = 1.585186969087668 #1.8999332371970157 #2.651311


# -----------------------------
# Losses / weights
# -----------------------------
def compute_class_weights(y: np.ndarray, mode: str, beta: float = 0.999, eps: float = 1e-8) -> np.ndarray:
    """
    Returns weights per class, shape [C].
    modes:
      - none
      - inverse
      - balanced      (your formula: total/(C*count))
      - effective_num (Cui et al.)
    """
    classes, counts = np.unique(y, return_counts=True)
    C = int(classes.max()) + 1
    cnt = np.zeros(C, dtype=np.float64)
    cnt[classes] = counts
    total = float(cnt.sum())

    if mode == "none":
        w = np.ones(C, dtype=np.float64)

    elif mode == "inverse":
        w = np.array([1.0 / max(cnt[c], 1.0) for c in range(C)], dtype=np.float64)
        w = w / (w.mean() + eps)

    elif mode == "balanced":
        w = total / (C * cnt + eps)
        w = w / (w.mean() + eps)

    elif mode == "effective_num":
        w = np.zeros(C, dtype=np.float64)
        for c in range(C):
            n = cnt[c]
            w[c] = 0.0 if n <= 0 else (1.0 - beta) / (1.0 - (beta ** n))
        w = w / (w.mean() + eps)

    else:
        raise ValueError(f"Unknown class_weight_mode: {mode}")

    return w.astype(np.float32)


class FocalLoss(nn.Module):
    """Multiclass focal loss on logits."""
    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets: [B] long
        logp = F.log_softmax(logits, dim=1)
        p = torch.exp(logp)
        # pick p_t
        pt = p.gather(1, targets.view(-1, 1)).squeeze(1)
        logpt = logp.gather(1, targets.view(-1, 1)).squeeze(1)

        focal = (1.0 - pt) ** self.gamma
        loss = -focal * logpt

        if self.weight is not None:
            w = self.weight.gather(0, targets)
            loss = loss * w

        return loss.mean()


# -----------------------------
# Edge transforms (optional)
# -----------------------------
def transform_edge_weight(data, mode: str):
    """
    Decide how to pass edge_weight from your stored edge_attr/edge_weight.
    Works at batch time (cheap).
    modes:
      - "none": don't use edge_weight
      - "abs": edge_weight = abs(edge_weight)
      - "clip0_5": edge_weight = clamp(edge_weight, 0, 5)
      - "signed_shift": edge_weight = edge_weight - min(edge_weight)  (>=0)
    """
    ew = None
    if hasattr(data, "edge_weight") and data.edge_weight is not None:
        ew = data.edge_weight
    elif hasattr(data, "edge_attr") and data.edge_attr is not None:
        # common: edge_attr is [E,1]
        ea = data.edge_attr
        ew = ea[:, 0] if ea.dim() == 2 else ea

    if ew is None or mode == "none":
        return None

    if mode == "abs":
        return ew.abs()

    if mode == "clip0_5":
        return ew.clamp(min=0.0, max=5.0)

    if mode == "signed_shift":
        m = ew.min()
        return ew - m

    raise ValueError(f"Unknown edge_weight_mode: {mode}")


# -----------------------------
# Dataset builder (Lazy)
# -----------------------------
def load_labels(path: str) -> Dict[str, int]:
    with open(path, "r") as f:
        return json.load(f)


def build_lazy_dataset(cfg: SearchConfig):
    import pandas as pd

    expr_df = pd.read_csv(cfg.expr_path, sep="\t", index_col=0)
    expr_df.index = expr_df.index.astype(str)

    labels = load_labels(cfg.labels_json)
    print(f"Labels loaded from file: {len(labels)}")

    files = sorted(Path(cfg.data_dir).glob("*_lioness.parquet"))
    # filter the files to keep only those with labels
    files = [p for p in files if p.stem.split("_")[0] in labels]
    print(f"Files with labels: {len(files)}")
    
    # Create graph fn with your known params
    def my_create_graph_fn(df, case_id: str):
        return create_Graph_from_Lioness_with_expr(
            df=df,
            case_id=case_id,
            expr_df=expr_df,
            force_threshold=cfg.force_threshold,
            global_mean=cfg.global_mean,
            global_std=cfg.global_std,
        )

    ds = LazyGraphList(files=files, labels=labels, create_graph_fn=my_create_graph_fn)
    return ds


def extract_y_all_fast(dataset: LazyGraphList) -> np.ndarray:
    files = getattr(dataset, "files", None)
    labels = getattr(dataset, "labels", None) or getattr(dataset, "labels_map", None)
    
    if files is None or labels is None:
        # fallback (slow)
        return np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)

    # IMPORTANT: match how you build case_id
    case_ids = [p.stem.split("_")[0] for p in files]
    y = np.array([int(labels[c]) for c in case_ids], dtype=int)
    return y

from torch.utils.data import Dataset

class IndexedDataset(Dataset):
    """Wrap a lazy dataset + a list of indices, without materializing items."""
    def __init__(self, base_ds, indices):
        self.base_ds = base_ds
        self.indices = list(map(int, indices))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        return self.base_ds[self.indices[i]]
# -----------------------------
# Train / Eval for one config
# -----------------------------
@torch.no_grad()
def evaluate(model, loader, device) -> Tuple[float, float]:
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        batch = batch.to(device)
        # ensure batch vector exists
        if not hasattr(batch, "batch") or batch.batch is None:
            batch.batch = torch.zeros(batch.num_nodes, dtype=torch.long, device=device)

        logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=getattr(batch, "edge_weight", None))
        pred = logits.argmax(dim=1).detach().cpu().numpy()
        y = batch.y.detach().cpu().numpy()
        y_true.extend(list(y))
        y_pred.extend(list(pred))

    bal = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return bal, macro_f1


def train_one_old( #working with seqlike
    dataset: LazyGraphList,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    trial_cfg: Dict[str, Any],
    base: SearchConfig,
) -> Dict[str, Any]:
    device = get_device() if base.device == "auto" else torch.device(base.device)

    # Build loaders using indices (avoid materializing all graphs)
    train_subset = [dataset[int(i)] for i in train_ids]
    val_subset = [dataset[int(i)] for i in val_ids]

    train_loader = DataLoader(
        train_subset,
        batch_size=base.batch_size,
        shuffle=True,
        num_workers=base.num_workers,
        pin_memory=base.pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=base.batch_size,
        shuffle=False,
        num_workers=base.num_workers,
        pin_memory=base.pin_memory,
    )

    # Model
    in_channels = int(train_subset[0].x.size(1))
    out_channels = int(max(int(d.y.item()) for d in train_subset)) + 1
    model = GCN2GraphClassifier(
        in_channels=in_channels,
        hidden_channels=trial_cfg["hidden_dim"],
        out_channels=out_channels,
        dropout=trial_cfg["dropout"],
    ).to(device)

    # Class weights on TRAIN
    y_train = np.array([int(d.y.item()) for d in train_subset], dtype=int)
    w_np = compute_class_weights(y_train, mode=trial_cfg["class_weight_mode"], beta=trial_cfg["effective_beta"])
    w = torch.tensor(w_np, dtype=torch.float32, device=device)

    # Loss
    if trial_cfg["loss_name"] == "ce":
        loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=float(trial_cfg["label_smoothing"]))
    elif trial_cfg["loss_name"] == "focal":
        loss_fn = FocalLoss(weight=w, gamma=float(trial_cfg["focal_gamma"]))
    else:
        raise ValueError(trial_cfg["loss_name"])

    # Optimizer
    opt_name = trial_cfg["optimizer"]
    if opt_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=trial_cfg["lr"], weight_decay=trial_cfg["weight_decay"])
    elif opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=trial_cfg["lr"], weight_decay=trial_cfg["weight_decay"])
    else:
        raise ValueError(opt_name)

    best_bal = -1.0
    best_f1 = -1.0
    best_epoch = -1
    patience = 0
    best_state = None

    t0 = time.time()

    # tqdm per-epoch
    pbar = tqdm(range(1, trial_cfg["epochs"] + 1), desc="epochs", leave=False)
    for epoch in pbar:
        model.train()
        opt.zero_grad(set_to_none=True)

        losses = []
        # tqdm batch loop (optional: keep it light, leave=False)
        for step, batch in enumerate(train_loader, 1):
            batch = batch.to(device)

            # Decide edge_weight at runtime (optional)
            ew_mode = trial_cfg["edge_weight_mode"]
            ew = transform_edge_weight(batch, ew_mode)
            batch.edge_weight = ew

            if not hasattr(batch, "batch") or batch.batch is None:
                batch.batch = torch.zeros(batch.num_nodes, dtype=torch.long, device=device)

            logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight)
            loss = loss_fn(logits, batch.y.view(-1))
            loss.backward()

            if trial_cfg["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(trial_cfg["grad_clip"]))

            if step % base.accum_steps == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)

            losses.append(float(loss.item()))

        # leftover step
        if len(train_loader) % base.accum_steps != 0:
            opt.step()
            opt.zero_grad(set_to_none=True)

        train_loss = float(np.mean(losses)) if losses else float("nan")

        # Validation
        val_bal, val_f1 = evaluate(model, val_loader, device)

        # Update tqdm postfix
        pbar.set_postfix({
            "loss": f"{train_loss:.4f}",
            "val_bal": f"{val_bal:.4f}",
            "val_f1": f"{val_f1:.4f}",
            "pat": f"{patience}/{base.early_stop}",
        })

        # Print occasionally (or every epoch) via tqdm.write
        tqdm.write(
            f"  [epoch {epoch:03d}/{trial_cfg['epochs']:03d}] "
            f"loss={train_loss:.4f} | val_bal={val_bal:.4f} | val_f1={val_f1:.4f}"
        )

        # Early stop
        improved = val_bal > best_bal
        if improved:
            best_bal = val_bal
            best_f1 = val_f1
            best_epoch = epoch
            patience = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= base.early_stop:
                tqdm.write(f"  Early stopping at epoch {epoch} (best_epoch={best_epoch}, best_val_bal={best_bal:.4f})")
                break

    dt = time.time() - t0

    # (Optional) restore best state
    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "trial_cfg": trial_cfg,
        "best_val_bal": float(best_bal),
        "best_val_macro_f1": float(best_f1),
        "best_epoch": int(best_epoch),
        "train_time_sec": float(dt),
    }


def train_one( #working with know-like
    dataset: LazyGraphList,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    y_all: np.ndarray,                 # <-- NEW
    n_classes: int,                    # <-- NEW
    trial_cfg: Dict[str, Any],
    base: SearchConfig,
) -> Dict[str, Any]:
    device = get_device() if base.device == "auto" else torch.device(base.device)

    # ✅ Truly lazy: do NOT build lists of Data
    train_ds = IndexedDataset(dataset, train_ids)
    val_ds   = IndexedDataset(dataset, val_ids)
   # (optional but recommended) reduce prefetch spikes for huge graphs
    loader_kwargs = dict(
        batch_size=base.batch_size,
        num_workers=base.num_workers,
        pin_memory=base.pin_memory,
        persistent_workers=False,
        prefetch_factor=1 if base.num_workers and base.num_workers > 0 else None,
    )
    # remove None keys (DataLoader doesn't like prefetch_factor=None)
    loader_kwargs = {k: v for k, v in loader_kwargs.items() if v is not None}
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader   = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    
    # ✅ infer in_channels by loading only ONE graph (not all)
    first = dataset[int(train_ids[0])]
    in_channels = int(first.x.size(1))
    out_channels = int(n_classes)
    
    model = GCN2GraphClassifier(
        in_channels=in_channels,
        hidden_channels=trial_cfg["hidden_dim"],
        out_channels=out_channels,
        dropout=trial_cfg["dropout"],
    ).to(device)

    # Class weights on TRAIN
    y_train = y_all[np.array(train_ids, dtype=int)]
    w_np = compute_class_weights(y_train, mode=trial_cfg["class_weight_mode"], beta=trial_cfg["effective_beta"])
    w = torch.tensor(w_np, dtype=torch.float32, device=device)

    # Loss
    if trial_cfg["loss_name"] == "ce":
        loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=float(trial_cfg["label_smoothing"]))
    elif trial_cfg["loss_name"] == "focal":
        loss_fn = FocalLoss(weight=w, gamma=float(trial_cfg["focal_gamma"]))
    else:
        raise ValueError(trial_cfg["loss_name"])

    # Optimizer
    opt_name = trial_cfg["optimizer"]
    if opt_name == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=trial_cfg["lr"], weight_decay=trial_cfg["weight_decay"])
    elif opt_name == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=trial_cfg["lr"], weight_decay=trial_cfg["weight_decay"])
    else:
        raise ValueError(opt_name)

    best_bal = -1.0
    best_f1 = -1.0
    best_epoch = -1
    patience = 0
    best_state = None

    t0 = time.time()

    # tqdm per-epoch
    pbar = tqdm(range(1, trial_cfg["epochs"] + 1), desc="epochs", leave=False)
    for epoch in pbar:
        model.train()
        opt.zero_grad(set_to_none=True)

        losses = []
        # tqdm batch loop (optional: keep it light, leave=False)
        for step, batch in enumerate(train_loader, 1):
            batch = batch.to(device)

            # Decide edge_weight at runtime (optional)
            ew_mode = trial_cfg["edge_weight_mode"]
            ew = transform_edge_weight(batch, ew_mode)
            batch.edge_weight = ew

            if not hasattr(batch, "batch") or batch.batch is None:
                batch.batch = torch.zeros(batch.num_nodes, dtype=torch.long, device=device)

            logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight)
            loss = loss_fn(logits, batch.y.view(-1))
            loss.backward()

            if trial_cfg["grad_clip"] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(trial_cfg["grad_clip"]))

            if step % base.accum_steps == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)

            losses.append(float(loss.item()))

        # leftover step
        if len(train_loader) % base.accum_steps != 0:
            opt.step()
            opt.zero_grad(set_to_none=True)

        train_loss = float(np.mean(losses)) if losses else float("nan")

        # Validation
        val_bal, val_f1 = evaluate(model, val_loader, device)

        # Update tqdm postfix
        pbar.set_postfix({
            "loss": f"{train_loss:.4f}",
            "val_bal": f"{val_bal:.4f}",
            "val_f1": f"{val_f1:.4f}",
            "pat": f"{patience}/{base.early_stop}",
        })

        # Print occasionally (or every epoch) via tqdm.write
        tqdm.write(
            f"  [epoch {epoch:03d}/{trial_cfg['epochs']:03d}] "
            f"loss={train_loss:.4f} | val_bal={val_bal:.4f} | val_f1={val_f1:.4f}"
        )

        # Early stop
        improved = val_bal > best_bal
        if improved:
            best_bal = val_bal
            best_f1 = val_f1
            best_epoch = epoch
            patience = 0
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= base.early_stop:
                tqdm.write(f"  Early stopping at epoch {epoch} (best_epoch={best_epoch}, best_val_bal={best_bal:.4f})")
                break

    dt = time.time() - t0

    # (Optional) restore best state
    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "trial_cfg": trial_cfg,
        "best_val_bal": float(best_bal),
        "best_val_macro_f1": float(best_f1),
        "best_epoch": int(best_epoch),
        "train_time_sec": float(dt),
    }

# -----------------------------
# Search space
# -----------------------------
def sample_trial(rng: random.Random, epochs: int) -> Dict[str, Any]:
    return {
        "epochs": epochs,

        # architecture
        "hidden_dim": rng.choice([64]),#, 64, 32]),
        "dropout": rng.choice([0.2]),#, 0.4, 0.6]),

        # optimization
        "lr": rng.choice([5e-4]),#, 2e-4]),
        "weight_decay": rng.choice([0.0, 5e-4]),#, 1e-3]),
        "optimizer": rng.choice(["adamw"]),#, "adam"]),

        # imbalance strategy
        "class_weight_mode": rng.choice(["balanced", "inverse"]),#, "effective_num", "none"]),
        "effective_beta": rng.choice([0.999, 0.99]),

        # loss family
        "loss_name": rng.choice(["focal"]),#, "ce"]),
        "label_smoothing": rng.choice([0.05]),#, 0.0]),
        "focal_gamma": rng.choice([1.0, 2.0]),

        # gradients / edge usage
        "grad_clip": rng.choice([0.0, 2.0]),#,([0.0, 1.0, 2.0]),
        "edge_weight_mode": rng.choice(["clip0_5"]),#, "abs", "none", "signed_shift"]),
    }

def trial_to_key(trial_cfg: Dict[str, Any]) -> str:
    """
    Convert trial config to a deterministic string key.
    Ensures same configs produce identical keys.
    """
    return json.dumps(trial_cfg, sort_keys=True)

def build_grid(epochs: int) -> list[dict]:
    """
    Deterministic grid over hyperparameters.
    Each dict is a trial config.
    """
    grid_spec = {
        "epochs": [epochs],

        # architecture
        "hidden_dim": [128],              # add 64, 32 if you want
        "dropout": [0.2,0.4],                 # add 0.4, 0.6 if you want

        # optimization
        "lr": [5e-4],                     # add 2e-4, 1e-3 if you want
        "weight_decay": [0.0, 5e-4],

        "optimizer": ["adamw"],           # add "adam" if you want

        # imbalance strategy
        "class_weight_mode": ["balanced", "inverse"],
        "effective_beta": [0.999, 0.99],

        # loss family
        "loss_name": ["ce","focal"],           # add "ce" if you want
        "label_smoothing": [0.05],
        "focal_gamma": [1.0, 2.0],

        # gradients / edge usage
        "grad_clip": [0.0, 2.0],
        "edge_weight_mode": ["clip0_5"],  # add "abs", "none", "signed_shift" if you want
    }

    keys = list(grid_spec.keys())
    values = [grid_spec[k] for k in keys]

    trials = []
    for combo in product(*values):
        t = dict(zip(keys, combo))
        trials.append(t)

    return trials


def get_stage_grid(stage_epochs: int, seed: int = 42, shuffle: bool = True) -> list[dict]:
    """
    Build full grid for a given epoch budget.
    Optionally shuffle deterministically (to find good configs early).
    """
    trials = build_grid(stage_epochs)
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(trials)
    return trials


# -----------------------------
# Main
# -----------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--labels_json", required=True)
    ap.add_argument("--expr_path", required=True)
    ap.add_argument("--out_dir", default="hparam_search_out")
    ap.add_argument("--max_trials", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=0)
    args = ap.parse_args()

    cfg = SearchConfig(
        data_dir=args.data_dir,
        labels_json=args.labels_json,
        expr_path=args.expr_path,
        out_dir=args.out_dir,
        max_trials=args.max_trials,
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    os.makedirs(cfg.out_dir, exist_ok=True)
    results_path = Path(cfg.out_dir) / "results.jsonl"

    rng = random.Random(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    # Build dataset once
    dataset = build_lazy_dataset(cfg)
    y_all = extract_y_all_fast(dataset)
    #n_classes = int(np.max(y_all)) + 1
    n_classes = int(np.unique(y_all).max() + 1)
    print("Dataset size:", len(dataset), "n_classes:", n_classes, "label_counts:", dict(zip(*np.unique(y_all, return_counts=True))))

    # Train/val split once (fast) — no CV
    idx = np.arange(len(dataset))
    train_idx, val_idx = train_test_split(
        idx, test_size=cfg.val_frac, stratify=y_all, random_state=cfg.seed
    )

    # ---- Stage 1
    stage1 = []
    # ---- Load previously tested configs (if file exists)
    tested_configs = set()
    grid1 = get_stage_grid(cfg.stage1_epochs, seed=cfg.seed, shuffle=True)
    if cfg.max_trials is not None and cfg.max_trials > 0:
        grid1 = grid1[:cfg.max_trials]

    p1 = tqdm(grid1, desc="Stage 1 grid")
    
    for i, trial in enumerate(p1, 1):
        key = trial_to_key(trial)
        if key in tested_configs:
            tqdm.write(f"[S1 {i}/{len(grid1)}] SKIP already tested")
            continue

        tested_configs.add(key)
        tqdm.write(f"\n[S1 {i}/{len(grid1)}] START cfg={trial}")

        #out = train_one(dataset, train_idx, val_idx, trial, cfg)
        out = train_one(dataset, train_idx, val_idx, y_all, n_classes, trial, cfg)
        stage1.append(out)

        with open(results_path, "a") as f:
            f.write(json.dumps({"stage": 1, **out}) + "\n")

        tqdm.write(f"[S1 {i}/{len(grid1)}] DONE best_val_bal={out['best_val_bal']:.4f} "
                f"best_epoch={out['best_epoch']} time={out['train_time_sec']:.1f}s")

        p1.set_postfix({"best": f"{max(x['best_val_bal'] for x in stage1):.4f}"})
    
    ''' 
    OLD RANDOM TRAIN FOR STAGE 1 , FOR ALL DATA
    #p1 = tqdm(range(cfg.max_trials), desc="Stage 1 trials")
    for t in p1:
        trial = sample_trial(rng, epochs=cfg.stage1_epochs)

        tqdm.write(f"\n[S1 {t+1}/{cfg.max_trials}] START cfg={trial}")
        out = train_one(dataset, train_idx, val_idx, trial, cfg)

        stage1.append(out)
        with open(results_path, "a") as f:
            f.write(json.dumps({"stage": 1, **out}) + "\n")

        tqdm.write(f"[S1 {t+1}/{cfg.max_trials}] DONE best_val_bal={out['best_val_bal']:.4f} "
                f"best_epoch={out['best_epoch']} time={out['train_time_sec']:.1f}s")
        p1.set_postfix({"best": f"{max(x['best_val_bal'] for x in stage1):.4f}"})

    '''
    stage1.sort(key=lambda d: d["best_val_bal"], reverse=True)
    stage2_seeds = stage1[:cfg.topk_stage1]

    # ---- Stage 2
    stage2 = []
    p2 = tqdm(stage2_seeds, desc="Stage 2 refine")
    
    for i, seed_out in enumerate(p2, 1):
        trial = dict(seed_out["trial_cfg"])
        trial["epochs"] = cfg.stage2_epochs

        tqdm.write(f"\n[S2 {i}/{len(stage2_seeds)}] START cfg={trial}")
        #out = train_one(dataset, train_idx, val_idx, trial, cfg)
        out = train_one(dataset, train_idx, val_idx, y_all, n_classes, trial, cfg)


        stage2.append(out)
        with open(results_path, "a") as f:
            f.write(json.dumps({"stage": 2, **out}) + "\n")

        tqdm.write(f"[S2 {i}/{len(stage2_seeds)}] DONE best_val_bal={out['best_val_bal']:.4f} "
                f"best_epoch={out['best_epoch']} time={out['train_time_sec']:.1f}s")
        p2.set_postfix({"best": f"{max(x['best_val_bal'] for x in stage2):.4f}"})


    stage2.sort(key=lambda d: d["best_val_bal"], reverse=True)
    stage3_seeds = stage2[:cfg.topk_stage2]

    # ---- Stage 3
    stage3 = []
    p3 = tqdm(stage3_seeds, desc="Stage 3 final")
    for i, seed_out in enumerate(p3, 1):
        trial = dict(seed_out["trial_cfg"])
        trial["epochs"] = cfg.stage3_epochs

        tqdm.write(f"\n[S3 {i}/{len(stage3_seeds)}] START cfg={trial}")
        #out = train_one(dataset, train_idx, val_idx, trial, cfg)
        out = train_one(dataset, train_idx, val_idx, y_all, n_classes, trial, cfg)

        stage3.append(out)
        with open(results_path, "a") as f:
            f.write(json.dumps({"stage": 3, **out}) + "\n")

        tqdm.write(f"[S3 {i}/{len(stage3_seeds)}] DONE best_val_bal={out['best_val_bal']:.4f} "
                f"best_epoch={out['best_epoch']} time={out['train_time_sec']:.1f}s")
        p3.set_postfix({"best": f"{max(x['best_val_bal'] for x in stage3):.4f}"})
    #stage3_seeds = stage2[:cfg.topk_stage2]

    # ---- Stage 3: final contenders, longest epochs
    stage3 = []
    for i, seed_out in enumerate(stage3_seeds, 1):
        trial = dict(seed_out["trial_cfg"])
        trial["epochs"] = cfg.stage3_epochs
        #out = train_one(dataset, train_idx, val_idx, trial, cfg)
        out = train_one(dataset, train_idx, val_idx, y_all, n_classes, trial, cfg)

        stage3.append(out)
        with open(results_path, "a") as f:
            f.write(json.dumps({"stage": 3, **out}) + "\n")
        print(f"[S3 {i}/{len(stage3_seeds)}] best_val_bal={out['best_val_bal']:.4f} cfg={trial}")

    stage3.sort(key=lambda d: d["best_val_bal"], reverse=True)
    best = stage3[0] if stage3 else stage2[0] if stage2 else stage1[0]

    Path(cfg.out_dir, "best_config.json").write_text(json.dumps(best, indent=2))
    print("\nBEST CONFIG saved to:", Path(cfg.out_dir, "best_config.json"))
    print("Best val_bal:", best["best_val_bal"])
    print("Best cfg:", best["trial_cfg"])


if __name__ == "__main__":
    main()