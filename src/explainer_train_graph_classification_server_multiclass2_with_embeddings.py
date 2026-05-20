#!/usr/bin/env python3
import time, json, random
from pathlib import Path
from typing import Optional, Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import balanced_accuracy_score, f1_score, accuracy_score, precision_score, recall_score

from torch_geometric.loader import DataLoader

from GNN_classificators import GCN2GraphClassifier


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class FocalLoss(nn.Module):
    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logp = F.log_softmax(logits, dim=1)
        p = torch.exp(logp)
        pt = p.gather(1, targets.view(-1, 1)).squeeze(1)
        logpt = logp.gather(1, targets.view(-1, 1)).squeeze(1)
        loss = -((1 - pt) ** self.gamma) * logpt
        if self.weight is not None:
            w = self.weight.gather(0, targets)
            loss = loss * w
        return loss.mean()


def compute_class_weights(y: np.ndarray, mode: str, beta: float = 0.99, eps: float = 1e-8) -> np.ndarray:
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


def get_edge_weight(batch):
    """Support both edge_weight and edge_attr (E,) or (E,1)."""
    ew = getattr(batch, "edge_weight", None)
    if ew is None:
        ea = getattr(batch, "edge_attr", None)
        if ea is not None:
            ew = ea[:, 0] if ea.dim() == 2 else ea
    return ew


def transform_edge_weight(batch, mode: str):
    ew = get_edge_weight(batch)
    if ew is None or mode == "none":
        return None
    if mode == "clip0_5":
        return ew.clamp(min=0.0, max=5.0)
    if mode == "abs":
        return ew.abs()
    if mode == "signed_shift":
        return ew - ew.min()
    raise ValueError(f"Unknown edge_weight_mode: {mode}")


@torch.no_grad()
def eval_loader(model, loader, device, edge_weight_mode: str) -> Tuple[float, float]:
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        batch = batch.to(device, non_blocking=True)
        ew = transform_edge_weight(batch, edge_weight_mode)
        logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=ew)
        pred = logits.argmax(dim=1).detach().cpu().numpy()
        y = batch.y.view(-1).detach().cpu().numpy()
        y_true.append(y)
        y_pred.append(pred)
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    bal = float(balanced_accuracy_score(y_true, y_pred))
    f1m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return bal, f1m


def metrics_full(y_true, y_pred, n_classes: int) -> Dict[str, float]:
    avg = "binary" if n_classes == 2 else "macro"
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def save_fold_artifacts(save_dir: Path, tag: str, fold_id: int, model: nn.Module,
                        model_kwargs: dict, metrics: dict,
                        train_idx, test_idx, files=None):
    save_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = save_dir / f"{tag}_fold{fold_id}_checkpoint.pt"
    meta_path = save_dir / f"{tag}_fold{fold_id}_meta.json"

    torch.save({
        "model_state_dict": model.state_dict(),
        "model_class": model.__class__.__name__,
        "model_kwargs": model_kwargs,
        "fold_id": int(fold_id),
        "metrics": metrics,
        "train_idx": train_idx.tolist(),
        "test_idx": test_idx.tolist(),
    }, ckpt_path)

    meta = {
        "checkpoint": str(ckpt_path),
        "fold_id": int(fold_id),
        "metrics": metrics,
        "model_class": model.__class__.__name__,
        "model_kwargs": model_kwargs,
    }

    if files is not None:
        train_files = [str(files[i]) for i in train_idx]
        test_files  = [str(files[i]) for i in test_idx]
        meta["train_files"] = train_files
        meta["test_files"] = test_files
        meta["train_sample_ids"] = [Path(p).stem.split("_")[0] for p in train_files]
        meta["test_sample_ids"]  = [Path(p).stem.split("_")[0] for p in test_files]

    meta_path.write_text(json.dumps(meta, indent=2))
    return ckpt_path, meta_path

def save_fold_embeddings(save_dir: Path, tag: str, fold_id: int, embeddings_payload: dict):
    save_dir.mkdir(parents=True, exist_ok=True)
    emb_path = save_dir / f"{tag}_fold{fold_id}_embeddings.pt"
    torch.save(embeddings_payload, emb_path)
    return emb_path

def crossval_faithful(
    dataset,
    n_folds=5,
    seed=42,

    # ---- best hyperparams from quick-search ----
    epochs=50,
    hidden_dim=128,
    dropout=0.2,
    lr=5e-4,
    weight_decay=0.0,
    optimizer="adamw",
    class_weight_mode="inverse",
    effective_beta=0.99,
    loss_name="focal",
    label_smoothing=0.05,
    focal_gamma=2.0,
    grad_clip=0.0,
    edge_weight_mode="clip0_5",

    # ---- quick-search training behavior ----
    val_frac=0.2,
    batch_size=1,
    accum_steps=4,
    early_stop=10,

    num_workers=2,
    pin_memory=True,

    # ---- saving for explainers ----
    save_dir="explain_artifacts_multiclass_GCN2",
    tag="GCN2_quicksearch_faithful",
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = get_device()
    print("Device:", device)

    files = getattr(dataset, "files", None)
    labels_map = getattr(dataset, "labels", None) or getattr(dataset, "labels_map", None)

    if files is not None and labels_map is not None:
        y_all = np.array([int(labels_map[p.stem.split("_")[0]]) for p in files], dtype=int)
    else:
        # fallback (slow)
        y_all = np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)

    n_classes = int(np.unique(y_all).max() + 1)

    # infer in_channels from ONE graph
    first = dataset[0]
    in_channels = int(first.x.size(1))

    save_dir = Path(save_dir)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    fold_stats = []
    t0 = time.time()

    for fold_id, (train_idx, test_idx) in enumerate(skf.split(np.zeros_like(y_all), y_all), start=1):
        print(f"\n[FOLD {fold_id}/{n_folds}]")

        # split train fold into train/val (like quick-search)
        tr_idx, va_idx = train_test_split(
            train_idx,
            test_size=val_frac,
            random_state=seed,
            stratify=y_all[train_idx],
        )

        train_subset = torch.utils.data.Subset(dataset, tr_idx)
        val_subset   = torch.utils.data.Subset(dataset, va_idx)
        test_subset  = torch.utils.data.Subset(dataset, test_idx)

        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=pin_memory)
        val_loader   = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, pin_memory=pin_memory)
        test_loader  = DataLoader(test_subset, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, pin_memory=pin_memory)

        # FOR EMBEDDINGS###
        test_sample_ids = None
        if files is not None:
            test_sample_ids = [Path(files[i]).stem.split("_")[0] for i in test_idx]
        #####################
        
        model = GCN2GraphClassifier(
            in_channels=in_channels,
            hidden_channels=hidden_dim,
            out_channels=n_classes,
            dropout=dropout,
        ).to(device)

        # class weights on TRAIN only
        y_train = y_all[tr_idx]
        w_np = compute_class_weights(y_train, mode=class_weight_mode, beta=effective_beta)
        w = torch.tensor(w_np, dtype=torch.float32, device=device)

        if loss_name == "ce":
            loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=float(label_smoothing))
        elif loss_name == "focal":
            loss_fn = FocalLoss(weight=w, gamma=float(focal_gamma))
        else:
            raise ValueError(loss_name)

        if optimizer == "adamw":
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer == "adam":
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        else:
            raise ValueError(optimizer)

        best_val = -1.0
        best_epoch = -1
        best_state = None
        patience = 0

        for epoch in range(1, epochs + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            running_loss = 0.0
            n_batches = 0
            for step, batch in enumerate(train_loader, start=1):
                batch = batch.to(device, non_blocking=True)
                ew = transform_edge_weight(batch, edge_weight_mode)

                logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=ew)
                loss = loss_fn(logits, batch.y.view(-1).long())
                loss.backward()

                if grad_clip and grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip))

                if step % accum_steps == 0:
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                
                running_loss += loss.item()
                n_batches += 1

            # leftover
            if len(train_loader) % accum_steps != 0:
                opt.step()
                opt.zero_grad(set_to_none=True)

            val_bal, val_f1 = eval_loader(model, val_loader, device, edge_weight_mode=edge_weight_mode)
            print(f"  epoch {epoch:02d} | val_bal={val_bal:.4f} val_f1={val_f1:.4f} (best={best_val:.4f})")

            if val_bal > best_val:
                best_val = val_bal
                best_epoch = epoch
                patience = 0
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= early_stop:
                    break
        avg_loss = running_loss / max(n_batches, 1)

        if best_state is not None:
            model.load_state_dict(best_state)

        # final test + collect embeddings
        model.eval()
        y_true, y_pred = [], []

        saved_embeddings = []
        sample_counter = 0

        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device, non_blocking=True)
                ew = transform_edge_weight(batch, edge_weight_mode)
                logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=ew)

                pred = logits.argmax(dim=1).detach().cpu().numpy()
                true = batch.y.view(-1).detach().cpu().numpy()

                y_true.append(true)
                y_pred.append(pred)

                # batch_size=1 is the expected case here
                batch_size_now = int(logits.size(0))

                for j in range(batch_size_now):
                    rec = {
                        "dataset_index": int(test_idx[sample_counter]),
                        "sample_id": test_sample_ids[sample_counter] if test_sample_ids is not None else str(sample_counter),
                        "label": int(true[j]),
                        "pred_class": int(pred[j]),
                        "logits": logits[j].detach().cpu(),
                        "graph_embedding": model.graph_embeddings[j].detach().cpu(),
                    }
                    saved_embeddings.append(rec)
                    sample_counter += 1

        y_true = np.concatenate(y_true)
        y_pred = np.concatenate(y_pred)

        m = metrics_full(y_true, y_pred, n_classes=n_classes)
        m["fold_id"] = fold_id
        m["best_val_bal"] = float(best_val)
        m["best_epoch"] = int(best_epoch)

        fold_stats.append(m)
        print(f"Loss: {avg_loss:.4f}")
        print("  TEST: ", {k: round(v, 4) for k, v in m.items() if k not in ["fold_id"]})

        model_kwargs = {
            "in_channels": in_channels,
            "hidden_channels": hidden_dim,
            "out_channels": n_classes,
            "dropout": dropout,
        }
        #save_fold_artifacts(Path(save_dir), tag, fold_id, model, model_kwargs, m, train_idx, test_idx, files=files)
        ckpt_path, meta_path = save_fold_artifacts(
            Path(save_dir), tag, fold_id, model, model_kwargs, m, train_idx, test_idx, files=files
        )

        embeddings_payload = {
            "checkpoint_path": str(ckpt_path),
            "meta_path": str(meta_path),
            "fold_id": int(fold_id),
            "metrics": m,
            "num_samples_saved": len(saved_embeddings),
            "embeddings": saved_embeddings,
        }

        emb_path = save_fold_embeddings(Path(save_dir), tag, fold_id, embeddings_payload)
        print(f"  Saved embeddings: {emb_path}")
    # AVG
    avg = {}
    for k in ["accuracy", "precision", "recall", "f1", "balanced_accuracy"]:
        avg[k] = float(np.mean([fs[k] for fs in fold_stats]))
    avg["total_time_sec"] = float(time.time() - t0)

    summary = {"avg": avg, "folds": fold_stats}
    (Path(save_dir) / f"{tag}_cv_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nAVG:", {k: round(v, 4) for k, v in avg.items()})
    return summary