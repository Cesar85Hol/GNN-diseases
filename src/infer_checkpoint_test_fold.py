#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from GNN_classificators import GCN2GraphClassifier
from graph_csv_lazy_list import LazyGraphList
from utils_multiclass import create_Graph_from_Lioness_with_expr_final


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def load_labels(labels_path: str) -> dict:
    with open(labels_path, "r") as f:
        return json.load(f)


def build_dataset(
    parquet_dir: str,
    gex_tsv: str,
    labels_json: str,
    test_sample_ids: list[str],
    global_mean: float,
    global_std: float,
):
    expr_df = pd.read_csv(gex_tsv, sep="\t", index_col=0)
    expr_df.index = expr_df.index.astype(str)
    expr_df.columns = expr_df.columns.astype(str)

    labels = load_labels(labels_json)

    files = list(Path(parquet_dir).glob("*_lioness.parquet"))
    files = [p for p in files if p.stem.split("_")[0] in labels]

    keep_ids = set(test_sample_ids)
    files = [p for p in files if p.stem.split("_")[0] in keep_ids]

    def my_create_graph_fn(df, case_id: str):
        return create_Graph_from_Lioness_with_expr_final(
            df=df,
            case_id=case_id,
            expr_df=expr_df,
            force_threshold=0.0,
            global_mean=global_mean,
            global_std=global_std,
        )

    dataset = LazyGraphList(
        files=files,
        labels=labels,
        create_graph_fn=my_create_graph_fn,
    )
    return dataset


def load_model_from_ckpt(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_class = ckpt.get("model_class")
    model_kwargs = ckpt.get("model_kwargs")
    state_dict = ckpt.get("model_state_dict")

    if model_class != "GCN2GraphClassifier":
        raise ValueError(f"Unsupported model_class: {model_class}")

    model = GCN2GraphClassifier(**model_kwargs)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    return model, ckpt


@torch.no_grad()
def predict_one(model, data, device: str):
    data = data.to(device)
    batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

    out = model(
        data.x,
        data.edge_index,
        batch,
        edge_weight=data.edge_weight if hasattr(data, "edge_weight") else None,
    )
    probs = F.softmax(out, dim=1)

    pred = int(torch.argmax(probs, dim=1).item())
    y_true = int(data.y.item())
    sample_id = str(getattr(data, "case_id", "NA"))

    return {
        "sample_id": sample_id,
        "y_true": y_true,
        "y_pred": pred,
        "logits": out.detach().cpu().numpy().reshape(-1).tolist(),
        "probabilities": probs.detach().cpu().numpy().reshape(-1).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--fold_meta_json", type=str, required=True)
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--gex_tsv", type=str, required=True)
    ap.add_argument("--labels_json", type=str, required=True)
    ap.add_argument("--global_mean", type=float, required=True)
    ap.add_argument("--global_std", type=float, required=True)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--outdir", type=str, required=True)
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    meta = load_json(Path(args.fold_meta_json))
    test_sample_ids = meta["test_sample_ids"]

    print("fold_id:", meta.get("fold_id"))
    print("n_test_sample_ids:", len(test_sample_ids))

    dataset = build_dataset(
        parquet_dir=args.parquet_dir,
        gex_tsv=args.gex_tsv,
        labels_json=args.labels_json,
        test_sample_ids=test_sample_ids,
        global_mean=args.global_mean,
        global_std=args.global_std,
    )

    print("dataset size after filtering:", len(dataset))

    model, ckpt = load_model_from_ckpt(Path(args.ckpt), device=args.device)

    preds = []
    for i in range(len(dataset)):
        pred = predict_one(model, dataset[i], args.device)
        preds.append(pred)
        if (i + 1) % 25 == 0 or (i + 1) == len(dataset):
            print(f"processed {i+1}/{len(dataset)}")

    y_true = np.array([p["y_true"] for p in preds], dtype=int)
    y_pred = np.array([p["y_pred"] for p in preds], dtype=int)
    y_prob = np.array([p["probabilities"] for p in preds], dtype=float)

    n_classes = y_prob.shape[1]
    labels_range = list(range(n_classes))

    cm = confusion_matrix(y_true, y_pred, labels=labels_range)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "true_class_counts": dict(Counter(map(int, y_true))),
        "pred_class_counts": dict(Counter(map(int, y_pred))),
        "n_test_samples": int(len(y_true)),
        "n_classes": int(n_classes),
        "meta_metrics": meta.get("metrics", {}),
        "checkpoint_model_class": ckpt.get("model_class"),
        "checkpoint_model_kwargs": ckpt.get("model_kwargs"),
    }

    # save json
    save_json(preds, outdir / "predictions_test_fold.json")
    save_json(metrics, outdir / "metrics_summary.json")

    # save csv
    rows = []
    for p in preds:
        row = {
            "sample_id": p["sample_id"],
            "y_true": p["y_true"],
            "y_pred": p["y_pred"],
        }
        for j, logit in enumerate(p["logits"]):
            row[f"logit_class_{j}"] = logit
        for j, prob in enumerate(p["probabilities"]):
            row[f"prob_class_{j}"] = prob
        rows.append(row)

    df_preds = pd.DataFrame(rows)
    df_preds.to_csv(outdir / "predictions_test_fold.csv", index=False)

    # save numpy arrays for ROC / plots
    np.save(outdir / "y_true.npy", y_true)
    np.save(outdir / "y_pred.npy", y_pred)
    np.save(outdir / "y_prob.npy", y_prob)

    # save confusion matrix
    df_cm = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in labels_range],
        columns=[f"pred_{c}" for c in labels_range],
    )
    df_cm.to_csv(outdir / "confusion_matrix.csv")

    print("\n=== DONE ===")
    print("Saved:")
    print("-", (outdir / "predictions_test_fold.json").as_posix())
    print("-", (outdir / "predictions_test_fold.csv").as_posix())
    print("-", (outdir / "y_true.npy").as_posix())
    print("-", (outdir / "y_pred.npy").as_posix())
    print("-", (outdir / "y_prob.npy").as_posix())
    print("-", (outdir / "confusion_matrix.csv").as_posix())
    print("-", (outdir / "metrics_summary.json").as_posix())

    print("\nMetrics:")
    for k, v in metrics.items():
        if isinstance(v, (float, int)):
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()