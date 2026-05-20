#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score

# importa il tuo modello
from GNN_classificators import GCN2GraphClassifier


def load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def sample_id_from_path(p: str) -> str:
    name = Path(p).name
    if name.endswith("_lioness.parquet"):
        return name.replace("_lioness.parquet", "")
    if name.endswith(".npz"):
        return name.replace(".npz", "")
    return Path(name).stem


class ExplainGraphDataset(Dataset):
    def __init__(self, sample_ids, gene_names, gex_df, labels_map, edges_npz_dir: Path):
        self.sample_ids = list(sample_ids)
        self.gene_names = list(gene_names)
        self.gex = gex_df
        self.labels_map = labels_map
        self.edges_npz_dir = edges_npz_dir

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sid = self.sample_ids[idx]

        col = self.gex[sid].reindex(self.gene_names)
        missing = col[col.isna()].index.tolist()
        if missing:
            raise ValueError(
                f"Sample {sid}: {len(missing)} genes from gene_names not found in GEX. "
                f"Example: {missing[:10]}"
            )

        x = torch.from_numpy(col.to_numpy(dtype=np.float32)).view(-1, 1)

        npz_path = self.edges_npz_dir / f"{sid}_lioness.npz"
        if not npz_path.exists():
            # fallback: maybe saved without _lioness
            npz_path = self.edges_npz_dir / f"{sid}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Edges file not found for sample {sid}")

        arr = np.load(npz_path)
        edge_index = torch.from_numpy(arr["edge_index"]).long()
        edge_weight = torch.from_numpy(arr["edge_weight"]).float()

        y = torch.tensor(int(self.labels_map[sid]), dtype=torch.long)

        return {
            "sample_id": sid,
            "x": x,
            "edge_index": edge_index,
            "edge_weight": edge_weight,
            "y": y,
        }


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
def predict_one(model, sample, device):
    x = sample["x"].to(device)
    edge_index = sample["edge_index"].to(device)
    edge_weight = sample["edge_weight"].to(device)
    batch = torch.zeros(x.size(0), dtype=torch.long, device=device)

    out = model(x, edge_index, batch, edge_weight=edge_weight)
    probs = torch.softmax(out, dim=1)

    pred = int(probs.argmax(dim=1).item())
    pred_prob = float(probs[0, pred].item())
    y = int(sample["y"].item())

    return {
        "sample_id": sample["sample_id"],
        "true": y,
        "pred": pred,
        "pred_prob": pred_prob,
        "logits": out.detach().cpu().numpy().reshape(-1).tolist(),
        "probs": probs.detach().cpu().numpy().reshape(-1).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--fold_meta_json", type=str, required=True)
    ap.add_argument("--labels_json", type=str, required=True)
    ap.add_argument("--gene_names", type=str, required=True)
    ap.add_argument("--gex_tsv", type=str, required=True)
    ap.add_argument("--edges_npz_dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--save_preds_json", type=str, default=None)
    args = ap.parse_args()

    ckpt_path = Path(args.ckpt)
    meta_path = Path(args.fold_meta_json)
    labels_path = Path(args.labels_json)
    gene_names_path = Path(args.gene_names)
    gex_path = Path(args.gex_tsv)
    edges_npz_dir = Path(args.edges_npz_dir)

    meta = load_json(meta_path)
    labels_map = load_json(labels_path)
    gene_names = load_json(gene_names_path)

    # prefer explicit ids from meta
    test_ids = meta.get("test_sample_ids", None)
    if test_ids is None:
        test_files = meta.get("test_files", [])
        test_ids = [sample_id_from_path(p) for p in test_files]

    print("fold_id:", meta.get("fold_id"))
    print("checkpoint:", ckpt_path.name)
    print("n_test_ids:", len(test_ids))

    # sanity
    missing_labels = [sid for sid in test_ids if sid not in labels_map]
    print("missing in labels:", len(missing_labels))
    if missing_labels:
        print("example missing in labels:", missing_labels[:10])

    gex = pd.read_csv(gex_path, sep="\t", index_col=0)
    gex.index = gex.index.astype(str)
    gex.columns = gex.columns.astype(str)

    missing_gex_cols = [sid for sid in test_ids if sid not in gex.columns]
    print("missing in gex columns:", len(missing_gex_cols))
    if missing_gex_cols:
        print("example missing in gex:", missing_gex_cols[:10])

    dataset = ExplainGraphDataset(
        sample_ids=test_ids,
        gene_names=gene_names,
        gex_df=gex,
        labels_map=labels_map,
        edges_npz_dir=edges_npz_dir,
    )

    model, ckpt = load_model_from_ckpt(ckpt_path, device=args.device)

    preds = []
    for i in range(len(dataset)):
        pred_info = predict_one(model, dataset[i], args.device)
        preds.append(pred_info)
        if (i + 1) % 50 == 0 or i == len(dataset) - 1:
            print(f"processed {i+1}/{len(dataset)}")

    y_true = [p["true"] for p in preds]
    y_pred = [p["pred"] for p in preds]

    print("\n=== TEST DISTRIBUTIONS ===")
    print("true counts:", dict(Counter(y_true)))
    print("pred counts:", dict(Counter(y_pred)))

    conf = defaultdict(int)
    for yt, yp in zip(y_true, y_pred):
        conf[(yt, yp)] += 1

    print("\n=== CONFUSION MATRIX (pair -> count) ===")
    for k, v in sorted(conf.items()):
        print(k, v)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="binary", zero_division=0)
    rec = recall_score(y_true, y_pred, average="binary", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="binary", zero_division=0)

    print("\n=== RECALCULATED METRICS ON TEST FOLD ===")
    print("accuracy:", acc)
    print("balanced_accuracy:", bal_acc)
    print("precision:", prec)
    print("recall:", rec)
    print("f1:", f1)

    print("\n=== METRICS SAVED IN META ===")
    print(meta.get("metrics"))

    if args.save_preds_json:
        out = {
            "fold_id": meta.get("fold_id"),
            "meta_metrics": meta.get("metrics"),
            "recomputed_metrics": {
                "accuracy": acc,
                "balanced_accuracy": bal_acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            },
            "predictions": preds,
        }
        Path(args.save_preds_json).write_text(json.dumps(out, indent=2))
        print(f"\nsaved predictions to {args.save_preds_json}")


if __name__ == "__main__":
    main()