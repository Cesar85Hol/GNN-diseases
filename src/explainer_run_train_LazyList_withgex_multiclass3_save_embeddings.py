from pathlib import Path
import pandas as pd
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCN2Conv, global_mean_pool

from graph_csv_lazy_list import LazyGraphList
from utils_multiclass import create_Graph_from_Lioness_with_expr_final


# =========================================================
# Expression matrix
# =========================================================
EXPR_PATH = "/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/gex_matrix_total_fpkm-log2.tsv"

expr_df = pd.read_csv(EXPR_PATH, sep="\t", index_col=0)
gex = expr_df.copy()
print(f"tot genes in expression df loaded: {gex.shape[0]}")

pandas_gen = 0
if pandas_gen:
    input_path = os.path.join(os.getcwd(), "data/processed/forGRN")
    ppi_path = os.path.join(input_path, "ppi_DGE_know-like.tsv")
    motif_path = os.path.join(input_path, "tf_bindings_promoters_know-like.tsv")

    ppi = pd.read_csv(ppi_path, sep="\t", header=None, index_col=None)
    motif = pd.read_csv(motif_path, sep="\t", header=0, index_col=False)

    gex = gex[
        gex.index.isin(ppi[0]) |
        gex.index.isin(ppi[1]) |
        gex.index.isin(motif["Gene"]) |
        gex.index.isin(motif["TF"])
    ]
    print(f"tot genes in expression df after filtering with ppi and motif data: {gex.shape[0]}")
    print(f"gex dimensions genes x cases: {gex.shape}")

gex.index = gex.index.astype(str)


# =========================================================
# Model
# =========================================================
class GCN2GraphClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.4,
                 alpha=0.1, theta=0.5, shared_weights=True):
        super().__init__()

        self.lin_in = nn.Linear(in_channels, hidden_channels)

        self.conv1 = GCN2Conv(
            hidden_channels, alpha=alpha, theta=theta, layer=1,
            shared_weights=shared_weights
        )
        self.conv2 = GCN2Conv(
            hidden_channels, alpha=alpha, theta=theta, layer=2,
            shared_weights=shared_weights
        )

        self.lin_out = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

        self.node_embeddings = None
        self.graph_embeddings = None

    def forward(self, x, edge_index, batch, edge_weight=None):
        x = self.lin_in(x)
        x0 = x

        x = self.conv1(x, x0, edge_index, edge_weight=edge_weight)
        x = F.relu(x)
        self.node_embeddings = x

        x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.conv2(x, x0, edge_index, edge_weight=edge_weight)
        x = F.relu(x)

        x = global_mean_pool(x, batch)
        self.graph_embeddings = x

        return self.lin_out(x)


# =========================================================
# Graph creation
# =========================================================
def my_create_graph_fn(df, case_id: str):
    return create_Graph_from_Lioness_with_expr_final(
        df=df,
        case_id=case_id,
        expr_df=gex,
        force_threshold=0.0,
        global_mean=0.3174052765717145,
        global_std=1.8999332371970157,
    )


def load_labels(labels_path: str) -> dict:
    with open(labels_path, "r") as f:
        return json.load(f)


# =========================================================
# Checkpoint loading
# =========================================================
def load_model_from_checkpoint(ckpt_path: str, device: torch.device):
    checkpoint = torch.load(ckpt_path, map_location=device)

    model_class_name = checkpoint["model_class"]
    model_kwargs = checkpoint["model_kwargs"]

    model_registry = {
        "GCN2GraphClassifier": GCN2GraphClassifier,
    }

    if model_class_name not in model_registry:
        raise ValueError(f"Unsupported model_class in checkpoint: {model_class_name}")

    model = model_registry[model_class_name](**model_kwargs)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"[ckpt] Loaded checkpoint from: {ckpt_path}")
    print(f"[ckpt] model_class: {model_class_name}")
    print(f"[ckpt] model_kwargs: {model_kwargs}")
    print(f"[ckpt] fold_id: {checkpoint.get('fold_id', 'N/A')}")
    print(f"[ckpt] metrics: {checkpoint.get('metrics', {})}")

    return model, checkpoint


# =========================================================
# Embedding extraction
# =========================================================
def extract_and_save_embeddings(model, checkpoint, dataset, files, out_path, device):
    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available()
    )

    all_results = []

    use_only_test_idx = False  # metti True se vuoi solo i sample del test fold del checkpoint
    selected_indices = None

    if use_only_test_idx and "test_idx" in checkpoint:
        selected_indices = set(checkpoint["test_idx"])
        print(f"[info] Saving embeddings only for test_idx: {len(selected_indices)} samples")
    else:
        print("[info] Saving embeddings for all dataset samples")

    running_idx = 0
    for batch in loader:
        if selected_indices is not None and running_idx not in selected_indices:
            running_idx += 1
            continue

        batch = batch.to(device)

        edge_weight = getattr(batch, "edge_weight", None)

        with torch.no_grad():
            logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=edge_weight)

        sample_id = files[running_idx].stem.split("_")[0]

        item = {
            "dataset_index": running_idx,
            "sample_id": sample_id,
            "label": int(batch.y.item()) if hasattr(batch, "y") else None,
            "logits": logits.squeeze(0).detach().cpu(),
            "pred_class": int(torch.argmax(logits, dim=1).item()),
            "graph_embedding": model.graph_embeddings.squeeze(0).detach().cpu(),
            "node_embeddings": model.node_embeddings.detach().cpu(),
            "num_nodes": int(batch.x.shape[0]),
        }

        all_results.append(item)

        if running_idx % 50 == 0:
            print(f"[progress] processed sample {running_idx}/{len(files)}")

        running_idx += 1

    payload = {
        "checkpoint_path": str(out_path),
        "num_samples_saved": len(all_results),
        "embeddings": all_results,
    }

    torch.save(payload, out_path)
    print(f"[done] Saved embeddings to: {out_path}")
    print(f"[done] Total saved samples: {len(all_results)}")


# =========================================================
# Main
# =========================================================
def main():
    data_dir = "/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_norm/"
    labels_path = "/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels_3classes.json"

    ckpt_path = "/home/smilies/thesis/yrigoyen/gnn-diseases/explain_artifacts_grn_gcn2_finaltest_leukemia2_embeddings/finaltest_GCN2_GRN_forcepos_leukemia_embeddings_fold1_checkpoint.pt"

    out_path  = "/home/smilies/thesis/yrigoyen/gnn-diseases/explain_artifacts_grn_gcn2_finaltest_leukemia2_embeddings/finaltest_GCN2_GRN_forcepos_leukemia2_fold1_embeddings_UMAP.pt"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] Using device: {device}")

    labels = load_labels(labels_path)
    print(f"tot labels loaded: {len(labels)}")

    files = list(Path(data_dir).glob("*_lioness.parquet"))
    print(f"tot files loaded: {len(files)}")

    files = [p for p in files if p.stem.split("_")[0] in labels]
    files = sorted(files, key=lambda p: p.stem)
    print(f"files with labels: {len(files)}")

    dataset = LazyGraphList(
        files=files,
        labels=labels,
        create_graph_fn=my_create_graph_fn,
    )

    print(f"[dataset] length: {len(dataset)}")

    model, checkpoint = load_model_from_checkpoint(ckpt_path, device)

    extract_and_save_embeddings(
        model=model,
        checkpoint=checkpoint,
        dataset=dataset,
        files=files,
        out_path=out_path,
        device=device,
    )


if __name__ == "__main__":
    main()