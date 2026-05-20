#!/usr/bin/env python3
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Saliency, ShapleyValueSampling
from torch_geometric.data import Data
from torch_geometric.explain import Explainer
from torch_geometric.explain.algorithm import GNNExplainer
from torch_geometric.explain.config import ModelConfig
from torch_geometric.loader import DataLoader
DEBUG=False
DEBUG2=True

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _json_safe(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if torch.is_tensor(o):
        return o.detach().cpu().tolist()
    return str(o)


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_safe))


def load_gmt(gmt_path: Path):
    pathways = {}
    with gmt_path.open("r") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            pathways[parts[0]] = set(parts[2:])
    return pathways


def topk(names, scores, k=50):
    scores = np.asarray(scores)
    idx = np.argsort(-scores)[:k]
    return [(names[i], float(scores[i])) for i in idx]


class LionessGraphDataset(torch.utils.data.Dataset):
    """
    One graph per patient:
      nodes = gene_names (N)
      x = expression per gene (N,1)
      edge_index, edge_weight loaded from per-sample .npz
    Keeps TF->gene direction as stored in edge_index.
    """

    def __init__(self, sample_ids, labels_map, gene_names, gex_df, edges_npz_dir: Path):
        self.sample_ids = list(sample_ids)
        self.labels_map = labels_map
        self.gene_names = gene_names
        self.gex = gex_df
        self.edges_npz_dir = Path(edges_npz_dir)

    def __len__(self):
        return len(self.sample_ids)

    def _load_npz(self, sample_id: str):
        cand1 = self.edges_npz_dir / f"{sample_id}_lioness.npz"
        cand2 = self.edges_npz_dir / f"{sample_id}.npz"
        path = cand1 if cand1.exists() else cand2
        if not path.exists():
            raise FileNotFoundError(f"Missing npz for {sample_id} ({cand1} or {cand2})")

        z = np.load(path, allow_pickle=False)
        edge_index = z["edge_index"].astype(np.int64)
        edge_weight = z["edge_weight"].astype(np.float32)
        return edge_index, edge_weight

    def __getitem__(self, idx):
        sid = self.sample_ids[idx]
        y = int(self.labels_map[sid])

        x_vec = self.gex[sid].reindex(self.gene_names).to_numpy(dtype=np.float32)
        x = torch.from_numpy(x_vec).view(-1, 1)

        edge_index, edge_weight = self._load_npz(sid)

        data = Data(
            x=x,
            edge_index=torch.from_numpy(edge_index),
            edge_weight=torch.from_numpy(edge_weight),
            y=torch.tensor([y], dtype=torch.long),
        )
        if DEBUG:
            print("x shape:", data.x.shape)
            print("edge_index shape:", data.edge_index.shape)
            print("edge_weight shape:", None if data.edge_weight is None else data.edge_weight.shape)

            print("x nan:", torch.isnan(data.x).any().item())
            print("x inf:", torch.isinf(data.x).any().item())
            print("edge_weight nan:", torch.isnan(data.edge_weight).any().item())
            print("edge_weight inf:", torch.isinf(data.edge_weight).any().item())

            print("x min/max:", data.x.min().item(), data.x.max().item())
            print("edge_weight min/max:", data.edge_weight.min().item(), data.edge_weight.max().item())
        
        data.sample_id = sid
        return data


def load_model_from_ckpt(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_class_name = ckpt.get("model_class", "GCN2GraphClassifier")
    model_kwargs = ckpt["model_kwargs"]
    state = ckpt["model_state_dict"]

    from GNN_classificators import GCN2GraphClassifier

    registry = {"GCN2GraphClassifier": GCN2GraphClassifier}
    if model_class_name not in registry:
        raise ValueError(f"Unknown model_class {model_class_name}")

    model = registry[model_class_name](**model_kwargs).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_graph(model, data, device: str):
    batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    out = model(
        data.x.to(device),
        data.edge_index.to(device),
        batch,
        edge_weight=data.edge_weight.to(device),
    )
    
    probs = F.softmax(out, dim=1)
    if DEBUG:
        print("MODEL OUTPUT:", out[0].detach().cpu())
        print("PROBS:", probs[0].detach().cpu())
    pred = int(out.argmax(dim=1).item())
    pred_prob = float(probs[0, pred].item())
    true_class = int(data.y.item())
    true_prob = float(probs[0, true_class].item())
    return out, probs, pred, pred_prob, true_prob


class FeatureStatsAccumulator:
    def __init__(self, gene_names: List[str], num_classes: int, topk_freq: int = 20):
        self.gene_names = gene_names
        self.num_classes = num_classes
        self.topk_freq = topk_freq
        n = len(gene_names)
        self.abs_sum = [np.zeros(n, dtype=np.float64) for _ in range(num_classes)]
        self.abs_sumsq = [np.zeros(n, dtype=np.float64) for _ in range(num_classes)]
        self.signed_sum = [np.zeros(n, dtype=np.float64) for _ in range(num_classes)]
        self.signed_sumsq = [np.zeros(n, dtype=np.float64) for _ in range(num_classes)]
        self.counts = [0] * num_classes
        self.freq = [Counter() for _ in range(num_classes)]

    def update(self, cls: int, signed_scores: np.ndarray):
        signed_scores = np.asarray(signed_scores, dtype=np.float64)
        abs_scores = np.abs(signed_scores)
        self.abs_sum[cls] += abs_scores
        self.abs_sumsq[cls] += abs_scores ** 2
        self.signed_sum[cls] += signed_scores
        self.signed_sumsq[cls] += signed_scores ** 2
        self.counts[cls] += 1

        top_idx = np.argsort(-abs_scores)[: self.topk_freq]
        for i in top_idx:
            self.freq[cls][self.gene_names[i]] += 1

    def summarize_class(self, cls: int, top_k: int = 50):
        n = self.counts[cls]
        if n == 0:
            return {
                "graphs_used": 0,
                "top_genes_abs_mean": [],
                "top_genes_signed_mean": [],
                "top_genes_abs_var": [],
                "top_genes_signed_var": [],
                "top_gene_frequency": [],
            }

        abs_mean = self.abs_sum[cls] / n
        signed_mean = self.signed_sum[cls] / n
        abs_var = np.maximum(self.abs_sumsq[cls] / n - abs_mean ** 2, 0.0)
        signed_var = np.maximum(self.signed_sumsq[cls] / n - signed_mean ** 2, 0.0)

        return {
            "graphs_used": n,
            "top_genes_abs_mean": topk(self.gene_names, abs_mean, k=top_k),
            "top_genes_signed_mean": topk(self.gene_names, np.abs(signed_mean), k=top_k),
            "top_genes_abs_var": topk(self.gene_names, abs_var, k=top_k),
            "top_genes_signed_var": topk(self.gene_names, signed_var, k=top_k),
            "top_gene_frequency": self.freq[cls].most_common(top_k),
            "abs_mean_vector": abs_mean,
            "signed_mean_vector": signed_mean,
            "abs_var_vector": abs_var,
            "signed_var_vector": signed_var,
        }

    def summarize_all(self, top_k: int = 50):
        return {str(c): self.summarize_class(c, top_k=top_k) for c in range(self.num_classes)}


def write_feature_outputs(prefix: str, results: Dict[str, dict], outdir: Path):
    save_json(results, outdir / f"summary_{prefix}.json")

    with (outdir / f"top_genes_abs_mean_{prefix}.tsv").open("w") as f:
        f.write("class\trank\tgene\tscore\tgraphs_used\n")
        for cls, info in results.items():
            for r, (g, s) in enumerate(info["top_genes_abs_mean"], start=1):
                f.write(f"{cls}\t{r}\t{g}\t{s}\t{info['graphs_used']}\n")

    with (outdir / f"top_genes_signed_mean_{prefix}.tsv").open("w") as f:
        f.write("class\trank\tgene\tabs_signed_mean\tgraphs_used\n")
        for cls, info in results.items():
            for r, (g, s) in enumerate(info["top_genes_signed_mean"], start=1):
                f.write(f"{cls}\t{r}\t{g}\t{s}\t{info['graphs_used']}\n")

    with (outdir / f"top_genes_abs_var_{prefix}.tsv").open("w") as f:
        f.write("class\trank\tgene\tvariance\tgraphs_used\n")
        for cls, info in results.items():
            for r, (g, s) in enumerate(info["top_genes_abs_var"], start=1):
                f.write(f"{cls}\t{r}\t{g}\t{s}\t{info['graphs_used']}\n")

    with (outdir / f"top_gene_frequency_{prefix}.tsv").open("w") as f:
        f.write("class\trank\tgene\tcount\tgraphs_used\n")
        for cls, info in results.items():
            for r, (g, s) in enumerate(info["top_gene_frequency"], start=1):
                f.write(f"{cls}\t{r}\t{g}\t{s}\t{info['graphs_used']}\n")


def build_baseline_tensor(
    baseline_mode: str,
    data_x: torch.Tensor,
    baseline_gene_values: Optional[torch.Tensor],
) -> torch.Tensor:
    if baseline_mode == "zero" or baseline_gene_values is None:
        return torch.zeros_like(data_x)
    return baseline_gene_values.to(device=data_x.device, dtype=data_x.dtype).view(-1, 1)


@torch.no_grad()
def should_explain_graph(
    model,
    data,
    device: str,
    target_mode: str = "pred",
    only_correct: bool = True,
    prob_threshold: float = 0.6,
) -> Tuple[bool, Dict[str, float]]:
    out, probs, pred, pred_prob, true_prob = predict_graph(model, data, device)
    true_class = int(data.y.item())
    is_correct = pred == true_class
    target_class = pred if target_mode == "pred" else true_class
    target_prob = float(probs[0, target_class].item())

    keep = True
    if only_correct and not is_correct:
        keep = False
    if target_prob < prob_threshold:
        keep = False

    meta = {
        "true_class": true_class,
        "pred_class": pred,
        "is_correct": int(is_correct),
        "pred_prob": pred_prob,
        "true_prob": true_prob,
        "target_class": target_class,
        "target_prob": target_prob,
        "logits": out.detach().cpu().numpy().reshape(-1),
    }
    return keep, meta


def score_from_attr_old(attr: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    a = attr.detach().cpu().numpy()
    if a.ndim == 2:
        signed = a.sum(axis=1)
        abs_score = np.abs(a).sum(axis=1)
    else:
        signed = a.reshape(-1)
        abs_score = np.abs(signed)
    
    if DEBUG2:    
        print("attr.shape:", tuple(attr.shape))
        print("attr min/max:", attr.min().item(), attr.max().item())
    return signed.astype(np.float64), abs_score.astype(np.float64)

def score_from_attr(attr: torch.Tensor):
    a = attr.detach().cpu().numpy()

    # Expected after flattening: [1, N]
    if a.ndim == 2 and a.shape[0] == 1:
        a = a[0]   # -> [N]

    # Alternative case: [1, N, 1]
    if a.ndim == 3 and a.shape[0] == 1 and a.shape[2] == 1:
        a = a[0, :, 0]   # -> [N]

    if a.ndim == 1:
        signed = a
        abs_score = np.abs(a)
    elif a.ndim == 2:
        signed = a.sum(axis=1)
        abs_score = np.abs(a).sum(axis=1)
    else:
        raise ValueError(f"Unexpected attr shape: {a.shape}")

    return signed.astype(np.float64), abs_score.astype(np.float64)

def explain_feature_method_incorrect(
    method_name: str,
    method_obj,
    loader,
    model,
    gene_names,
    num_classes,
    device,
    outdir: Path,
    baseline_mode: str,
    baseline_gene_values: Optional[torch.Tensor],
    max_per_class: int,
    topk_frequency: int,
    target_mode: str,
    only_correct: bool,
    prob_threshold: float,
    n_samples: int = 256,
    ig_steps: int = 64,
):
    outdir.mkdir(parents=True, exist_ok=True)
    per_graph_dir = outdir / "per_graph_attributions"
    per_graph_dir.mkdir(parents=True, exist_ok=True)

    stats = FeatureStatsAccumulator(gene_names, num_classes, topk_freq=topk_frequency)
    skipped_low_conf = 0
    skipped_wrong = 0
    skipped_quota = 0
    if DEBUG2:
        kept_true = Counter()
        kept_pred = Counter()
        seen_ids = set()
        dup_count = 0

    for data in loader:
        data = data.to(device)
        y = int(data.y.item())
        if stats.counts[y] >= max_per_class:
            skipped_quota += 1
            continue

        keep, meta = should_explain_graph(
            model=model,
            data=data,
            device=device,
            target_mode=target_mode,
            only_correct=only_correct,
            prob_threshold=prob_threshold,
        )
        if not keep:
            if meta["is_correct"] == 0:
                skipped_wrong += 1
            else:
                skipped_low_conf += 1
            continue
        if DEBUG:
            sid = str(getattr(data, "sample_id", f"graph_{stats.counts[y]}"))

            if sid in seen_ids:
                dup_count += 1
            seen_ids.add(sid)

            kept_true[y] += 1
            kept_pred[int(meta["pred_class"])] += 1

            print(
                "KEPT",
                sid,
                "y=", y,
                "pred=", int(meta["pred_class"]),
                "target=", int(meta["target_class"]),
                "p=", float(meta["target_prob"]),
            )
        

        batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
        x = data.x.clone().detach().requires_grad_(True)
        edge_index = data.edge_index
        edge_weight = data.edge_weight
        target_class = int(meta["target_class"])
        baseline = build_baseline_tensor(baseline_mode, x, baseline_gene_values)

        def forward_x(x_in):
            out = model(x_in, edge_index, batch, edge_weight=edge_weight)
            return out[:, target_class]

        if method_name == "shap_like":
            attr = method_obj(forward_x).attribute(x, baselines=baseline, n_samples=n_samples)
        elif method_name == "integrated_gradients":
            attr = method_obj(forward_x).attribute(x, baselines=baseline, n_steps=ig_steps)
        elif method_name == "saliency":
            attr = method_obj(forward_x).attribute(x, abs=False)
        else:
            raise ValueError(f"Unknown method_name {method_name}")

        signed_scores, abs_scores = score_from_attr(attr)
        stats.update(y, signed_scores)

        sid = getattr(data, "sample_id", f"graph_{stats.counts[y]}")
        torch.save(
            {
                "sample_id": str(sid),
                "true_class": y,
                "pred_class": int(meta["pred_class"]),
                "target_class": target_class,
                "pred_prob": float(meta["pred_prob"]),
                "true_prob": float(meta["true_prob"]),
                "target_prob": float(meta["target_prob"]),
                "baseline_mode": baseline_mode,
                "attr": attr.detach().cpu(),
                "node_signed_score": torch.from_numpy(signed_scores.astype(np.float32)),
                "node_abs_score": torch.from_numpy(abs_scores.astype(np.float32)),
            },
            per_graph_dir / f"{sid}_class{y}.pt",
        )

    results = stats.summarize_all(top_k=50)
    save_json(
        {
            "method": method_name,
            "counts": stats.counts,
            "baseline_mode": baseline_mode,
            "target_mode": target_mode,
            "only_correct": only_correct,
            "prob_threshold": prob_threshold,
            "skipped_wrong": skipped_wrong,
            "skipped_low_conf": skipped_low_conf,
            "skipped_quota": skipped_quota,
            "results": results,
        },
        outdir / f"explanation_summary_{method_name}.json",
    )
    write_feature_outputs(method_name, results, outdir)

    if DEBUG2:
        print(f"[{method_name}] kept_true_classes:", dict(kept_true))
        print(f"[{method_name}] kept_pred_classes:", dict(kept_pred))
        print(f"[{method_name}] unique_sample_ids:", len(seen_ids))
        print(f"[{method_name}] duplicate_sample_ids_seen:", dup_count)
    
    print(f"[{method_name}] graphs used per class:", stats.counts)
    print(f"[{method_name}] skipped_wrong={skipped_wrong} skipped_low_conf={skipped_low_conf} skipped_quota={skipped_quota}")
    return results

def explain_feature_method(
    method_name: str,
    method_obj,
    loader,
    model,
    gene_names,
    num_classes,
    device,
    outdir: Path,
    baseline_mode: str,
    baseline_gene_values: Optional[torch.Tensor],
    max_per_class: int,
    topk_frequency: int,
    target_mode: str,
    only_correct: bool,
    prob_threshold: float,
    n_samples: int = 256,
    ig_steps: int = 64,
):
    from collections import Counter

    outdir.mkdir(parents=True, exist_ok=True)
    per_graph_dir = outdir / "per_graph_attributions"
    per_graph_dir.mkdir(parents=True, exist_ok=True)

    stats = FeatureStatsAccumulator(gene_names, num_classes, topk_freq=topk_frequency)
    skipped_low_conf = 0
    skipped_wrong = 0
    skipped_quota = 0

    kept_true = Counter()
    kept_pred = Counter()
    seen_ids = set()
    dup_count = 0

    def _score_from_attr_local(attr: torch.Tensor):
        a = attr.detach().cpu().numpy()

        # Captum expected output after flattening graph input:
        # [1, N] or [1, N, 1]
        if a.ndim == 2 and a.shape[0] == 1:
            a = a[0]  # -> [N]
        elif a.ndim == 3 and a.shape[0] == 1 and a.shape[2] == 1:
            a = a[0, :, 0]  # -> [N]

        if a.ndim == 1:
            signed = a
            abs_score = np.abs(a)
        elif a.ndim == 2:
            signed = a.sum(axis=1)
            abs_score = np.abs(a).sum(axis=1)
        else:
            raise ValueError(f"Unexpected attr shape: {a.shape}")

        return signed.astype(np.float64), abs_score.astype(np.float64)

    for data in loader:
        data = data.to(device)
        y = int(data.y.item())

        if stats.counts[y] >= max_per_class:
            skipped_quota += 1
            continue

        keep, meta = should_explain_graph(
            model=model,
            data=data,
            device=device,
            target_mode=target_mode,
            only_correct=only_correct,
            prob_threshold=prob_threshold,
        )

        if not keep:
            if meta["is_correct"] == 0:
                skipped_wrong += 1
            else:
                skipped_low_conf += 1
            continue

        sid = str(getattr(data, "sample_id", f"graph_{stats.counts[y]}"))

        if sid in seen_ids:
            dup_count += 1
        seen_ids.add(sid)

        kept_true[y] += 1
        kept_pred[int(meta["pred_class"])] += 1

        print(
            "KEPT",
            sid,
            "y=", y,
            "pred=", int(meta["pred_class"]),
            "target=", int(meta["target_class"]),
            "p=", float(meta["target_prob"]),
        )

        # Original graph input is [N, 1]
        x_graph = data.x.clone().detach()
        num_nodes = x_graph.size(0)

        if x_graph.dim() != 2 or x_graph.size(1) != 1:
            raise ValueError(f"Expected data.x shape [N,1], got {tuple(x_graph.shape)}")

        batch = torch.zeros(num_nodes, dtype=torch.long, device=device)
        edge_index = data.edge_index
        edge_weight = data.edge_weight
        target_class = int(meta["target_class"])

        # Captum expects batch dimension first -> [1, N]
        x = x_graph.view(1, num_nodes).requires_grad_(True)

        # Build baseline in graph shape [N,1], then flatten to [1,N]
        baseline_graph = build_baseline_tensor(baseline_mode, x_graph, baseline_gene_values)
        baseline = baseline_graph.view(1, num_nodes)

        def forward_x(x_in):
            """
            x_in from Captum:
              - SHAP-like / Saliency: [1, N]
              - IG expanded steps: [B, N]
            We reshape each row back to one graph [N,1], then replicate
            graph topology B times.
            """
            if x_in.dim() != 2:
                raise ValueError(f"Unexpected x_in shape: {tuple(x_in.shape)}")

            batch_size = x_in.size(0)

            # [B, N] -> [B*N, 1]
            x_rep = x_in.reshape(batch_size * num_nodes, 1)

            if batch_size == 1:
                batch_rep = torch.zeros(num_nodes, dtype=torch.long, device=x_in.device)
                out = model(x_rep, edge_index, batch_rep, edge_weight=edge_weight)
                return out[:, target_class]

            edge_indices = []
            edge_weights = []

            for i in range(batch_size):
                offset = i * num_nodes
                edge_indices.append(edge_index + offset)
                if edge_weight is not None:
                    edge_weights.append(edge_weight)

            edge_index_rep = torch.cat(edge_indices, dim=1)
            edge_weight_rep = torch.cat(edge_weights, dim=0) if edge_weight is not None else None
            batch_rep = torch.arange(batch_size, device=x_in.device).repeat_interleave(num_nodes)

            out = model(x_rep, edge_index_rep, batch_rep, edge_weight=edge_weight_rep)
            return out[:, target_class]

        if method_name == "shap_like":
            print(f"[{method_name}] START attr for sid={sid} y={y} x.shape={tuple(x.shape)} n_samples={n_samples}", flush=True)
            t0 = time.time()

            attr = method_obj(forward_x).attribute(
                x,
                baselines=baseline,
                n_samples=n_samples,
            )
            print(f"[{method_name}] END attr for sid={sid} took {time.time() - t0:.2f}s", flush=True)

        elif method_name == "integrated_gradients":
            print(f"[{method_name}] START attr for sid={sid} y={y} x.shape={tuple(x.shape)} ig_steps={ig_steps}", flush=True)
            t0 = time.time()
            
            attr = method_obj(forward_x).attribute(
                x,
                baselines=baseline,
                n_steps=ig_steps,
            )
            print(f"[{method_name}] END attr for sid={sid} took {time.time() - t0:.2f}s", flush=True)

        elif method_name == "saliency":
            print(f"[{method_name}] START attr for sid={sid} y={y} x.shape={tuple(x.shape)}", flush=True)
            t0 = time.time()
            attr = method_obj(forward_x).attribute(
                x,
                abs=False,
            )
            print(f"[{method_name}] END attr for sid={sid} took {time.time() - t0:.2f}s", flush=True)
        else:
            raise ValueError(f"Unknown method_name {method_name}")

        print("attr.shape:", tuple(attr.shape))
        print("attr min/max:", attr.min().item(), attr.max().item())

        signed_scores, abs_scores = _score_from_attr_local(attr)
        stats.update(y, signed_scores)

        torch.save(
            {
                "sample_id": str(sid),
                "true_class": y,
                "pred_class": int(meta["pred_class"]),
                "target_class": target_class,
                "pred_prob": float(meta["pred_prob"]),
                "true_prob": float(meta["true_prob"]),
                "target_prob": float(meta["target_prob"]),
                "baseline_mode": baseline_mode,
                "attr": attr.detach().cpu(),
                "node_signed_score": torch.from_numpy(signed_scores.astype(np.float32)),
                "node_abs_score": torch.from_numpy(abs_scores.astype(np.float32)),
            },
            per_graph_dir / f"{sid}_class{y}.pt",
        )

    results = stats.summarize_all(top_k=50)

    save_json(
        {
            "method": method_name,
            "counts": stats.counts,
            "baseline_mode": baseline_mode,
            "target_mode": target_mode,
            "only_correct": only_correct,
            "prob_threshold": prob_threshold,
            "skipped_wrong": skipped_wrong,
            "skipped_low_conf": skipped_low_conf,
            "skipped_quota": skipped_quota,
            "kept_true_classes": dict(kept_true),
            "kept_pred_classes": dict(kept_pred),
            "unique_sample_ids": len(seen_ids),
            "duplicate_sample_ids_seen": dup_count,
            "results": results,
        },
        outdir / f"explanation_summary_{method_name}.json",
    )

    write_feature_outputs(method_name, results, outdir)

    print(f"[{method_name}] graphs used per class:", stats.counts)
    print(f"[{method_name}] kept_true_classes:", dict(kept_true))
    print(f"[{method_name}] kept_pred_classes:", dict(kept_pred))
    print(f"[{method_name}] unique_sample_ids:", len(seen_ids))
    print(f"[{method_name}] duplicate_sample_ids_seen:", dup_count)
    print(
        f"[{method_name}] skipped_wrong={skipped_wrong} "
        f"skipped_low_conf={skipped_low_conf} skipped_quota={skipped_quota}"
    )
    return results

def run_shap_like(
    model,
    loader,
    gene_names,
    num_classes,
    device,
    outdir,
    baseline_mode: str = "median",
    baseline_gene_values: Optional[torch.Tensor] = None,
    n_samples: int = 512,
    max_per_class: int = 300,
    topk_frequency: int = 20,
    target_mode: str = "pred",
    only_correct: bool = True,
    prob_threshold: float = 0.6,
):
    return explain_feature_method(
        method_name="shap_like",
        method_obj=ShapleyValueSampling,
        loader=loader,
        model=model,
        gene_names=gene_names,
        num_classes=num_classes,
        device=device,
        outdir=outdir,
        baseline_mode=baseline_mode,
        baseline_gene_values=baseline_gene_values,
        max_per_class=max_per_class,
        topk_frequency=topk_frequency,
        target_mode=target_mode,
        only_correct=only_correct,
        prob_threshold=prob_threshold,
        n_samples=n_samples,
    )


def run_integrated_gradients(
    model,
    loader,
    gene_names,
    num_classes,
    device,
    outdir,
    baseline_mode: str = "median",
    baseline_gene_values: Optional[torch.Tensor] = None,
    max_per_class: int = 300,
    topk_frequency: int = 20,
    target_mode: str = "pred",
    only_correct: bool = True,
    prob_threshold: float = 0.6,
    ig_steps: int = 64,
):
    return explain_feature_method(
        method_name="integrated_gradients",
        method_obj=IntegratedGradients,
        loader=loader,
        model=model,
        gene_names=gene_names,
        num_classes=num_classes,
        device=device,
        outdir=outdir,
        baseline_mode=baseline_mode,
        baseline_gene_values=baseline_gene_values,
        max_per_class=max_per_class,
        topk_frequency=topk_frequency,
        target_mode=target_mode,
        only_correct=only_correct,
        prob_threshold=prob_threshold,
        ig_steps=ig_steps,
    )


def run_saliency(
    model,
    loader,
    gene_names,
    num_classes,
    device,
    outdir,
    max_per_class: int = 300,
    topk_frequency: int = 20,
    target_mode: str = "pred",
    only_correct: bool = True,
    prob_threshold: float = 0.6,
):
    return explain_feature_method(
        method_name="saliency",
        method_obj=Saliency,
        loader=loader,
        model=model,
        gene_names=gene_names,
        num_classes=num_classes,
        device=device,
        outdir=outdir,
        baseline_mode="none",
        baseline_gene_values=None,
        max_per_class=max_per_class,
        topk_frequency=topk_frequency,
        target_mode=target_mode,
        only_correct=only_correct,
        prob_threshold=prob_threshold,
    )

def prune_graph_topk_edges(data, top_k_edges: Optional[int] = None):
    if top_k_edges is None:
        return data.x, data.edge_index, data.edge_weight

    num_edges = data.edge_index.size(1)
    if top_k_edges >= num_edges:
        return data.x, data.edge_index, data.edge_weight

    ew = data.edge_weight
    if ew is None:
        raise ValueError("edge_weight is required for top-k edge pruning")

    top_idx = torch.topk(torch.abs(ew), k=top_k_edges).indices
    edge_index_small = data.edge_index[:, top_idx]
    edge_weight_small = ew[top_idx]

    return data.x, edge_index_small, edge_weight_small

def run_gnnexplainer(
    model,
    loader,
    gene_names,
    num_classes,
    device,
    outdir,
    gmt_path: Path,
    epochs=150,
    max_per_class=80,
    keep_only_pathway: Optional[str] = None,
    top_k_edges: Optional[int] = 10000,
    
):
    outdir.mkdir(parents=True, exist_ok=True)
    pathways = load_gmt(gmt_path)
    if keep_only_pathway:
        if keep_only_pathway not in pathways:
            raise ValueError(f"Pathway {keep_only_pathway} not found in {gmt_path}")
        pathways = {keep_only_pathway: pathways[keep_only_pathway]}

    gene_to_idx = {g: i for i, g in enumerate(gene_names)}
    sums = [np.zeros(len(gene_names), dtype=np.float64) for _ in range(num_classes)]
    counts = [0] * num_classes

    explainer = Explainer(
        model=model,
        algorithm=GNNExplainer(epochs=epochs),
        explanation_type="model",
        model_config=ModelConfig(
            mode="multiclass_classification",
            task_level="graph",
            return_type="raw",
        ),
        node_mask_type="attributes",
        edge_mask_type="object",
    )

    #per_graph_dir = outdir / "per_graph_masks"
    #per_graph_dir.mkdir(parents=True, exist_ok=True)

    for data in loader:
        data = data.to(device)
        y = int(data.y.item())
        if counts[y] >= max_per_class:
            continue

        #batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
        x_in, edge_index_in, edge_weight_in = prune_graph_topk_edges(
            data, top_k_edges=top_k_edges
        )

        batch = torch.zeros(x_in.size(0), dtype=torch.long, device=device)
        explanation = explainer(
            #x=data.x,
            #edge_index=data.edge_index,
            x=x_in,
            edge_index=edge_index_in,
            batch=batch,
            #edge_weight=data.edge_weight,
            #target=y,
            edge_weight=edge_weight_in,
        )

        node_mask = explanation.node_mask
        if node_mask is None:
            continue

        nm = node_mask.detach().cpu().numpy()
        node_score = np.abs(nm).sum(axis=1) if nm.ndim == 2 else np.abs(nm)
        sums[y] += node_score
        counts[y] += 1

        del explanation
        if torch.cuda.is_available(): 
            torch.cuda.empty_cache()
        sid = getattr(data, "sample_id", f"graph_{counts[y]}")
        '''torch.save(
            {
                "sample_id": str(sid),
                "true_class": y,
                "node_mask": explanation.node_mask.detach().cpu(),
                "edge_mask": explanation.edge_mask.detach().cpu() if explanation.edge_mask is not None else None,
            },
            per_graph_dir / f"{sid}_class{y}.pt",
        )'''

    results = {}
    for c in range(num_classes):
        if counts[c] == 0:
            results[str(c)] = []
            continue
        mean_node = sums[c] / counts[c]
        pw_scores = []
        for pw, genes in pathways.items():
            idxs = [gene_to_idx[g] for g in genes if g in gene_to_idx]
            if not idxs:
                continue
            pw_scores.append((pw, float(mean_node[idxs].sum())))
        pw_scores.sort(key=lambda x: x[1], reverse=True)
        results[str(c)] = pw_scores[:50]

    save_json(results, outdir / "top_pathways_per_class_gnnexplainer.json")
    with (outdir / "top_pathways_per_class_gnnexplainer.tsv").open("w") as f:
        f.write("class\trank\tpathway\tscore\tgraphs_used\n")
        for c in range(num_classes):
            for r, (pw, sc) in enumerate(results.get(str(c), []), start=1):
                f.write(f"{c}\t{r}\t{pw}\t{sc}\t{counts[c]}\n")

    print("[GNNExplainer] graphs used per class:", counts)
    #print("[GNNExplainer] per-graph masks in:", per_graph_dir)
    return results


def build_gene_baseline_from_gex(gex: pd.DataFrame, gene_names: List[str], mode: str) -> Optional[torch.Tensor]:
    if mode not in {"mean", "median", "zero"}:
        return None

    aligned = gex.reindex(gene_names)
    if mode == "mean":
        vals = aligned.mean(axis=1).fillna(0.0).to_numpy(dtype=np.float32)
    elif mode == "median":
        vals = aligned.median(axis=1).fillna(0.0).to_numpy(dtype=np.float32)
    else:
        vals = np.zeros(len(gene_names), dtype=np.float32)
    return torch.from_numpy(vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--gene_names", type=str, required=True)
    ap.add_argument("--gex_tsv", type=str, required=True)
    ap.add_argument("--labels_json", type=str, required=True)
    ap.add_argument("--edges_npz_dir", type=str, required=True)
    ap.add_argument("--num_classes", type=int, required=True)

    ap.add_argument("--outdir", type=str, default="explain_outputs")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--target_mode", type=str, default="pred", choices=["pred", "true"])
    ap.add_argument("--only_correct", action="store_true", default=True)
    ap.add_argument("--allow_incorrect", action="store_true")
    ap.add_argument("--prob_threshold", type=float, default=0.6)
    ap.add_argument("--topk_frequency", type=int, default=20)
    ap.add_argument("--baseline_mode", type=str, default="median", choices=["zero", "mean", "median"])

    ap.add_argument("--run_shap_like", action="store_true")
    ap.add_argument("--shap_samples", type=int, default=512)
    ap.add_argument("--shap_max_per_class", type=int, default=300)

    ap.add_argument("--run_integrated_gradients", action="store_true")
    ap.add_argument("--ig_steps", type=int, default=64)
    ap.add_argument("--ig_max_per_class", type=int, default=300)

    ap.add_argument("--run_saliency", action="store_true")
    ap.add_argument("--saliency_max_per_class", type=int, default=300)

    ap.add_argument("--run_gnnexplainer", action="store_true")
    ap.add_argument("--gmt", type=str, default=None)
    ap.add_argument("--gnnexp_epochs", type=int, default=200)
    ap.add_argument("--gnnexp_max_per_class", type=int, default=80)
    ap.add_argument("--keep_only_pathway", type=str, default="")
    ap.add_argument("--gnnexplainer_top_k_edges", type=int, default=10000)
    
    args = ap.parse_args()
    if args.allow_incorrect:
        args.only_correct = False

    set_seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gene_names = json.loads(Path(args.gene_names).read_text())
    labels_map = json.loads(Path(args.labels_json).read_text())

    print("[load] GEX:", args.gex_tsv)
    gex = pd.read_csv(args.gex_tsv, sep="\t", index_col=0)
    gex.columns = gex.columns.astype(str)
    if DEBUG:
        print("len(gene_names):", len(gene_names))
        
        print("NaN in gex:", gex.isna().any().any())
        print("Inf in gex:", (~gex.replace([float("inf"), float("-inf")], pd.NA).notna()).any().any())
        print("Rows with NaN:", gex.isna().any(axis=1).sum())
    valid_samples = set(gex.columns)
    missing = [s for s in labels_map if s not in valid_samples]
    if missing:
        print(f"[warning] Removing {len(missing)} samples not present in GEX. Example: {missing[:5]}")

    labels_map = {k: v for k, v in labels_map.items() if k in valid_samples}
    sample_ids = sorted(labels_map.keys())

    model, ckpt = load_model_from_ckpt(Path(args.ckpt), device=args.device)

    ds = LionessGraphDataset(
        sample_ids=sample_ids,
        labels_map=labels_map,
        gene_names=gene_names,
        gex_df=gex,
        edges_npz_dir=Path(args.edges_npz_dir),
    )
    
    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=args.num_workers)

    baseline_gene_values = build_gene_baseline_from_gex(gex, gene_names, args.baseline_mode)
    #### DEBUG SHAP
    
    if DEBUG2:
        num_classes=args.num_classes
        seen_ids = set()
        dup_count = 0
        class_seen = {c: set() for c in range(num_classes)}

        for data in loader:
            sid = str(getattr(data, "sample_id", "NA"))
            y = int(data.y.item())

            if sid in seen_ids:
                dup_count += 1
            seen_ids.add(sid)
            class_seen[y].add(sid)

        print("unique samples total:", len(seen_ids))
        print("duplicates encountered:", dup_count)
        for c in range(num_classes):
            print(f"class {c} unique samples:", len(class_seen[c]))


        labels_map = json.loads(Path(args.labels_json).read_text())
        cnt = Counter(labels_map.values())
        print("label counts from labels_json:", cnt)
    
    ####END DEBUG

    save_json(
        {
            "ckpt": args.ckpt,
            "gene_names": args.gene_names,
            "gex_tsv": args.gex_tsv,
            "labels_json": args.labels_json,
            "edges_npz_dir": args.edges_npz_dir,
            "target_mode": args.target_mode,
            "only_correct": args.only_correct,
            "prob_threshold": args.prob_threshold,
            "topk_frequency": args.topk_frequency,
            "baseline_mode": args.baseline_mode,
        },
        outdir / "explain_run_meta.json",
    )

    if args.run_shap_like:
        run_shap_like(
            model=model,
            loader=loader,
            gene_names=gene_names,
            num_classes=args.num_classes,
            device=args.device,
            outdir=outdir / "shap_like",
            baseline_mode=args.baseline_mode,
            baseline_gene_values=baseline_gene_values,
            n_samples=args.shap_samples,
            max_per_class=args.shap_max_per_class,
            topk_frequency=args.topk_frequency,
            target_mode=args.target_mode,
            only_correct=args.only_correct,
            prob_threshold=args.prob_threshold,
        )

    if args.run_integrated_gradients:
        run_integrated_gradients(
            model=model,
            loader=loader,
            gene_names=gene_names,
            num_classes=args.num_classes,
            device=args.device,
            outdir=outdir / "integrated_gradients",
            baseline_mode=args.baseline_mode,
            baseline_gene_values=baseline_gene_values,
            max_per_class=args.ig_max_per_class,
            topk_frequency=args.topk_frequency,
            target_mode=args.target_mode,
            only_correct=args.only_correct,
            prob_threshold=args.prob_threshold,
            ig_steps=args.ig_steps,
        )

    if args.run_saliency:
        run_saliency(
            model=model,
            loader=loader,
            gene_names=gene_names,
            num_classes=args.num_classes,
            device=args.device,
            outdir=outdir / "saliency",
            max_per_class=args.saliency_max_per_class,
            topk_frequency=args.topk_frequency,
            target_mode=args.target_mode,
            only_correct=args.only_correct,
            prob_threshold=args.prob_threshold,
        )

    if args.run_gnnexplainer:
        if args.gmt is None:
            raise ValueError("--gmt required for GNNExplainer pathway ranking")
        run_gnnexplainer(
            model=model,
            loader=loader,
            gene_names=gene_names,
            num_classes=args.num_classes,
            device=args.device,
            outdir=outdir / "gnnexplainer",
            gmt_path=Path(args.gmt),
            epochs=args.gnnexp_epochs,
            max_per_class=args.gnnexp_max_per_class,
            keep_only_pathway=args.keep_only_pathway,
            top_k_edges=args.gnnexplainer_top_k_edges,
        )

    print("Done. Outputs:", outdir.resolve())


if __name__ == "__main__":
    main()
