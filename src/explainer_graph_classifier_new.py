#!/usr/bin/env python3
import argparse
import gc
import json
import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients, Saliency, ShapleyValueSampling
from torch_geometric.explain import Explainer, GNNExplainer
from torch_geometric.explain.config import ModelConfig

from graph_csv_lazy_list import LazyGraphList
from utils_multiclass import create_Graph_from_Lioness_with_expr_final
from GNN_classificators import GCN2GraphClassifier


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_labels(labels_path: str) -> dict:
    with open(labels_path, "r") as f:
        return json.load(f)


def topk(names, scores, k=50):
    idx = np.argsort(-scores)[:k]
    return [(names[i], float(scores[i])) for i in idx]


def write_feature_outputs(method_name: str, results: dict, outdir: Path):
    save_json(results, outdir / f"summary_{method_name}.json")

    for field in [
        "top_genes_abs_mean",
        "top_genes_signed_mean",
        "top_genes_abs_var",
        "top_genes_signed_var",
        "top_gene_frequency",
    ]:
        with (outdir / f"{field}_{method_name}.tsv").open("w") as f:
            f.write("class\trank\tgene\tscore_or_count\tgraphs_used\n")
            for c, cdict in results.items():
                graphs_used = cdict["graphs_used"]
                rows = cdict.get(field, [])
                for r, (gene, score) in enumerate(rows, start=1):
                    f.write(f"{c}\t{r}\t{gene}\t{score}\t{graphs_used}\n")


def load_gmt(gmt_path: Path):
    pathways = {}
    with gmt_path.open("r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            pw = parts[0]
            genes = [g for g in parts[2:] if g]
            pathways[pw] = genes
    return pathways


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


def load_model_from_ckpt(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_class = ckpt.get("model_class", None)
    model_kwargs = ckpt.get("model_kwargs", None)
    state_dict = ckpt.get("model_state_dict", None)

    if model_class != "GCN2GraphClassifier":
        raise ValueError(f"Unsupported model_class in checkpoint: {model_class}")
    if model_kwargs is None or state_dict is None:
        raise ValueError("Checkpoint missing model_kwargs or model_state_dict")

    model = GCN2GraphClassifier(**model_kwargs)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_graph(model, data, device: str):
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    edge_weight = data.edge_weight.to(device) if getattr(data, "edge_weight", None) is not None else None
    batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

    if torch.isnan(x).any() or torch.isinf(x).any():
        raise ValueError(f"NaN/Inf found in x for case_id={getattr(data, 'case_id', 'NA')}")
    if edge_weight is not None and (torch.isnan(edge_weight).any() or torch.isinf(edge_weight).any()):
        raise ValueError(f"NaN/Inf found in edge_weight for case_id={getattr(data, 'case_id', 'NA')}")

    out = model(x, edge_index, batch, edge_weight=edge_weight)
    if torch.isnan(out).any() or torch.isinf(out).any():
        raise ValueError(f"Model output contains NaN/Inf for case_id={getattr(data, 'case_id', 'NA')}")

    probs = F.softmax(out, dim=1)
    pred = int(probs.argmax(dim=1).item())
    pred_prob = float(probs[0, pred].item())
    true_class = int(data.y.item())
    true_prob = float(probs[0, true_class].item())

    return out, probs, pred, pred_prob, true_prob


@torch.no_grad()
def should_explain_graph(
    model,
    data,
    device: str,
    target_mode: str = "pred",
    only_correct: bool = True,
    prob_threshold: float = 0.0,
):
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
        "logits": out.detach().cpu().numpy().reshape(-1).tolist(),
        "probs": probs.detach().cpu().numpy().reshape(-1).tolist(),
    }
    return keep, meta


def build_global_baseline_from_gex(gex_df: pd.DataFrame, mode: str) -> Optional[pd.Series]:
    if mode == "zero":
        return None
    if mode == "mean":
        vals = gex_df.mean(axis=1)
    elif mode == "median":
        vals = gex_df.median(axis=1)
    else:
        raise ValueError(f"Unknown baseline_mode: {mode}")
    vals = vals.astype(np.float32)
    vals = vals.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return vals


def build_lazy_dataset_from_training_pipeline(
    parquet_dir: str,
    gex_tsv: str,
    labels_json: str,
    fold_meta_json: Optional[str] = None,
    split: Optional[str] = None,
):
    parquet_dir = Path(parquet_dir)

    gex = pd.read_csv(gex_tsv, sep="\t", index_col=0)
    gex.index = gex.index.astype(str)
    gex.columns = gex.columns.astype(str)

    labels = load_labels(labels_json)
    print(f"tot labels loaded: {len(labels)}")

    files = list(parquet_dir.glob("*_lioness.parquet"))
    print(f"tot files loaded: {len(files)}")

    files = [p for p in files if p.stem.split("_")[0] in labels]
    print(f"files with labels: {len(files)}")

    if fold_meta_json is not None and split is not None:
        meta = json.loads(Path(fold_meta_json).read_text())
        if split == "train":
            keep_ids = set(meta["train_sample_ids"])
        elif split == "test":
            keep_ids = set(meta["test_sample_ids"])
        else:
            raise ValueError(f"split must be 'train' or 'test', got {split}")
        files = [p for p in files if p.stem.split("_")[0] in keep_ids]
        print(f"files kept for split='{split}': {len(files)}")

    def my_create_graph_fn(df, case_id: str):
        return create_Graph_from_Lioness_with_expr_final(
            df=df,
            case_id=case_id,
            expr_df=gex,
            force_threshold=0.0,
            global_mean=0.4701047338956614,
            global_std=2.1721654950490605,
        )

    dataset = LazyGraphList(
        files=files,
        labels=labels,
        create_graph_fn=my_create_graph_fn,
    )
    return dataset, gex, labels


def explain_feature_method(
    method_name: str,
    method_obj,
    dataset,
    model,
    num_classes,
    device,
    outdir: Path,
    baseline_mode: str,
    global_baseline_values: Optional[pd.Series],
    max_per_class: int,
    topk_frequency: int,
    target_mode: str,
    only_correct: bool,
    prob_threshold: float,
    n_samples: int = 64,
    ig_steps: int = 64,
):
    outdir.mkdir(parents=True, exist_ok=True)
    per_graph_dir = outdir / "per_graph_attributions"
    per_graph_dir.mkdir(parents=True, exist_ok=True)

    abs_sum = [Counter() for _ in range(num_classes)]
    signed_sum = [Counter() for _ in range(num_classes)]
    abs_sumsq = [Counter() for _ in range(num_classes)]
    signed_sumsq = [Counter() for _ in range(num_classes)]
    freq = [Counter() for _ in range(num_classes)]
    counts = [0] * num_classes

    skipped_low_conf = 0
    skipped_wrong = 0
    skipped_quota = 0

    kept_true = Counter()
    kept_pred = Counter()
    seen_ids = set()
    dup_count = 0

    for data in dataset:
        data = data.to(device)
        y = int(data.y.item())

        if counts[y] >= max_per_class:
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

        sid = str(getattr(data, "case_id", f"graph_{counts[y]}"))

        if sid in seen_ids:
            dup_count += 1
        seen_ids.add(sid)

        kept_true[y] += 1
        kept_pred[int(meta["pred_class"])] += 1

        print(
            "KEPT", sid,
            "y=", y,
            "pred=", int(meta["pred_class"]),
            "target=", int(meta["target_class"]),
            "p=", float(meta["target_prob"]),
            flush=True,
        )

        x_graph = data.x.clone().detach()
        num_nodes = x_graph.size(0)

        if x_graph.dim() != 2 or x_graph.size(1) != 1:
            raise ValueError(f"Expected data.x shape [N,1], got {tuple(x_graph.shape)}")

        if not hasattr(data, "gene_names"):
            raise ValueError(
                "data.gene_names is missing. Add `data.gene_names = tuple(map(str, unique_genes))` "
                "inside create_Graph_from_Lioness_with_expr_final."
            )

        local_gene_names = list(data.gene_names)

        batch = torch.zeros(num_nodes, dtype=torch.long, device=device)
        edge_index = data.edge_index
        edge_weight = data.edge_weight
        target_class = int(meta["target_class"])

        x = x_graph.view(1, num_nodes).requires_grad_(True)

        if global_baseline_values is not None:
            baseline_vals = global_baseline_values.reindex(local_gene_names).fillna(0.0).to_numpy(dtype=np.float32)
            baseline_graph = torch.from_numpy(baseline_vals).to(x_graph.device).view(-1, 1)
        else:
            baseline_graph = torch.zeros_like(x_graph)

        baseline = baseline_graph.view(1, num_nodes)

        def forward_x(x_in):
            if x_in.dim() != 2:
                raise ValueError(f"Unexpected x_in shape: {tuple(x_in.shape)}")

            batch_size = x_in.size(0)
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

        print(f"[{method_name}] START attr for sid={sid} y={y} x.shape={tuple(x.shape)}", flush=True)
        t0 = time.time()

        if method_name == "shap_like":
            attr = method_obj(forward_x).attribute(x, baselines=baseline, n_samples=n_samples)
        elif method_name == "integrated_gradients":
            attr = method_obj(forward_x).attribute(x, baselines=baseline, n_steps=ig_steps)
        elif method_name == "saliency":
            attr = method_obj(forward_x).attribute(x, abs=False)
        else:
            raise ValueError(f"Unknown method_name {method_name}")

        print(f"[{method_name}] END attr for sid={sid} took {time.time() - t0:.2f}s", flush=True)
        print("attr.shape:", tuple(attr.shape), flush=True)
        print("attr min/max:", float(attr.min().item()), float(attr.max().item()), flush=True)

        a = attr.detach().cpu().numpy()
        if a.ndim == 2 and a.shape[0] == 1:
            a = a[0]
        elif a.ndim == 3 and a.shape[0] == 1 and a.shape[2] == 1:
            a = a[0, :, 0]
        else:
            raise ValueError(f"Unexpected attr shape: {a.shape}")

        signed_scores = a.astype(np.float64)
        abs_scores = np.abs(signed_scores)

        for gene, s_signed, s_abs in zip(local_gene_names, signed_scores, abs_scores):
            signed_sum[y][gene] += float(s_signed)
            abs_sum[y][gene] += float(s_abs)
            signed_sumsq[y][gene] += float(s_signed ** 2)
            abs_sumsq[y][gene] += float(s_abs ** 2)

        top_idx = np.argsort(-abs_scores)[:topk_frequency]
        for i in top_idx:
            freq[y][local_gene_names[i]] += 1

        counts[y] += 1

        torch.save(
            {
                "sample_id": sid,
                "true_class": y,
                "pred_class": int(meta["pred_class"]),
                "target_class": target_class,
                "pred_prob": float(meta["pred_prob"]),
                "true_prob": float(meta["true_prob"]),
                "target_prob": float(meta["target_prob"]),
                "baseline_mode": baseline_mode,
                "gene_names": local_gene_names,
                "attr": attr.detach().cpu(),
                "node_signed_score": torch.from_numpy(signed_scores.astype(np.float32)),
                "node_abs_score": torch.from_numpy(abs_scores.astype(np.float32)),
            },
            per_graph_dir / f"{sid}_class{y}.pt",
        )

        del attr, x, x_graph, data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = {}
    for c in range(num_classes):
        n = counts[c]
        if n == 0:
            results[str(c)] = {
                "graphs_used": 0,
                "top_genes_abs_mean": [],
                "top_genes_signed_mean": [],
                "top_genes_abs_var": [],
                "top_genes_signed_var": [],
                "top_gene_frequency": [],
            }
            continue

        genes = sorted(abs_sum[c].keys())
        abs_mean = np.array([abs_sum[c][g] / n for g in genes], dtype=np.float64)
        signed_mean = np.array([signed_sum[c][g] / n for g in genes], dtype=np.float64)
        abs_var = np.array([max(abs_sumsq[c][g] / n - (abs_sum[c][g] / n) ** 2, 0.0) for g in genes], dtype=np.float64)
        signed_var = np.array([max(signed_sumsq[c][g] / n - (signed_sum[c][g] / n) ** 2, 0.0) for g in genes], dtype=np.float64)

        results[str(c)] = {
            "graphs_used": n,
            "top_genes_abs_mean": topk(genes, abs_mean, 50),
            "top_genes_signed_mean": topk(genes, np.abs(signed_mean), 50),
            "top_genes_abs_var": topk(genes, abs_var, 50),
            "top_genes_signed_var": topk(genes, signed_var, 50),
            "top_gene_frequency": freq[c].most_common(50),
        }

    save_json(
        {
            "method": method_name,
            "counts": counts,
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

    print(f"[{method_name}] graphs used per class:", counts)
    print(f"[{method_name}] kept_true_classes:", dict(kept_true))
    print(f"[{method_name}] kept_pred_classes:", dict(kept_pred))
    print(f"[{method_name}] unique_sample_ids:", len(seen_ids))
    print(f"[{method_name}] duplicate_sample_ids_seen:", dup_count)
    print(f"[{method_name}] skipped_wrong={skipped_wrong} skipped_low_conf={skipped_low_conf} skipped_quota={skipped_quota}")
    return results


def run_shap_like(**kwargs):
    return explain_feature_method(method_name="shap_like", method_obj=ShapleyValueSampling, **kwargs)


def run_integrated_gradients(**kwargs):
    return explain_feature_method(method_name="integrated_gradients", method_obj=IntegratedGradients, **kwargs)


def run_saliency(**kwargs):
    return explain_feature_method(method_name="saliency", method_obj=Saliency, **kwargs)


def run_gnnexplainer(
    model,
    dataset,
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

    counts = [0] * num_classes
    pathway_sums = [Counter() for _ in range(num_classes)]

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

    for data in dataset:
        data = data.to(device)
        y = int(data.y.item())
        if counts[y] >= max_per_class:
            continue

        if not hasattr(data, "gene_names"):
            raise ValueError(
                "data.gene_names is missing. Add `data.gene_names = tuple(map(str, unique_genes))` "
                "inside create_Graph_from_Lioness_with_expr_final."
            )

        x_in, edge_index_in, edge_weight_in = prune_graph_topk_edges(
            data, top_k_edges=top_k_edges
        )

        batch = torch.zeros(x_in.size(0), dtype=torch.long, device=device)

        explanation = explainer(
            x=x_in,
            edge_index=edge_index_in,
            batch=batch,
            edge_weight=edge_weight_in,
        )

        node_mask = explanation.node_mask
        if node_mask is None:
            continue

        nm = node_mask.detach().cpu().numpy()
        node_score = np.abs(nm).sum(axis=1) if nm.ndim == 2 else np.abs(nm)

        local_gene_names = list(data.gene_names)
        if len(local_gene_names) != len(node_score):
            raise ValueError(
                f"Mismatch between local_gene_names ({len(local_gene_names)}) "
                f"and node_score ({len(node_score)})"
            )

        local_gene_to_score = {g: float(s) for g, s in zip(local_gene_names, node_score)}

        for pw, genes in pathways.items():
            pw_genes = [g for g in genes if g in local_gene_to_score]
            if not pw_genes:
                continue
            pw_score = sum(local_gene_to_score[g] for g in pw_genes)
            pathway_sums[y][pw] += pw_score

        counts[y] += 1

        del explanation
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results = {}
    for c in range(num_classes):
        if counts[c] == 0:
            results[str(c)] = []
            continue

        pw_scores = []
        for pw, s in pathway_sums[c].items():
            pw_scores.append((pw, float(s / counts[c])))

        pw_scores.sort(key=lambda x: x[1], reverse=True)
        results[str(c)] = pw_scores[:50]

    save_json(results, outdir / "top_pathways_per_class_gnnexplainer.json")
    with (outdir / "top_pathways_per_class_gnnexplainer.tsv").open("w") as f:
        f.write("class\trank\tpathway\tscore\tgraphs_used\n")
        for c in range(num_classes):
            for r, (pw, sc) in enumerate(results.get(str(c), []), start=1):
                f.write(f"{c}\t{r}\t{pw}\t{sc}\t{counts[c]}\n")

    print("[GNNExplainer] graphs used per class:", counts)
    return results


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--gex_tsv", type=str, required=True)
    ap.add_argument("--labels_json", type=str, required=True)

    ap.add_argument("--fold_meta_json", type=str, default=None)
    ap.add_argument("--split", type=str, default="test", choices=["train", "test", "all"])

    ap.add_argument("--num_classes", type=int, required=True)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--outdir", type=str, required=True)

    ap.add_argument("--target_mode", type=str, default="pred", choices=["pred", "true"])
    ap.add_argument("--only_correct", action="store_true", default=False)
    ap.add_argument("--allow_incorrect", action="store_true")
    ap.add_argument("--prob_threshold", type=float, default=0.0)
    ap.add_argument("--topk_frequency", type=int, default=20)
    ap.add_argument("--baseline_mode", type=str, default="median", choices=["zero", "mean", "median"])

    ap.add_argument("--run_shap_like", action="store_true")
    ap.add_argument("--shap_samples", type=int, default=64)
    ap.add_argument("--shap_max_per_class", type=int, default=50)

    ap.add_argument("--run_integrated_gradients", action="store_true")
    ap.add_argument("--ig_steps", type=int, default=64)
    ap.add_argument("--ig_max_per_class", type=int, default=50)

    ap.add_argument("--run_saliency", action="store_true")
    ap.add_argument("--saliency_max_per_class", type=int, default=50)

    ap.add_argument("--run_gnnexplainer", action="store_true")
    ap.add_argument("--gmt", type=str, default=None)
    ap.add_argument("--gnnexp_epochs", type=int, default=150)
    ap.add_argument("--gnnexp_max_per_class", type=int, default=80)
    ap.add_argument("--keep_only_pathway", type=str, default=None)
    ap.add_argument("--gnnexplainer_top_k_edges", type=int, default=10000)

    args = ap.parse_args()

    if args.allow_incorrect:
        args.only_correct = False

    split = None if args.split == "all" else args.split

    print("[load] GEX:", args.gex_tsv)
    dataset, gex, labels = build_lazy_dataset_from_training_pipeline(
        parquet_dir=args.parquet_dir,
        gex_tsv=args.gex_tsv,
        labels_json=args.labels_json,
        fold_meta_json=args.fold_meta_json,
        split=split,
    )

    files = getattr(dataset, "files", [])
    unique_ids = set(p.stem.split("_")[0] for p in files)
    print("unique samples total:", len(unique_ids))
    print("duplicates encountered:", len(files) - len(unique_ids))
    label_counts = Counter(labels[p.stem.split("_")[0]] for p in files)
    print("label counts from labels_json:", label_counts)

    global_baseline_values = build_global_baseline_from_gex(gex, args.baseline_mode)

    model, ckpt = load_model_from_ckpt(Path(args.ckpt), device=args.device)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    save_json(
        {
            "ckpt": args.ckpt,
            "parquet_dir": args.parquet_dir,
            "gex_tsv": args.gex_tsv,
            "labels_json": args.labels_json,
            "fold_meta_json": args.fold_meta_json,
            "split": split,
            "target_mode": args.target_mode,
            "only_correct": args.only_correct,
            "prob_threshold": args.prob_threshold,
            "topk_frequency": args.topk_frequency,
            "baseline_mode": args.baseline_mode,
            "run_gnnexplainer": args.run_gnnexplainer,
            "gmt": args.gmt,
            "gnnexp_epochs": args.gnnexp_epochs,
            "gnnexp_max_per_class": args.gnnexp_max_per_class,
            "keep_only_pathway": args.keep_only_pathway,
            "gnnexplainer_top_k_edges": args.gnnexplainer_top_k_edges,
            "checkpoint_metrics": ckpt.get("metrics", {}),
            "checkpoint_model_class": ckpt.get("model_class"),
            "checkpoint_model_kwargs": ckpt.get("model_kwargs"),
        },
        outdir / "explain_run_meta.json",
    )

    if args.run_shap_like:
        run_shap_like(
            dataset=dataset,
            model=model,
            num_classes=args.num_classes,
            device=args.device,
            outdir=outdir / "shap_like",
            baseline_mode=args.baseline_mode,
            global_baseline_values=global_baseline_values,
            max_per_class=args.shap_max_per_class,
            topk_frequency=args.topk_frequency,
            target_mode=args.target_mode,
            only_correct=args.only_correct,
            prob_threshold=args.prob_threshold,
            n_samples=args.shap_samples,
        )

    if args.run_integrated_gradients:
        run_integrated_gradients(
            dataset=dataset,
            model=model,
            num_classes=args.num_classes,
            device=args.device,
            outdir=outdir / "integrated_gradients",
            baseline_mode=args.baseline_mode,
            global_baseline_values=global_baseline_values,
            max_per_class=args.ig_max_per_class,
            topk_frequency=args.topk_frequency,
            target_mode=args.target_mode,
            only_correct=args.only_correct,
            prob_threshold=args.prob_threshold,
            ig_steps=args.ig_steps,
        )

    if args.run_saliency:
        run_saliency(
            dataset=dataset,
            model=model,
            num_classes=args.num_classes,
            device=args.device,
            outdir=outdir / "saliency",
            baseline_mode=args.baseline_mode,
            global_baseline_values=global_baseline_values,
            max_per_class=args.saliency_max_per_class,
            topk_frequency=args.topk_frequency,
            target_mode=args.target_mode,
            only_correct=args.only_correct,
            prob_threshold=args.prob_threshold,
        )

    if args.run_gnnexplainer:
        if args.gmt is None:
            raise ValueError("--gmt is required when --run_gnnexplainer is set")

        run_gnnexplainer(
            model=model,
            dataset=dataset,
            num_classes=args.num_classes,
            device=args.device,
            outdir=outdir / "gnnexplainer",
            gmt_path=Path(args.gmt),
            epochs=args.gnnexp_epochs,
            max_per_class=args.gnnexp_max_per_class,
            keep_only_pathway=args.keep_only_pathway,
            top_k_edges=args.gnnexplainer_top_k_edges,
        )


if __name__ == "__main__":
    main()