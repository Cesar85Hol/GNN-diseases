import argparse
import json
from pathlib import Path

import numpy as np
import torch

from captum.attr import IntegratedGradients, Saliency
from sklearn.model_selection import StratifiedKFold

def _json_safe(o):
    # pandas objects
    try:
        import pandas as pd
        if isinstance(o, (pd.Series, pd.Index)):
            return o.tolist()
    except Exception:
        pass

    # numpy types
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()

    # torch tensors
    if torch.is_tensor(o):
        return o.detach().cpu().tolist()

    # fallback
    return str(o)

def _node_logit(model, x, edge_index, node_idx: int, class_idx: int):
    out = model(x, edge_index)  # [N,C]
    return out[node_idx, class_idx]


def explain_genes_for_patient(
    model,
    data,
    node_idx: int,
    gene_names=None,
    target_class: int = None,
    method: str = "ig",
    n_steps: int = 50,
    top_k: int = 30,
    abs_attr: bool = True,
    baseline: str = "zero",
    device: str = "cpu",
):
    model = model.to(device).eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)

    N, F = x.shape
    if gene_names is None:
        gene_names = [f"gene_{i}" for i in range(F)]
    assert len(gene_names) == F, "gene_names must match num_features (F)."

    with torch.no_grad():
        logits = model(x, edge_index)
        pred_class = int(logits[node_idx].argmax().item())

    if target_class is None:
        target_class = pred_class

    # Baseline for IG
    if baseline == "zero":
        x0 = torch.zeros_like(x)
    elif baseline == "mean":
        x0 = x.mean(dim=0, keepdim=True).repeat(N, 1)
    else:
        raise ValueError("baseline must be 'zero' or 'mean'")

    def forward_fn(x_in):
        out = model(x_in, edge_index)          # [N,C]
        val = out[node_idx, target_class]      # 0-dim
        return val.unsqueeze(0)                # shape (1,)
    
    x = x.clone().detach().requires_grad_(True)
    x0 = x0.clone().detach()
    
    if method == "ig":
        explainer = IntegratedGradients(forward_fn)
        attr = explainer.attribute(x, baselines=x0, n_steps=n_steps)  # [N,F]
    elif method == "saliency":
        explainer = Saliency(forward_fn)
        attr = explainer.attribute(x)  # [N,F]
    else:
        raise ValueError("method must be 'ig' or 'saliency'")

    a = attr[node_idx].detach().cpu().numpy()  # [F]
    if abs_attr:
        a = np.abs(a)

    top_idx = np.argsort(-a)[:top_k]
    results = [(gene_names[i], float(a[i])) for i in top_idx]

    return {
        "node_idx": int(node_idx),
        "pred_class": int(pred_class),
        "target_class": int(target_class),
        "top_genes": results,
        "all_attributions": a,
    }


def global_gene_importance(
    model,
    data,
    node_indices,
    gene_names=None,
    per_class: bool = False,
    method: str = "ig",
    n_steps: int = 30,
    agg: str = "mean",
    abs_attr: bool = True,
    baseline: str = "zero",
    device: str = "cpu",
):
    model = model.to(device).eval()
    x = data.x.to(device)
    edge_index = data.edge_index.to(device)
    N, F = x.shape

    if gene_names is None:
        gene_names = [f"gene_{i}" for i in range(F)]
    assert len(gene_names) == F, "gene_names must match num_features (F)."

    # Baseline for IG
    if baseline == "zero":
        x0 = torch.zeros_like(x)
    elif baseline == "mean":
        x0 = x.mean(dim=0, keepdim=True).repeat(N, 1)
    else:
        raise ValueError("baseline must be 'zero' or 'mean'")

    with torch.no_grad():
        logits = model(x, edge_index)
        pred = logits.argmax(dim=1).detach().cpu().numpy()

    node_indices = list(map(int, node_indices))

    if per_class:
        acc = {}
    else:
        all_attr = []

    for node_idx in node_indices:
        target_class = int(pred[node_idx])

        def forward_fn(x_in):
            out = model(x_in, edge_index)
            val = out[node_idx, target_class]
            return val.unsqueeze(0)
        if method == "ig":
            explainer = IntegratedGradients(forward_fn)
            attr = explainer.attribute(x, baselines=x0, n_steps=n_steps)  # [N,F]
        elif method == "saliency":
            explainer = Saliency(forward_fn)
            attr = explainer.attribute(x)
        else:
            raise ValueError("method must be 'ig' or 'saliency'")

        a = attr[node_idx].detach().cpu().numpy()
        if abs_attr:
            a = np.abs(a)

        if per_class:
            acc.setdefault(target_class, []).append(a)
        else:
            all_attr.append(a)

    def _aggregate(A):
        A = np.stack(A, axis=0)  # [M,F]
        if agg == "mean":
            return A.mean(axis=0)
        if agg == "median":
            return np.median(A, axis=0)
        raise ValueError("agg must be 'mean' or 'median'")

    if per_class:
        out = {}
        for c, vecs in acc.items():
            g = _aggregate(vecs)
            order = np.argsort(-g)
            out[c] = [(gene_names[i], float(g[i])) for i in order]
        return out
    else:
        g = _aggregate(all_attr)
        order = np.argsort(-g)
        return [(gene_names[i], float(g[i])) for i in order]


def load_model_from_meta(meta_path: Path, device: str):
    meta = json.loads(meta_path.read_text())
    ckpt = torch.load(meta["checkpoint"], map_location=device, weights_only=False)

    model_class_name = ckpt["model_class"]
    model_kwargs = ckpt["model_kwargs"]
    state_dict = ckpt["model_state_dict"]

    # Adjust import if needed
    from GNN_classificators import GCNNet, GATNet, GraphSAGENet

    registry = {
        "GCNNet": GCNNet,
        "GATNet": GATNet,
        "SAGENet": GraphSAGENet,
    }
    if model_class_name not in registry:
        raise ValueError(
            f"Unknown model_class '{model_class_name}'. Available: {list(registry.keys())}. "
            "Add it to the registry in load_artifacts_and_explain.py."
        )

    model = registry[model_class_name](**model_kwargs).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, meta, ckpt


def get_fold_indices(y_np, n_folds, fold_id, seed=42):
    """Return (train_idx, test_idx) for 1-based fold_id."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros_like(y_np), y_np))
    if fold_id < 1 or fold_id > len(folds):
        raise ValueError(f"fold_id must be in [1, {len(folds)}]")
    tr, te = folds[fold_id - 1]
    return tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=str, required=True, help="Path to *_meta.json produced by save_for_explainability")
    ap.add_argument("--outdir", type=str, default="explain_outputs", help="Output folder")

    # Basic explain options
    ap.add_argument("--top_k_genes", type=int, default=30)
    ap.add_argument("--method", type=str, default="ig", choices=["ig", "saliency"])
    ap.add_argument("--baseline", type=str, default="zero", choices=["zero", "mean"])
    ap.add_argument("--ig_steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cpu")

    # Patient selection
    ap.add_argument("--patient_indices", type=str, default=None,
                    help="Comma-separated node indices to explain (overrides other selection)")
    ap.add_argument("--k_patients", type=int, default=5,
                    help="How many patients to explain individually (used when random selection applies)")

    # Test-fold mode
    ap.add_argument("--test_fold", action="store_true",
                    help="Select patients from the test split of a given StratifiedKFold fold")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--fold_id", type=int, default=1,
                    help="1-based fold id used when --test_fold is enabled")
    ap.add_argument("--only_correct_test", action="store_true",
                    help="When --test_fold, restrict explanations to correctly classified test nodes")
    ap.add_argument("--global_on_test", action="store_true",
                    help="When --test_fold, compute global gene ranking using test nodes only")

    # Global aggregation
    ap.add_argument("--global_n", type=int, default=200, help="How many patients to use for global gene ranking")
    ap.add_argument("--per_class", action="store_true", help="Also compute global rankings per predicted class")
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    meta_path = Path(args.meta)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    model, meta, ckpt = load_model_from_meta(meta_path, device=args.device)

    data = torch.load(meta["graph"], map_location=args.device, weights_only=False)
    x = data.x
    y = data.y

    gene_names = getattr(data, "feature_names", None)
    node_names = getattr(data, "node_names", None)

    N = x.size(0)
    F = x.size(1)

    # Predictions (for correctness filtering & target classes)
    model = model.to(args.device).eval()
    with torch.no_grad():
        logits = model(data.x.to(args.device), data.edge_index.to(args.device))
        pred = logits.argmax(dim=1).detach().cpu().numpy()
    y_np = y.detach().cpu().numpy() if y is not None else None

    # Determine candidate pool of patients
    candidate_pool = np.arange(N)

    if args.test_fold:
        if y_np is None:
            raise ValueError("--test_fold requires data.y labels to exist.")
        tr_idx, te_idx = get_fold_indices(y_np, args.n_folds, args.fold_id, seed=args.seed)
        candidate_pool = te_idx

        if args.only_correct_test:
            correct_mask = (pred[te_idx] == y_np[te_idx])
            candidate_pool = te_idx[correct_mask]

        if len(candidate_pool) == 0:
            raise RuntimeError("Candidate pool is empty (e.g., no correct test nodes). Disable --only_correct_test or change fold_id.")

    # Choose which patients to explain
    if args.patient_indices is not None:
        patient_indices = [int(t) for t in args.patient_indices.split(",") if t.strip() != ""]
    else:
        k = min(args.k_patients, len(candidate_pool))
        patient_indices = np.random.choice(candidate_pool, size=k, replace=False).tolist()

    # Global aggregation indices
    if args.test_fold and args.global_on_test:
        global_pool = candidate_pool
    else:
        global_pool = np.arange(N)

    global_k = min(args.global_n, len(global_pool))
    global_indices = np.random.choice(global_pool, size=global_k, replace=False).tolist()

    # ---- Explain selected patients
    patient_reports = []
    for node_idx in patient_indices:
        rep = explain_genes_for_patient(
            model=model,
            data=data,
            node_idx=int(node_idx),
            gene_names=gene_names,
            target_class=None,
            method=args.method,
            n_steps=args.ig_steps,
            top_k=args.top_k_genes,
            abs_attr=True,
            baseline=args.baseline,
            device=args.device,
        )

        rep["true_class"] = int(y[node_idx].item()) if y is not None else None
        rep["patient_name"] = str(node_names[node_idx]) if node_names is not None else f"patient_{node_idx}"
        rep["is_correct"] = bool(rep["pred_class"] == rep["true_class"]) if rep["true_class"] is not None else None
        patient_reports.append(rep)

    (outdir / "patient_gene_explanations.json").write_text(json.dumps(patient_reports, indent=2, default=_json_safe))
    with (outdir / "patient_gene_explanations.tsv").open("w") as f:
        f.write("patient\tnode_idx\ttrue_class\tpred_class\tis_correct\tgene\tscore\n")
        for rep in patient_reports:
            for gene, score in rep["top_genes"]:
                f.write(f"{rep['patient_name']}\t{rep['node_idx']}\t{rep['true_class']}\t"
                        f"{rep['pred_class']}\t{rep['is_correct']}\t{gene}\t{score}\n")

    # ---- Global gene importance
    global_rank = global_gene_importance(
        model=model,
        data=data,
        node_indices=global_indices,
        gene_names=gene_names,
        per_class=False,
        method=args.method,
        n_steps=max(20, args.ig_steps // 2),
        agg="mean",
        abs_attr=True,
        baseline=args.baseline,
        device=args.device,
    )

    (outdir / "global_gene_ranking.json").write_text(json.dumps(global_rank[:max(args.top_k_genes, 200)], indent=2, default=_json_safe))
    with (outdir / "global_gene_ranking.tsv").open("w") as f:
        f.write("rank\tgene\tscore\n")
        for r, (gene, score) in enumerate(global_rank, start=1):
            f.write(f"{r}\t{gene}\t{score}\n")

    # ---- Per-class (optional)
    if args.per_class:
        per_class_rank = global_gene_importance(
            model=model,
            data=data,
            node_indices=global_indices,
            gene_names=gene_names,
            per_class=True,
            method=args.method,
            n_steps=max(20, args.ig_steps // 2),
            agg="mean",
            abs_attr=True,
            baseline=args.baseline,
            device=args.device,
        )
        (outdir / "global_gene_ranking_per_class.json").write_text(json.dumps(per_class_rank, indent=2, default=_json_safe))
        with (outdir / "global_gene_ranking_per_class.tsv").open("w") as f:
            f.write("class\trank\tgene\tscore\n")
            for c, lst in per_class_rank.items():
                for r, (gene, score) in enumerate(lst, start=1):
                    f.write(f"{c}\t{r}\t{gene}\t{score}\n")

    # ---- Console summary
    print("Loaded:")
    print(f" - N nodes (patients): {N}")
    print(f" - F features (genes): {F}")
    print(f" - Has patient names: {node_names is not None}")
    print(f" - Has gene names: {gene_names is not None}")
    if args.test_fold:
        print(f" - Test-fold mode: fold_id={args.fold_id}/{args.n_folds}, pool_size={len(candidate_pool)} "
              f"(only_correct_test={args.only_correct_test})")
        print(f" - Global ranking on test only: {args.global_on_test}")
    print()
    print("Saved outputs to:", outdir.resolve())
    print("Top global genes:")
    for gene, score in global_rank[:min(args.top_k_genes, 20)]:
        print(f"  {gene}\t{score:.6f}")

    print("\nPatient-level examples:")
    for rep in patient_reports:
        print(f"Patient {rep['patient_name']} (node {rep['node_idx']}): true={rep['true_class']} pred={rep['pred_class']} correct={rep['is_correct']}")
        for gene, score in rep["top_genes"][:10]:
            print(f"  {gene}\t{score:.6f}")
        print("----")


if __name__ == "__main__":
    main()