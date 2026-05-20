#!/usr/bin/env python3
import argparse, json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from captum.attr import ShapleyValueSampling

from torch_geometric.explain import Explainer
from torch_geometric.explain.algorithm import GNNExplainer
from torch_geometric.explain.config import ModelConfig


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def _json_safe(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, np.generic): return o.item()
    if torch.is_tensor(o): return o.detach().cpu().tolist()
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
      edge_index, edge_weight loaded from per-sample .npz (recommended)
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
        edge_index = z["edge_index"].astype(np.int64)     # (2,E)
        edge_weight = z["edge_weight"].astype(np.float32) # (E,)
        return edge_index, edge_weight

    def __getitem__(self, idx):
        sid = self.sample_ids[idx]
        y = int(self.labels_map[sid])

        # x: expression vector aligned to gene_names
        x_vec = self.gex[sid].reindex(self.gene_names).to_numpy(dtype=np.float32)
        x = torch.from_numpy(x_vec).view(-1, 1)  # (N,1)

        edge_index, edge_weight = self._load_npz(sid)

        data = Data(
            x=x,
            edge_index=torch.from_numpy(edge_index),
            edge_weight=torch.from_numpy(edge_weight),
            y=torch.tensor([y], dtype=torch.long),
        )
        data.sample_id = sid
        return data


def load_model_from_ckpt(ckpt_path: Path, device: str):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model_class_name = ckpt.get("model_class", "GCN2GraphClassifier")#GCN2GraphClassifier
    model_kwargs = ckpt["model_kwargs"]
    state = ckpt["model_state_dict"]

    # your class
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
    )  # (1,C)
    pred = int(out.argmax(dim=1).item())
    return out, pred


def run_shap_like(model, loader, gene_names, num_classes, device, outdir,
                  n_samples=128, max_per_class=300):
    outdir.mkdir(parents=True, exist_ok=True)

    sums = [np.zeros(len(gene_names), dtype=np.float64) for _ in range(num_classes)]
    counts = [0] * num_classes

    for data in loader:
        data = data.to(device)
        y = int(data.y.item())
        if counts[y] >= max_per_class:
            continue

        # enforce single-graph
        batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
        x = data.x.clone().detach().requires_grad_(True)
        baseline = torch.zeros_like(x)

        edge_index = data.edge_index
        edge_weight = data.edge_weight

        target_class = y  # class-conditional explanation (true class)

        def forward_x(x_in):
            out = model(x_in, edge_index, batch, edge_weight=edge_weight)  # (1,C)
            return out[0, target_class].unsqueeze(0)  # (1,)

        expl = ShapleyValueSampling(forward_x)
        attr = expl.attribute(x, baselines=baseline, n_samples=n_samples)  # (N,1) typically

        a = attr.detach().cpu().numpy()
        gene_score = np.abs(a).sum(axis=1) if a.ndim == 2 else np.abs(a)

        sums[y] += gene_score
        counts[y] += 1

    results = {}
    for c in range(num_classes):
        if counts[c] == 0:
            results[str(c)] = []
        else:
            results[str(c)] = topk(gene_names, sums[c] / counts[c], k=50)

    save_json(results, outdir / "top_genes_per_class_shap_like.json")
    with (outdir / "top_genes_per_class_shap_like.tsv").open("w") as f:
        f.write("class\trank\tgene\tscore\tgraphs_used\n")
        for c in range(num_classes):
            for r, (g, s) in enumerate(results.get(str(c), []), start=1):
                f.write(f"{c}\t{r}\t{g}\t{s}\t{counts[c]}\n")

    print("[SHAP-like] graphs used per class:", counts)
    return results


def run_gnnexplainer(model, loader, gene_names, num_classes, device, outdir,
                     gmt_path: Path, epochs=200, max_per_class=80, keep_only_pathway=""): #HALLMARK_PI3K_AKT_MTOR_SIGNALING
    outdir.mkdir(parents=True, exist_ok=True)
    pathways = load_gmt(gmt_path)
    if keep_only_pathway is not None:
        pathways = {keep_only_pathway: pathways[keep_only_pathway]} if keep_only_pathway in pathways else {}
    
    gene_to_idx = {g:i for i,g in enumerate(gene_names)}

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

    per_graph_dir = outdir / "per_graph_masks"
    per_graph_dir.mkdir(parents=True, exist_ok=True)

    for data in loader:
        data = data.to(device)
        y = int(data.y.item())
        if counts[y] >= max_per_class:
            continue

        batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)

        explanation = explainer(
            x=data.x,
            edge_index=data.edge_index,
            batch=batch,
            edge_weight=data.edge_weight,#edge_attr
            target=y,
        )

        node_mask = explanation.node_mask
        if node_mask is None:
            continue

        nm = node_mask.detach().cpu().numpy()
        node_score = np.abs(nm).sum(axis=1) if nm.ndim == 2 else np.abs(nm)

        sums[y] += node_score
        counts[y] += 1

        sid = getattr(data, "sample_id", f"graph_{counts[y]}")
        torch.save(
            {
                "sample_id": str(sid),
                "true_class": y,
                "node_mask": explanation.node_mask.detach().cpu(),
                "edge_mask": explanation.edge_mask.detach().cpu() if explanation.edge_mask is not None else None,
            },
            per_graph_dir / f"{sid}_class{y}.pt"
        )

    # Pathway ranking from mean node importance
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
    print("[GNNExplainer] per-graph masks in:", per_graph_dir)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--gene_names", type=str, required=True)
    ap.add_argument("--gex_tsv", type=str, required=True)
    ap.add_argument("--labels_json", type=str, required=True)   # dict sample_id -> class
    ap.add_argument("--edges_npz_dir", type=str, required=True) # recommended
    ap.add_argument("--num_classes", type=int, required=True)

    ap.add_argument("--outdir", type=str, default="explain_outputs")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)

    # SHAP-like
    ap.add_argument("--run_shap_like", action="store_true")
    ap.add_argument("--shap_samples", type=int, default=128)
    ap.add_argument("--shap_max_per_class", type=int, default=300)

    # GNNExplainer
    ap.add_argument("--run_gnnexplainer", action="store_true")
    ap.add_argument("--gmt", type=str, default=None)
    ap.add_argument("--gnnexp_epochs", type=int, default=200)
    ap.add_argument("--gnnexp_max_per_class", type=int, default=80)

    args = ap.parse_args()
    set_seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    gene_names = json.loads(Path(args.gene_names).read_text())
    labels_map = json.loads(Path(args.labels_json).read_text())

    print("[load] GEX:", args.gex_tsv)
    gex = pd.read_csv(args.gex_tsv, sep="\t", index_col=0)
    gex.columns = gex.columns.astype(str)

    valid_samples = set(gex.columns)

    missing = [s for s in labels_map if s not in valid_samples]
    if missing:
        print(f"[warning] Removing {len(missing)} samples not present in GEX. Example: {missing[:5]}")

    labels_map = {k: v for k, v in labels_map.items() if k in valid_samples}
    sample_ids = sorted(labels_map.keys())
    
    ''' previous load fail with some values missing
    gene_names = json.loads(Path(args.gene_names).read_text())
    labels_map = json.loads(Path(args.labels_json).read_text())
    sample_ids = sorted(labels_map.keys())

    print("[load] GEX:", args.gex_tsv)
    gex = pd.read_csv(args.gex_tsv, sep="\t", index_col=0)
    gex.columns = gex.columns.astype(str)

    missing = [s for s in sample_ids if s not in gex.columns]
    if missing:
        raise ValueError(f"{len(missing)} sample_ids not in gex columns. Example: {missing[:5]}")

    '''
    model, ckpt = load_model_from_ckpt(Path(args.ckpt), device=args.device)

    ds = LionessGraphDataset(
        sample_ids=sample_ids,
        labels_map=labels_map,
        gene_names=gene_names,
        gex_df=gex,
        edges_npz_dir=Path(args.edges_npz_dir),
    )

    loader = DataLoader(ds, batch_size=1, shuffle=True, num_workers=args.num_workers)

    save_json(
        {
            "ckpt": args.ckpt,
            "gene_names": args.gene_names,
            "gex_tsv": args.gex_tsv,
            "labels_json": args.labels_json,
            "edges_npz_dir": args.edges_npz_dir,
        },
        outdir / "explain_run_meta.json"
    )

    if args.run_shap_like:
        run_shap_like(
            model=model, loader=loader, gene_names=gene_names,
            num_classes=args.num_classes, device=args.device,
            outdir=outdir / "shap_like",
            n_samples=args.shap_samples,
            max_per_class=args.shap_max_per_class,
        )

    if args.run_gnnexplainer:
        if args.gmt is None:
            raise ValueError("--gmt required for GNNExplainer pathway ranking")
        run_gnnexplainer(
            model=model, loader=loader, gene_names=gene_names,
            num_classes=args.num_classes, device=args.device,
            outdir=outdir / "gnnexplainer",
            gmt_path=Path(args.gmt),
            epochs=args.gnnexp_epochs,
            max_per_class=args.gnnexp_max_per_class,
        )

    print("Done. Outputs:", outdir.resolve())


if __name__ == "__main__":
    main()