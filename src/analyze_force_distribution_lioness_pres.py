import networkx as nx
import numpy as np
import pandas as pd
from pathlib import Path

def build_directed_graph_from_lioness(lioness_df, top_edges=None, abs_force=False):
    """
    Build a directed TF -> gene graph from a LIONESS dataframe.

    Parameters
    ----------
    lioness_df : pd.DataFrame
        Must contain columns ['tf', 'gene', 'force']
    top_edges : int or None
        If not None, keep only the strongest top_edges
    abs_force : bool
        If True, sort by absolute force

    Returns
    -------
    G : nx.DiGraph
    """
    df = lioness_df.copy()

    if top_edges is not None:
        if abs_force:
            df = df.reindex(df["force"].abs().sort_values(ascending=False).index)
        else:
            df = df.sort_values("force", ascending=False)

        df = df.head(top_edges)

    G = nx.from_pandas_edgelist(
        df,
        source="tf",
        target="gene",
        edge_attr="force",
        create_using=nx.DiGraph()
    )

    return G


def compute_directed_graph_metrics(G):
    """
    Compute structural metrics for a directed graph.
    """
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()

    density = nx.density(G)

    in_degrees = np.array([d for _, d in G.in_degree()], dtype=float)
    out_degrees = np.array([d for _, d in G.out_degree()], dtype=float)

    avg_in_degree = in_degrees.mean() if len(in_degrees) else 0.0
    avg_out_degree = out_degrees.mean() if len(out_degrees) else 0.0

    median_in_degree = np.median(in_degrees) if len(in_degrees) else 0.0
    median_out_degree = np.median(out_degrees) if len(out_degrees) else 0.0

    max_in_degree = in_degrees.max() if len(in_degrees) else 0.0
    max_out_degree = out_degrees.max() if len(out_degrees) else 0.0

    weak_cc = nx.number_weakly_connected_components(G)
    strong_cc = nx.number_strongly_connected_components(G)

    largest_weak_cc_nodes = max(nx.weakly_connected_components(G), key=len) if n_nodes > 0 else set()
    largest_weak_cc = G.subgraph(largest_weak_cc_nodes).copy()
    largest_weak_cc_size = largest_weak_cc.number_of_nodes()

    # Top regulator (highest out-degree)
    out_degree_dict = dict(G.out_degree())
    top_tf = max(out_degree_dict, key=out_degree_dict.get) if out_degree_dict else None
    top_tf_out_degree = out_degree_dict[top_tf] if top_tf is not None else np.nan

    # Most regulated gene (highest in-degree)
    in_degree_dict = dict(G.in_degree())
    top_target = max(in_degree_dict, key=in_degree_dict.get) if in_degree_dict else None
    top_target_in_degree = in_degree_dict[top_target] if top_target is not None else np.nan

    metrics = {
        "nodes": n_nodes,
        "edges": n_edges,
        "density": density,
        "avg_in_degree": avg_in_degree,
        "avg_out_degree": avg_out_degree,
        "median_in_degree": median_in_degree,
        "median_out_degree": median_out_degree,
        "max_in_degree": max_in_degree,
        "max_out_degree": max_out_degree,
        "weakly_connected_components": weak_cc,
        "strongly_connected_components": strong_cc,
        "largest_weak_component_nodes": largest_weak_cc_size,
        "largest_weak_component_ratio": largest_weak_cc_size / n_nodes if n_nodes > 0 else np.nan,
        "top_tf": top_tf,
        "top_tf_out_degree": top_tf_out_degree,
        "top_target": top_target,
        "top_target_in_degree": top_target_in_degree,
    }

    return pd.Series(metrics)


# =========================
# EXAMPLE USAGE
# =========================
# G = build_directed_graph_from_lioness(lioness, top_edges=500)
# metrics = compute_directed_graph_metrics(G)
# print(metrics.to_string())

if __name__ == "__main__":
    all_metrics = []
    data_dir="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_norm"
    out_dir="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_leuk_stats.csv"
    #data_dir="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_crossCancer_hvg_1_5"
    #out_dir="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_crosscancer_stats.csv"
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*.parquet"))
    
    if not files:
        print(f"Nessun file parquet trovato in {data_dir}")
        #return

    print(f"Trovati {len(files)} file LIONESS in {data_dir}")

    rows=[]
    for i, fpath in enumerate(files,1):
        lioness_df = pd.read_parquet(fpath)
        lioness_df=lioness_df[lioness_df['force']>0]
        G = build_directed_graph_from_lioness(lioness_df, top_edges=500)
        m = compute_directed_graph_metrics(G)
        m["graph_id"] = i
        all_metrics.append(m)
        if i % 100 == 0:
            print(f"  Processati {i}/{len(files)} file...")
    metrics_df = pd.DataFrame(all_metrics)

    # =========================
    # GLOBAL SUMMARY
    # =========================
    cols_interest = [
        "density",
        "avg_out_degree",
        "avg_in_degree",
        "max_out_degree",
        "max_in_degree"
    ]

    summary = metrics_df[cols_interest].agg(["mean", "std", "median"])

    print("\n=== GLOBAL SUMMARY (mean / std / median) ===")
    print(summary)

    # =========================
    # FORMAT mean ± std (PER SLIDE)
    # =========================
    summary_formatted = (
        summary.loc["mean"].round(4).astype(str)
        + " ± "
        + summary.loc["std"].round(4).astype(str)
    )

    print("\n=== FORMATTED (mean ± std) ===")
    print(summary_formatted)
    
    summary.to_csv(out_dir.replace(".csv", "_summary.csv"))
    metrics_df.to_csv(out_dir)
    print(metrics_df.head())