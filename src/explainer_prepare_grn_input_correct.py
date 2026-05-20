#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

# Parquet IO
import pyarrow.parquet as pq
import pyarrow as pa


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def load_labels_mapping(labels_json: Path):
    """
    labels_json example:
      {"sampleA_lioness.parquet": 0, "sampleB_lioness.parquet": 2, ...}
    or {"sampleA": 0, ...} (we'll try to match by prefix)
    """
    return json.loads(labels_json.read_text())


def iter_parquet_files(parquet_dir: Path):
    files = sorted(parquet_dir.glob("*_lioness.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {parquet_dir}")
    return files


def read_parquet_tf_gene_force(parquet_path: Path, force_positive=True, cols=("tf", "gene", "force")):
    """
    Reads minimal columns from parquet. Filters force > 0 if requested.
    Returns a pandas DataFrame with tf, gene, force.
    """
    table = pq.read_table(parquet_path.as_posix(), columns=list(cols))
    df = table.to_pandas()
    if force_positive:
        df = df[df["force"] > 0]
    # Ensure dtypes
    df["force"] = df["force"].astype(np.float32)
    return df


def pass1_collect_gene_universe(parquet_dir: Path, force_positive: bool, max_files: int | None = None):
    """
    Pass 1: scan parquet files and collect unique node names from tf and gene.
    Raw node universe = TF ∪ Gene.
    """
    node_set = set()
    files = iter_parquet_files(parquet_dir)
    if max_files is not None:
        files = files[:max_files]

    for i, fp in enumerate(files, start=1):
        df = read_parquet_tf_gene_force(fp, force_positive=force_positive)
        node_set.update(df["tf"].astype(str).unique().tolist())
        node_set.update(df["gene"].astype(str).unique().tolist())
        if i % 50 == 0:
            print(f"[pass1] scanned {i} files, current unique nodes={len(node_set)}")
    print(f"[pass1] DONE. Unique raw nodes from parquet={len(node_set)}")
    return sorted(node_set)


def filter_gex_matrix(
    gex_tsv: Path,
    keep_genes: set,
    out_tsv: Path,
    chunksize: int = 2000,
    dtype=np.float32,
):
    """
    Filters a big TSV gene expression matrix by gene names.
    Assumes TSV format: rows=genes, columns=samples, first column is gene identifier.
    Writes filtered TSV (can be .tsv.gz).
    """
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    first = True

    # We don't want to load all rows in RAM if avoidable -> chunked read
    reader = pd.read_csv(gex_tsv, sep="\t", index_col=0, chunksize=chunksize)
    kept = 0
    total = 0

    for chunk in reader:
        total += chunk.shape[0]
        chunk.index = chunk.index.astype(str)

        # filter by index (genes)
        sub = chunk.loc[chunk.index.intersection(keep_genes)]
        if sub.shape[0] == 0:
            continue

        sub = sub.astype(dtype)
        kept += sub.shape[0]

        mode = "w" if first else "a"
        header = first
        sub.to_csv(out_tsv, sep="\t", mode=mode, header=header)
        first = False

        if kept % 5000 < sub.shape[0]:
            print(f"[gex] kept={kept} genes so far (processed rows={total})")

    print(f"[gex] DONE. kept_genes={kept}, processed_rows={total}, saved={out_tsv}")


def pass2_save_positive_parquets_and_optional_pt(
    parquet_dir: Path,
    out_parquet_dir: Path | None,
    out_pt_dir: Path | None,
    gene_to_idx: dict,
    force_positive: bool,
    compression: str = "zstd",
    max_files: int | None = None,
):
    """
    Pass 2: For each parquet:
      - read minimal cols
      - filter force > 0
      - optionally write filtered parquet
      - optionally map tf/gene -> indices and save torch-like arrays (.pt-ready via np.savez)
    Note: avoids storing strings in the per-sample artifacts.

    IMPORTANT:
    gene_to_idx must correspond to the FINAL coherent node universe
    (i.e. genes actually present in the filtered GEX).
    """
    files = iter_parquet_files(parquet_dir)
    if max_files is not None:
        files = files[:max_files]

    if out_parquet_dir is not None:
        out_parquet_dir.mkdir(parents=True, exist_ok=True)
    if out_pt_dir is not None:
        out_pt_dir.mkdir(parents=True, exist_ok=True)

    skipped_empty = 0
    skipped_after_node_filter = 0

    for i, fp in enumerate(files, start=1):
        df = read_parquet_tf_gene_force(fp, force_positive=force_positive)

        if df.shape[0] == 0:
            skipped_empty += 1
            print(f"[pass2] {fp.name}: EMPTY after force filtering (skip)")
            continue

        # Keep only edges whose endpoints are in the FINAL coherent node universe
        df = df[df["tf"].isin(gene_to_idx) & df["gene"].isin(gene_to_idx)]
        if df.shape[0] == 0:
            skipped_after_node_filter += 1
            print(f"[pass2] {fp.name}: EMPTY after final node filtering (skip)")
            continue

        # write filtered parquet
        if out_parquet_dir is not None:
            table = pa.Table.from_pandas(df[["tf", "gene", "force"]], preserve_index=False)
            out_p = out_parquet_dir / fp.name
            pq.write_table(table, out_p.as_posix(), compression=compression)

        # save pt-like arrays (fast for PyG building)
        if out_pt_dir is not None:
            src = df["tf"].map(gene_to_idx).to_numpy(dtype=np.int32)
            dst = df["gene"].map(gene_to_idx).to_numpy(dtype=np.int32)
            edge_index = np.stack([src, dst], axis=0)  # shape (2, E)
            edge_weight = df["force"].to_numpy(dtype=np.float32)  # shape (E,)

            out_npz = out_pt_dir / (fp.stem + ".npz")
            np.savez_compressed(out_npz, edge_index=edge_index, edge_weight=edge_weight)

        if i % 50 == 0:
            print(f"[pass2] processed {i}/{len(files)} files")

    print("[pass2] DONE.")
    print(f"[pass2] skipped_empty_after_force_filter={skipped_empty}")
    print(f"[pass2] skipped_empty_after_final_node_filter={skipped_after_node_filter}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet_dir", type=str, required=True,
                    help="Folder with per-sample LIONESS parquet files (tf,gene,force).")
    ap.add_argument("--gex_tsv", type=str, required=True,
                    help="Path to gene expression matrix TSV (rows=genes, cols=samples).")

    ap.add_argument("--out_meta_dir", type=str, default="meta_prepared",
                    help="Where to store gene_names + mappings + logs.")
    ap.add_argument("--out_gex_tsv", type=str, default="meta_prepared/gex_filtered_10k.tsv.gz",
                    help="Output filtered GEX TSV (can end with .gz).")

    ap.add_argument("--out_pos_parquet_dir", type=str, default=None,
                    help="Optional: output dir for parquet files filtered to force>0 (still parquet).")
    ap.add_argument("--out_edges_npz_dir", type=str, default="meta_prepared/edges_npz_forcepos",
                    help="Output dir for per-sample edges saved as npz (edge_index int32 + edge_weight float32).")

    ap.add_argument("--force_positive", action="store_true",
                    help="If set, keep only edges with force > 0.")
    ap.add_argument("--max_files", type=int, default=None,
                    help="Optional: process only first N files (debug).")
    ap.add_argument("--chunksize", type=int, default=2000,
                    help="Chunk size for reading big GEX TSV.")
    args = ap.parse_args()

    parquet_dir = Path(args.parquet_dir)
    gex_tsv = Path(args.gex_tsv)
    out_meta_dir = Path(args.out_meta_dir)
    out_meta_dir.mkdir(parents=True, exist_ok=True)

    print("=== PASS 1: collect RAW node universe from parquets ===")
    gene_names_raw = pass1_collect_gene_universe(
        parquet_dir=parquet_dir,
        force_positive=args.force_positive,
        max_files=args.max_files
    )
    print(f"[main] raw node universe from parquet = {len(gene_names_raw)}")

    print("=== FILTER GEX MATRIX to raw node universe ===")
    filter_gex_matrix(
        gex_tsv=gex_tsv,
        keep_genes=set(gene_names_raw),
        out_tsv=Path(args.out_gex_tsv),
        chunksize=args.chunksize,
        dtype=np.float32
    )

    print("=== READ BACK FILTERED GEX to define FINAL coherent node universe ===")
    gex_filtered = pd.read_csv(args.out_gex_tsv, sep="\t", index_col=0)
    gex_filtered.index = gex_filtered.index.astype(str)

    gene_names = gex_filtered.index.tolist()
    gene_to_idx = {g: i for i, g in enumerate(gene_names)}

    raw_set = set(gene_names_raw)
    final_set = set(gene_names)
    dropped = sorted(raw_set - final_set)

    save_json(gene_names, out_meta_dir / "gene_names.json")
    save_json(
        {
            "num_nodes_raw_from_parquet": len(gene_names_raw),
            "num_nodes_final_after_gex_intersection": len(gene_names),
            "num_nodes_dropped": len(dropped),
            "example_dropped": dropped[:50],
        },
        out_meta_dir / "stats.json"
    )

    print(f"[main] final coherent node universe = {len(gene_names)}")
    print(f"[main] dropped after GEX intersection = {len(dropped)}")
    if dropped:
        print(f"[main] example dropped genes: {dropped[:10]}")

    # Final coherence checks
    assert len(gene_names) == gex_filtered.shape[0], \
        "Final gene_names must exactly match filtered GEX rows"
    missing_in_gex = set(gene_names) - set(gex_filtered.index.astype(str))
    assert len(missing_in_gex) == 0, \
        f"Some final gene_names are missing in filtered GEX: {list(missing_in_gex)[:10]}"

    print(f"Saved final coherent gene_names.json with {len(gene_names)} nodes")

    print("=== PASS 2: rewrite filtered parquets and/or save edge arrays using FINAL node universe ===")
    out_pos_parquet = Path(args.out_pos_parquet_dir) if args.out_pos_parquet_dir else None
    out_edges_npz = Path(args.out_edges_npz_dir) if args.out_edges_npz_dir else None

    pass2_save_positive_parquets_and_optional_pt(
        parquet_dir=parquet_dir,
        out_parquet_dir=out_pos_parquet,
        out_pt_dir=out_edges_npz,
        gene_to_idx=gene_to_idx,
        force_positive=args.force_positive,
        compression="zstd",
        max_files=args.max_files
    )

    print("All done.")
    print("Outputs:")
    print(" -", (out_meta_dir / "gene_names.json").as_posix())
    print(" -", (out_meta_dir / "stats.json").as_posix())
    print(" -", Path(args.out_gex_tsv).as_posix())
    if out_pos_parquet is not None:
        print(" -", out_pos_parquet.as_posix())
    if out_edges_npz is not None:
        print(" -", out_edges_npz.as_posix())


if __name__ == "__main__":
    main()