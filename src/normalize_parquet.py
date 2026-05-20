#!/usr/bin/env python3
import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def normalize_force(series: pd.Series,
                    clip_in: float = 50.0,
                    clip_out: float = 5.0) -> pd.Series:
    """
    Normalizza la colonna 'force':
    1) cast a float32
    2) rimpiazza NaN/Inf con 0
    3) clipping iniziale a [-clip_in, clip_in]
    4) standardizzazione (z-score) per file
    5) clipping finale a [-clip_out, clip_outß]
    6) ritorna float32
    """
    s = series.astype("float32")

    # Replace NaN/Inf with 0 before normalization
    nan_count = s.isna().sum()
    inf_count = np.isinf(s).sum()
    if nan_count > 0 or inf_count > 0:
        print(f"   -> Found {nan_count} NaN and {inf_count} Inf in force, replacing with 0.")
        s = s.replace([np.inf, -np.inf], np.nan)
        s = s.fillna(0.0)

    # First clipping to remove crazy outliers
    s = s.clip(-clip_in, clip_in)

    # Z-score normalization
    mu = s.mean()
    sigma = s.std()
    if sigma < 1e-6:
        # quasi costante: solo centriamo
        s = s - mu
    else:
        s = (s - mu) / (sigma + 1e-6)

    # Final clipping
    s = s.clip(-clip_out, clip_out)

    return s.astype("float32")


def main():
    parser = argparse.ArgumentParser(
        description="Normalize 'force' column in all parquet files of a directory."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="../data/processed/lioness_per_sample_parquet/",
        help="Directory with original parquet files."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="../data/processed/lioness_per_sample_parquet_norm/",
        help="Directory where normalized parquet files will be saved."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="If set, do not write files, only print info."
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    print(f"Input dir:  {input_dir}")
    print(f"Output dir: {output_dir}")
    print(f"Dry-run:    {args.dry_run}")
    print()

    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if not args.dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([f for f in os.listdir(input_dir) if f.endswith(".parquet")])
    print(f"Found {len(files)} parquet files.\n")

    global_min = float("inf")
    global_max = float("-inf")

    for idx, fname in enumerate(files, start=1):
        in_path = input_dir / fname
        out_path = output_dir / fname

        print(f"[{idx}/{len(files)}] Processing {fname}")

        df = pd.read_parquet(in_path)

        if "force" not in df.columns:
            print("   -> WARNING: column 'force' not found, skipping file.")
            continue

        # normalize force
        df["force"] = normalize_force(df["force"])

        # Enforce dtypes for tf/gene if present
        for col in ["tf", "gene"]:
            if col in df.columns and df[col].dtype != "category":
                df[col] = df[col].astype("category")

        # track global min/max after normalization
        fmin = df["force"].min()
        fmax = df["force"].max()
        global_min = min(global_min, fmin)
        global_max = max(global_max, fmax)

        print(f"   -> normalized force range: min={fmin:.4f}, max={fmax:.4f}")

        if not args.dry_run:
            df.to_parquet(out_path, index=False, compression="zstd")

    print("\n========== GLOBAL NORMALIZED FORCE RANGE ==========")
    if global_min is float("inf"):
        print("No files processed.")
    else:
        print(f"Global min (normalized): {global_min:.4f}")
        print(f"Global max (normalized): {global_max:.4f}")
    print("===================================================")


if __name__ == "__main__":
    main()