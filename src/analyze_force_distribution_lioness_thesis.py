import os
from pathlib import Path
import json

import numpy as np
import pandas as pd

def analyze_force_distribution(
    data_dir="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_crossCancer_hvg_1_5/", #"../data/processed/lioness_per_sample_parquet/",
    sample_per_file=5000,
    n_hist_bins=100,
    out_path='/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/CC_1_5_hvg_know-stats.csv'
    
):
    """
    Analizza la distribuzione globale dei valori 'force' nei parquet LIONESS.

    - calcola min, max, media, std globali (streaming)
    - produce percentili approssimati usando un campionamento
    - produce anche un istogramma globale (solo come numeri, non grafico)
    """

    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*.parquet"))
    
    if not files:
        print(f"Nessun file parquet trovato in {data_dir}")
        return

    print(f"Trovati {len(files)} file LIONESS in {data_dir}")

    rows=[]

    for i, fpath in enumerate(files, 1):
        df = pd.read_parquet(fpath)
        #df=df[df['force']>0]
        force = df["force"].to_numpy(dtype=np.float32)
        row = {
                "patient_id": fpath,
                "mean_force": force.mean(),
                "std_force": force.std(),
                "positive_mass": force[force > 0].sum(),
                "negative_mass": np.abs(force[force < 0]).sum(),
                "num_pos_edges": (force > 0).sum(),
                "num_neg_edges": (force < 0).sum(),
            }
        rows.append(row)
        if i % 100 == 0:
            print(f"  Processati {i}/{len(files)} file...")
    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(out_path)

if __name__ == "__main__":
    analyze_force_distribution()
