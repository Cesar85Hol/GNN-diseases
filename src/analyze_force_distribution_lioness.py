import os
from pathlib import Path
import json

import numpy as np
import pandas as pd

def analyze_force_distribution(
    data_dir="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_crossCancer_hvg_1_5/", #"../data/processed/lioness_per_sample_parquet/",
    sample_per_file=5000,
    n_hist_bins=100,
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

    # statistiche streaming
    global_min = np.inf
    global_max = -np.inf
    count = 0
    mean = 0.0
    M2 = 0.0  # per varianza (Welford)

    # per percentili approx: campione di valori
    sample_values = []

    for i, fpath in enumerate(files, 1):
        df = pd.read_parquet(fpath)
        df=df[df['force']>0]
        force = df["force"].to_numpy(dtype=np.float64)

        # update min/max
        f_min = force.min()
        f_max = force.max()
        if f_min < global_min:
            global_min = f_min
        if f_max > global_max:
            global_max = f_max

        # Welford per media/var globale
        n = force.size
        if n == 0:
            continue

        count_new = count + n
        delta = force.mean() - mean
        mean += delta * (n / count_new)

        # var totale combinata
        M2 += np.var(force) * (n - 1) + delta**2 * (count * n / count_new)

        count = count_new

        # campionamento per percentili (senza esplodere in RAM)
        if sample_per_file > 0:
            if n <= sample_per_file:
                sample_values.append(force)
            else:
                idx = np.random.choice(n, size=sample_per_file, replace=False)
                sample_values.append(force[idx])

        if i % 100 == 0:
            print(f"  Processati {i}/{len(files)} file...")

    if count == 0:
        print("Nessun valore 'force' trovato.")
        return

    global_mean = mean
    global_var = M2 / (count - 1) if count > 1 else 0.0
    global_std = np.sqrt(global_var)

    print("\n=== Statistiche globali 'force' (tutti i LIONESS) ===")
    print(f"Numero totale valori: {count}")
    print(f"Min globale: {global_min}")
    print(f"Max globale: {global_max}")
    print(f"Media globale: {global_mean}")
    print(f"Std globale: {global_std}")

    if sample_values:
        sample_values = np.concatenate(sample_values)
        quantiles = [1, 5, 25, 50, 75, 95, 99]
        print("\nPercentili (approssimati su campione):")
        for q in quantiles:
            val = np.percentile(sample_values, q)
            print(f"  {q}° percentile: {val}")

        # istogramma numerico (se ti interessa)
        hist, bin_edges = np.histogram(sample_values, bins=n_hist_bins)
        print("\nIstogramma (solo per avere un'idea):")
        print("  bin_edges:", bin_edges[:10], "...")  # solo primi 10 per non spammare
        print("  hist (prime 10):", hist[:10], "...")


if __name__ == "__main__":
    analyze_force_distribution()
