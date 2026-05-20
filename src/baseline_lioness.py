import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score


def load_labels(labels_path="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels.json"): #"../data/processed/y_labels.json"):
    with open(labels_path, "r") as f:
        labels_dict = json.load(f)
    # supponiamo che le chiavi siano nomi file senza estensione
    return labels_dict


def compute_force_features_for_graph(df):
    force = df["force"].to_numpy(dtype=np.float64)
    if force.size == 0:
        # caso borderline: nessun edge (non dovrebbe succedere, ma per sicurezza)
        return {
            "mean": 0.0,
            "std": 0.0,
            "median": 0.0,
            "p10": 0.0,
            "p25": 0.0,
            "p75": 0.0,
            "p90": 0.0,
        }

    feats = {
        "mean": float(np.mean(force)),
        "std": float(np.std(force)),
        "median": float(np.median(force)),
        "p10": float(np.percentile(force, 10)),
        "p25": float(np.percentile(force, 25)),
        "p75": float(np.percentile(force, 75)),
        "p90": float(np.percentile(force, 90)),
    }
    return feats


def build_feature_matrix(
    data_dir="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_norm/",
    labels_path="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels.json",
):
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("*.parquet"))
    labels_dict = load_labels(labels_path)

    X_list = []
    y_list = []
    names = []

    for fpath in files:
        df = pd.read_parquet(fpath)

        # estrai il nome sample da filename (ad es. sampleXYZ_lioness.parquet -> sampleXYZ_lioness)
        stem = fpath.stem  # senza .parquet
        # se i label sono mappati a qualcosa tipo sampleXYZ, adatta qui
        # es: sample_name = stem.replace("_lioness", "")
        sample_name = stem
        sample_name = stem.replace("_lioness", "")

        if sample_name not in labels_dict:
            print(f"[WARN] Nessuna label per {sample_name}, salto.")
            continue

        feats = compute_force_features_for_graph(df)
        X_list.append(feats)
        y_list.append(int(labels_dict[sample_name]))
        names.append(sample_name)

    if not X_list:
        raise RuntimeError("Nessun grafo con label trovato.")

    X = pd.DataFrame(X_list, index=names)
    y = np.array(y_list, dtype=np.int64)

    print("Feature matrix shape:", X.shape)
    print("Esempio prime righe:\n", X.head())
    print("Distribuzione classi:", np.bincount(y))

    return X, y


def run_logreg_baseline(X, y, n_splits=5, seed=42):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = []

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_te = X.iloc[tr_idx].values, X.iloc[te_idx].values
        y_tr, y_te = y[tr_idx], y[te_idx]

        clf = LogisticRegression(
            max_iter=2000,
            class_weight="balanced",  # opzionale per l'imbalance
            solver="lbfgs",
        )
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        bal_acc = balanced_accuracy_score(y_te, preds)
        scores.append(bal_acc)
        print(f"Fold {fold_idx} balanced accuracy: {bal_acc:.3f}")

    print("\nBaseline LogisticRegression balanced acc:")
    print(f"  mean = {np.mean(scores):.3f}  std = {np.std(scores):.3f}")


if __name__ == "__main__":
    X, y = build_feature_matrix()
    run_logreg_baseline(X, y)
