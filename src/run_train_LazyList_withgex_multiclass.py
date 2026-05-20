from pathlib import Path
import pandas as pd
import json
from graph_csv_lazy_list import LazyGraphList
from utils_multiclass import create_Graph_from_Panda,create_Graph_from_Lioness_with_expr
from train_graph_classification_server_multiclass import crossval_graph_cls_progress
import torch
import numpy as np
import os

#Carica la matrice di espressione normalizzata (una volta sola)
EXPR_PATH = "/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/gex_matrix_total_fpkm-log2.tsv" # "/home/ldapusers/z-tesisti/yrigoyen/gnn-diseases/data/processed/expression_matrix_normalized.tsv"
expr_df = pd.read_csv(EXPR_PATH, sep="\t", index_col=0)
gex=expr_df.copy()
print(f"tot genes in expression df loaded: {gex.shape[0]}")

pandas_gen=1 # 0: seq-Like, 1: know-like (already filtered)
if (pandas_gen==0):
    input_path= os.path.join(os.getcwd(), "data/processed/forGRN")
    ppi_path = os.path.join(input_path, "ppi_DGE_seq-like.tsv") # PPI
    motif_path = os.path.join(input_path, "tf_bindings_promoters_seq-like.tsv") # MOTIF
    ppi = pd.read_csv(ppi_path, sep="\t", header=None, index_col=None)
    motif = pd.read_csv(motif_path, sep="\t", header=0, index_col=False)
    #filtering gex
    gex = gex[gex.index.isin(ppi[0]) | gex.index.isin(ppi[1]) | gex.index.isin(motif['Gene']) | gex.index.isin(motif['TF'])]
    print(f"tot genes in expression df after filtering with ppi and motif data: {gex.shape[0]}")
    print(f"gex dimensions genes x cases: {gex.shape}")

gex.index = gex.index.astype(str)
#expr_df.index = expr_df.index.astype(str)



#Funzione per creazione grafo che riceve (df, case_id)
def my_create_graph_fn(df, case_id: str):
    return create_Graph_from_Lioness_with_expr(
        df=df,
        case_id=case_id,
        expr_df=gex,
        force_threshold=0.0,          # come nel tuo create_Graph_from_Panda
        global_mean=  0.3174052765717145, #0.5582687, #0.125122, #0.3174052, #0.6001417577330159,
        global_std= 1.8999332371970157, #2.651311, #1.89993, #3.615694106922048,
    )

def load_labels(labels_path: str) -> dict:
    with open(labels_path, "r") as f:
        return json.load(f)  # {case_id: int_label}

def scan_csv_files(data_dir: str, pattern="*_lioness.parquet"):
    dd = Path(data_dir)
    files = [p for p in dd.glob(pattern) if p.suffix.lower() in (".csv", ".tsv", ".txt")]
    files.sort()
    return files

def build_dataset(data_dir: str, labels_path: str, pattern="*_lioness.parquet"):
    labels = load_labels(labels_path)
    #print(f"Loaded {len(labels)} labels")

    #files = [p for p in scan_csv_files(data_dir, pattern) if p.stem in labels]  # solo file con label

    #print(f"⚠️  DEBUG: Loaded {len(files)} files")
    files = list(Path(data_dir).glob("*_lioness.parquet"))
    #print(f"⚠️  DEBUG: Loaded {len(files)} files_")

    return LazyGraphList(files=files, labels=labels, create_graph_fn=create_Graph_from_Panda)

## for balanced_
def undersample_majority_files(
    files,
    labels_map,
    minority_label=0,
    majority_label=1,
    majority_fraction=None,
    balance_to_minority=False,
    seed=42,
):
    """
    files: lista di Path dei *_panda.csv
    labels_map: dict {case_id: int_label}
    majority_fraction: se non None, tiene solo quella frazione della classe maggioritaria (es. 0.5)
    balance_to_minority: se True, ignora majority_fraction e porta i 1 allo stesso numero degli 0
    """

    rng = np.random.default_rng(seed)

    # ricavo le label in ordine corrispondente ai file
    case_ids = [p.stem.split("_")[0] for p in files]
    y_all = np.array([int(labels_map[c]) for c in case_ids], dtype=int)

    idx_min = np.where(y_all == minority_label)[0]
    idx_maj = np.where(y_all == majority_label)[0]

    n_min = len(idx_min)
    n_maj = len(idx_maj)

    print(f"[undersample] prima: n_min={n_min}, n_maj={n_maj}")

    if balance_to_minority:
        # porta i 1 allo stesso numero degli 0
        target_maj = n_min
    elif majority_fraction is not None:
        # tieni solo una frazione dei 1 (es. 0.5 = metà)
        target_maj = int(n_maj * majority_fraction)
    else:
        # nessun cambiamento
        return files, y_all

    target_maj = max(1, min(target_maj, n_maj))  # sicurezza

    # scegli a caso quali 1 tenere
    keep_maj = rng.choice(idx_maj, size=target_maj, replace=False)
    # tieni tutti gli 0
    keep_idx = np.concatenate([idx_min, keep_maj])
    rng.shuffle(keep_idx)

    new_files = [files[i] for i in keep_idx]
    new_y = y_all[keep_idx]

    u, c = np.unique(new_y, return_counts=True)
    print(f"[undersample] dopo: {dict(zip(u, c))}, tot={len(new_files)}")

    return new_files, new_y



def undersample_multiclass_to_min(files, labels_map, seed=42):
    """Downsample each class to the size of the smallest class (multiclass-safe).

    Returns (new_files, new_y_all) where new_y_all is aligned with new_files.
    """
    rng = np.random.default_rng(seed)
    case_ids = [p.stem.split("_")[0] for p in files]
    y_all = np.array([int(labels_map[c]) for c in case_ids], dtype=int)

    classes = np.unique(y_all)
    idx_by_class = {c: np.where(y_all == c)[0] for c in classes}
    min_n = min(len(idx) for idx in idx_by_class.values())

    keep_idx = []
    for c, idx in idx_by_class.items():
        if len(idx) <= min_n:
            keep_idx.append(idx)
        else:
            keep_idx.append(rng.choice(idx, size=min_n, replace=False))

    keep_idx = np.concatenate(keep_idx)
    rng.shuffle(keep_idx)

    new_files = [files[i] for i in keep_idx]
    new_y = y_all[keep_idx]

    u, cts = np.unique(new_y, return_counts=True)
    print(f"[undersample_multiclass_to_min] after: {dict(zip(u, cts))}, tot={len(new_files)}")
    return new_files, new_y

def main():
    MAJORITY_FRACTION = 1
    BALANCE_TO_MINORITY = False
    BALANCE_MULTICLASS = False  # set True to downsample all classes to the minority size

    data_dir = "/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_norm/"
    labels_path = "/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels_3classes.json"
    
    #for balanced_
    labels = load_labels(labels_path)
    print(f"tot labels loaded: {len(labels)}")
    #inverting labels: 0 majority label, 1 minority
    #labels = 1 - labels 
    files = list(Path(data_dir).glob("*_lioness.parquet"))
    print(f"tot files loaded: {len(files)}")

    # filter the files to keep only those with labels
    files = [p for p in files if p.stem.split("_")[0] in labels]
    print(f"files with labels: {len(files)}")

    '''
    # If labels contain >2 classes, the old binary undersampling would drop class=2.
    # Use the multiclass-safe option instead (or keep all data and rely on class_weights in the trainer).
    if BALANCE_MULTICLASS and len(np.unique(list(labels.values()))) > 2:
        files, y_all = undersample_multiclass_to_min(files, labels, seed=42)
    else:
        files, y_all = undersample_majority_files(
            files,
            labels,
            minority_label=0,
            majority_label=1,
            majority_fraction=MAJORITY_FRACTION,  # dimezzo l'1
            balance_to_minority=BALANCE_TO_MINORITY,
            seed=42,
        )
    '''
    #dataset= LazyGraphList(files=files, labels=labels,create_graph_fn=create_Graph_from_Panda)
    dataset = LazyGraphList(
    files=files,
    labels=labels,
    create_graph_fn=my_create_graph_fn,
)
    #dataset = build_dataset(data_dir, labels_path)
    avg, per_fold = crossval_graph_cls_progress(
        dataset,
        model_name="gcn",
        hidden_dim=64,
        lr=5e-4,#5e-4
        weight_decay=5e-4,
        epochs=50,
        batch_size=6,
        n_folds=3,
        num_workers=8,                 # I/O overlapped (regola in base al server)
        pin_memory=torch.cuda.is_available(),
        show_batch_bar=True,
        seed=42,
        out_channels=3,
        log_path="log_GCN_know-like_test3_multiclass_gexfiltered.txt",
    )
    print(avg)

if __name__ == "__main__":
    main()

