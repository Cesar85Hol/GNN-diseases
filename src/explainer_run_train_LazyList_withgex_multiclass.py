from pathlib import Path
import pandas as pd
import json
from graph_csv_lazy_list import LazyGraphList
from utils_multiclass import create_Graph_from_Panda,create_Graph_from_Lioness_with_expr,create_Graph_from_Lioness_with_expr_final
from explainer_train_graph_classification_server_multiclass import crossval_graph_cls_progress
from explainer_train_graph_classification_server_multiclass2 import crossval_faithful

import torch
import numpy as np
import os

#Carica la matrice di espressione normalizzata (una volta sola)
EXPR_PATH = "/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/gex_matrix_total_fpkm-log2.tsv" 
#EXPR_PATH = "/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/gex_matrix_crossCancer_centrality.tsv" 

expr_df = pd.read_csv(EXPR_PATH, sep="\t", index_col=0)
gex=expr_df.copy()
print(f"tot genes in expression df loaded: {gex.shape[0]}")

pandas_gen=0 # to filter gex
if (pandas_gen):
    input_path= os.path.join(os.getcwd(), "data/processed/forGRN")
    ppi_path = os.path.join(input_path, "ppi_DGE_know-like.tsv") # PPI
    motif_path = os.path.join(input_path, "tf_bindings_promoters_know-like.tsv") # MOTIF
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
    return create_Graph_from_Lioness_with_expr_final(
        df=df,
        case_id=case_id,
        expr_df=gex,
        force_threshold=0.0,          # come nel tuo create_Graph_from_Panda
        global_mean=  0.3174052765717145, #0.23308519403035835
        global_std= 1.8999332371970157, #1.585186969087668
    )

def load_labels(labels_path: str) -> dict:
    with open(labels_path, "r") as f:
        return json.load(f)  # {case_id: int_label}

def build_dataset(data_dir: str, labels_path: str, pattern="*_lioness.parquet"):
    labels = load_labels(labels_path)
    #print(f"Loaded {len(labels)} labels")

    #files = [p for p in scan_csv_files(data_dir, pattern) if p.stem in labels]  # solo file con label

    #print(f"⚠️  DEBUG: Loaded {len(files)} files")
    files = list(Path(data_dir).glob("*_lioness.parquet"))
    #print(f"⚠️  DEBUG: Loaded {len(files)} files_")

    return LazyGraphList(files=files, labels=labels, create_graph_fn=create_Graph_from_Panda)

def main():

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

    #dataset= LazyGraphList(files=files, labels=labels,create_graph_fn=create_Graph_from_Panda)
    dataset = LazyGraphList(
    files=files,
    labels=labels,
    create_graph_fn=my_create_graph_fn,
)
    
    
    
    avg, per_fold = crossval_graph_cls_progress(
        dataset,
        model_name="gcn2",
        hidden_dim=128,
        lr=0.0005,#5e-4,#5e-4
        weight_decay=0.0,#5e-4,
        epochs=60,
        batch_size=2,
        n_folds=3,
        num_workers=2,                 # I/O overlapped (regola in base al server)
        pin_memory=torch.cuda.is_available(),
        show_batch_bar=True,
        seed=42,
        out_channels=3,
        log_path="1_finaltest_log_GCN2_know-like_test3_multiclass_leukemia.txt",
        save_dir="explain_artifacts_grn_gcn2_finaltest_leukemia",
        tag="finaltest_GCN2_GRN_forcepos_leukemia"
    )
    print(avg)
    
if __name__ == "__main__":
    main()

