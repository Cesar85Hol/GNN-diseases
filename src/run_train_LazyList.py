from pathlib import Path
import json
from graph_csv_lazy_list import LazyGraphList
from utils import create_Graph_from_Panda
from train_graph_classification_server import crossval_graph_cls_progress
import torch

def load_labels(labels_path: str) -> dict:
    with open(labels_path, "r") as f:
        return json.load(f)  # {case_id: int_label}

def scan_csv_files(data_dir: str, pattern="*_panda.*"):
    dd = Path(data_dir)
    files = [p for p in dd.glob(pattern) if p.suffix.lower() in (".csv", ".tsv", ".txt")]
    files.sort()
    return files

def build_dataset(data_dir: str, labels_path: str, pattern="*_panda.*"):
    labels = load_labels(labels_path)
    #print(f"Loaded {len(labels)} labels")

    #files = [p for p in scan_csv_files(data_dir, pattern) if p.stem in labels]  # solo file con label

    #print(f"⚠️  DEBUG: Loaded {len(files)} files")
    files = list(Path(data_dir).glob("*_panda.parquet"))
    #print(f"⚠️  DEBUG: Loaded {len(files)} files_")

    return LazyGraphList(files=files, labels=labels, create_graph_fn=create_Graph_from_Panda)

def main():
    data_dir = "../data/processed/parquet_per_sample/"
    labels_path = "../data/processed/y_labels.json"


    dataset = build_dataset(data_dir, labels_path)
    avg, per_fold = crossval_graph_cls_progress(
        dataset,
        model_name="gat",
        hidden_dim=64,
        lr=5e-4,#1e-3
        weight_decay=5e-4,
        epochs=60,
        batch_size=4,
        n_folds=3,
        num_workers=4,                 # I/O overlapped (regola in base al server)
        pin_memory=torch.cuda.is_available(),
        show_batch_bar=True,
        seed=42,
    )
    print(avg)

if __name__ == "__main__":
    main()
