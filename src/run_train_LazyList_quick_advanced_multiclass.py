# run_train_LazyList_quick_advanced_multiclass.py
import json
import argparse
import torch
from torch.nn import CrossEntropyLoss
from utils_multiclass import create_Graph_from_Panda
from pathlib import Path
from graph_csv_lazy_list import LazyGraphList

from GNN_classificators_advanced import *
from train_quick_split_lazylist_multiclass import train_quick_split, TrainConfig

def load_labels(labels_path: str) -> dict:
    with open(labels_path, "r") as f:
        return json.load(f)  # {case_id: int_label}

def main():
    parser = argparse.ArgumentParser(
        description="Quick train/val split for LazyList graph classification (multiclass)"
    )
    # -------------------------
    # Required paths
    # -------------------------
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Directory containing per-sample LIONESS parquet graphs")
    parser.add_argument("--labels_json", type=str, required=True,
                        help="JSON mapping sample_id -> class (0,1,2)")

    # -------------------------
    # Model / training
    # -------------------------
    parser.add_argument("--model", type=str, required=True,
                        choices=["gin", "gine", "gcn2", "nnconv", "rgcn", "grnformer"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--early_stop", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)

    # -------------------------
    # Logging / runtime
    # -------------------------
    parser.add_argument("--log_dir", type=str, default="logs_quick")
    parser.add_argument("--device", type=str,
                        default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()


    path_hpc="/home/smilies/thesis/yrigoyen/gnn-diseases"
    data_dir = path_hpc+"/data/processed/lioness_per_sample_parquet_seqLike-log2/" #lioness_per_sample_parquet_norm/"
    labels_path = path_hpc+"/data/processed/y_labels_3classes.json"
    labels = load_labels(labels_path)
    print(f"tot labels loaded: {len(labels)}")
    
    files = list(Path(data_dir).glob("*_lioness.parquet"))
    print(f"tot files loaded: {len(files)}")

    # filter the files to keep only those with labels
    files = [p for p in files if p.stem.split("_")[0] in labels]
    print(f"files with labels: {len(files)}")
    
    
    
    dataset= LazyGraphList(files=files, labels=labels,create_graph_fn=create_Graph_from_Panda)

    # Qui assumi che dataset e labels siano già creati come nei tuoi run_train_*
    #dataset = ...      # LazyList[Data]
    #labels = ...       # list[int]
    ys = [int(d.y.item()) for d in dataset]
    n_classes = len(set(ys))
    print("Detected n_classes:", n_classes, " unique:", sorted(set(ys))[:10])
    
    in_channels = dataset[0].x.size(1)
    n_classes2 = len(set(labels))
    print("old n classes ",n_classes2)
    if args.model == "gin":
        model = GINGraphClassifier(in_channels, 128, n_classes)
    elif args.model == "gine":
        model = GINEGraphClassifier(in_channels, 128, n_classes)
    elif args.model == "gcn2":
        model = GCN2GraphClassifier(in_channels, 128, n_classes)
    elif args.model == "nnconv":
        model = NNConvGraphClassifier(in_channels, 128, n_classes)
    elif args.model == "rgcn":
        model = RGCNGraphClassifier(in_channels, 128, n_classes)
    elif args.model == "grnformer":
        model = GRNFormerGraphClassifier(in_channels, 128, n_classes)

    model = model.to(args.device)

    loss_fn = CrossEntropyLoss()

    config = TrainConfig(
        model_name=args.model,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        accum_steps=args.accum_steps,
        early_stop=args.early_stop,
        seed=args.seed,
    )

    summary = train_quick_split(
        model=model,
        dataset=dataset,
        #labels=labels,
        device=args.device,
        config=config,
        #loss_fn=loss_fn,
        log_dir="logs_quick_GIN_seq-like_test2",
        run_name=f"{args.model}_seed{config.seed}",
        save_best_model=True,
    )
    '''
    best = train_quick_split(
        model, dataset, labels,
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        loss_fn=loss_fn
    )

    print("Best balanced accuracy:", best)
    '''
if __name__ == "__main__":
    main()
