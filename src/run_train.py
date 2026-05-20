# file: run_train.py
from train_graph_classification import crossval_graph_cls
from build_panda_graph_dataset import build_dataset
from train_graph_classification_server import crossval_graph_cls_progress
import json
import torch
device='cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Provide your {sample_id: label} mapping here:
print(f"STEP 1. Loading y labels from dict in  data/processed/")
labels_dict = {}
with open('../data/processed/y_labels.json', 'r') as f:
    labels_dict = json.load(f)

print(f"Loaded {len(labels_dict)} labels")
print(f"STEP 2: Loading PANDA GRNs from data/processed/panda_per_sample")

dataset = build_dataset('../data/processed/panda_per_sample/', labels_dict)
print(f"Converted Pandas GRNs to graphs. Tot files: {len(dataset)}")

# Try GCN (uses edge_weight=force).
avg_metrics_gcn  = crossval_graph_cls_progress(dataset, model_name='gcn',  hidden_dim=64, epochs=80, batch_size=16,n_folds=5, num_workers=2, pin_memory=True, show_progress=True)
print(f"GCN: {avg_metrics_gcn}")
avg_metrics_sage = crossval_graph_cls_progress(dataset, model_name='sage', hidden_dim=64, epochs=80, batch_size=16, n_folds=5,num_workers=2,pin_memory=True,show_progress=True)
print(f"SAGE: {avg_metrics_sage}")

avg_metrics_gat  = crossval_graph_cls_progress(dataset, model_name='gat',  hidden_dim=64, epochs=80, batch_size=16,n_folds=5,num_workers=2,pin_memory=True, show_progress=True)

#print and save metrics
print(f"GCN: {avg_metrics_gcn}")
print(f"SAGE: {avg_metrics_sage}")
print(f"GAT: {avg_metrics_gat}")

with open('../results/metrics_gnn.json', 'w') as f:
    json.dump({'GCN': avg_metrics_gcn, 'SAGE': avg_metrics_sage, 'GAT': avg_metrics_gat}, f)
