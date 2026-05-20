# file: train_graph_classification.py
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score
from torch_geometric.loader import DataLoader
from utils import get_device
import os
import sys
device=get_device()
print(f"Using device: {device}")

path_to_module = '../src/GNN_classificators.py'
sys.path.append(os.path.dirname(os.path.abspath(path_to_module)))
from GNN_classificators import GCNGraphClassifier, GraphSAGEGraphClassifier, GATGraphClassifier
from build_panda_graph_dataset import build_dataset

def _metrics_from(preds, trues, n_classes):
    if n_classes == 2:
        avg = 'binary'
    else:
        avg = 'macro'
    return {
        'accuracy': accuracy_score(trues, preds),
        'precision': precision_score(trues, preds, average=avg, zero_division=0),
        'recall': recall_score(trues, preds, average=avg, zero_division=0),
        'f1': f1_score(trues, preds, average=avg, zero_division=0),
        'balanced accuracy': balanced_accuracy_score(trues, preds),
    }

def crossval_graph_cls(
    dataset, model_name='gcn', hidden_dim=64, lr=1e-3, weight_decay=5e-4,
    epochs=50, batch_size=8, n_folds=5, device='cuda' if torch.cuda.is_available() else 'cpu'
):
    y_all = np.array([int(d.y.item()) for d in dataset])
    n_classes = int(y_all.max() + 1)
    in_channels = int(dataset[0].x.size(1))

    def make_model():
        if model_name.lower() == 'gcn':
            return GCNGraphClassifier(in_channels, hidden_dim, n_classes)
        elif model_name.lower() == 'sage':
            return GraphSAGEGraphClassifier(in_channels, hidden_dim, n_classes)
        elif model_name.lower() == 'gat':
            return GATGraphClassifier(in_channels, hidden_dim, n_classes)
        else:
            raise ValueError("model_name must be: gcn | sage | gat")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros_like(y_all), y_all), 1):
        train_data = [dataset[i] for i in train_idx]
        test_data  = [dataset[i] for i in test_idx]

        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        test_loader  = DataLoader(test_data, batch_size=batch_size, shuffle=False)

        model = make_model().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        # ---- Train
        model.train()
        for _ in range(epochs):
            for batch in train_loader:
                batch = batch.to(device)
                opt.zero_grad()
                if hasattr(batch, 'edge_weight') and isinstance(model, GCNGraphClassifier):
                    out = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight)
                else:
                    out = model(batch.x, batch.edge_index, batch.batch)
                loss = F.cross_entropy(out, batch.y.view(-1))
                loss.backward()
                opt.step()

        # ---- Eval
        model.eval()
        preds_all, y_all_fold = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                if hasattr(batch, 'edge_weight') and isinstance(model, GCNGraphClassifier):
                    out = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight)
                else:
                    out = model(batch.x, batch.edge_index, batch.batch)
                preds = out.argmax(dim=1).cpu().numpy()
                y_all_fold.extend(batch.y.view(-1).cpu().numpy())
                preds_all.extend(preds)

        m = _metrics_from(np.array(preds_all), np.array(y_all_fold), n_classes)
        print(f"Fold {fold}: " + ", ".join([f"{k}={v:.3f}" for k,v in m.items()]))
        fold_metrics.append(m)

    # Average metrics
    keys = fold_metrics[0].keys()
    avg = {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}
    print("Average:", ", ".join([f"{k}={v:.3f}" for k,v in avg.items()]))
    return avg
