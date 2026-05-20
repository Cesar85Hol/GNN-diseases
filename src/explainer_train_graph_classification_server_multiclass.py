# train_graph_classification_progress.py
import time
from datetime import timedelta
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix,accuracy_score, precision_score, recall_score, f1_score, balanced_accuracy_score
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm  # auto picks best backend (TTY, Jupyter, SLURM)
from torch.utils.data import WeightedRandomSampler
import torch.nn as nn
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Tuple, Optional
from itertools import product
#from GNN_classificators import GCN2GraphClassifier

# import your models
from GNN_classificators import (
    GCNGraphClassifier,
    GraphSAGEGraphClassifier,
    GATGraphClassifier,
    GCN2GraphClassifier,
)
def check_finite(name, tensor):
    #tqdm.write(f"checking finite in {name}")
    if not torch.isfinite(tensor).all():
        t_cpu = tensor.detach().cpu()
        tqdm.write(f"[DEBUG] {name} contiene NaN/inf!")
        tqdm.write(f"  min={t_cpu.min().item()}, max={t_cpu.max().item()}, "
              f"mean={t_cpu.mean().item()}")

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def _metrics_from(preds, trues, n_classes):
    avg = "binary" if n_classes == 2 else "macro"
    return {
        "accuracy": accuracy_score(trues, preds),
        "precision": precision_score(trues, preds, average=avg, zero_division=0),
        "recall": recall_score(trues, preds, average=avg, zero_division=0),
        "f1": f1_score(trues, preds, average=avg, zero_division=0),
        "balanced accuracy": balanced_accuracy_score(trues, preds),
    }

class FocalLoss(nn.Module):
    """Multiclass focal loss on logits."""
    def __init__(self, weight: Optional[torch.Tensor] = None, gamma: float = 2.0):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # targets: [B] long
        logp = F.log_softmax(logits, dim=1)
        p = torch.exp(logp)
        # pick p_t
        pt = p.gather(1, targets.view(-1, 1)).squeeze(1)
        logpt = logp.gather(1, targets.view(-1, 1)).squeeze(1)

        focal = (1.0 - pt) ** self.gamma
        loss = -focal * logpt

        if self.weight is not None:
            w = self.weight.gather(0, targets)
            loss = loss * w

        return loss.mean()


def compute_class_weights(y: np.ndarray, mode: str, beta: float = 0.999, eps: float = 1e-8) -> np.ndarray:
    """
    Returns weights per class, shape [C].
    modes:
      - none
      - inverse
      - balanced      (your formula: total/(C*count))
      - effective_num (Cui et al.)
    """
    classes, counts = np.unique(y, return_counts=True)
    C = int(classes.max()) + 1
    cnt = np.zeros(C, dtype=np.float64)
    cnt[classes] = counts
    total = float(cnt.sum())

    if mode == "none":
        w = np.ones(C, dtype=np.float64)

    elif mode == "inverse":
        w = np.array([1.0 / max(cnt[c], 1.0) for c in range(C)], dtype=np.float64)
        w = w / (w.mean() + eps)

    elif mode == "balanced":
        w = total / (C * cnt + eps)
        w = w / (w.mean() + eps)

    elif mode == "effective_num":
        w = np.zeros(C, dtype=np.float64)
        for c in range(C):
            n = cnt[c]
            w[c] = 0.0 if n <= 0 else (1.0 - beta) / (1.0 - (beta ** n))
        w = w / (w.mean() + eps)

    else:
        raise ValueError(f"Unknown class_weight_mode: {mode}")

    return w.astype(np.float32)


def crossval_graph_cls_progress(
    dataset,
    model_name="gcn2",
    hidden_dim=128,
    lr=0.0005, #5e-4,
    weight_decay=0.0, #5e-4,
    epochs=60,
    batch_size=8,
    n_folds=5,
    num_workers=4,
    pin_memory=True,
    show_batch_bar=True,
    seed=42,
    DEBUG=True,
    out_channels=None,
    log_path=None,   # 👈 NEW: path del file di log (o None per disattivare)
    save_dir=None,
    tag="GCN_GRN_forcepos",
    save_best_each_fold=True,
):
    """
    Cross-validation per classificazione di grafi (multiclasse) con:
    - modello che restituisce n_classes logits per grafo
    - CrossEntropyLoss (con class weights opzionali)
    - dataset già eventualmente bilanciato a monte (undersampling)
    """
    import gc, time
    from datetime import timedelta
    from tqdm.auto import tqdm

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    print(f"Running on device: {device}")

    # NEW: lista di righe da salvare su file
    log_lines = []
    # header per il file txt (TSV)
    header = "\t".join([
        "fold",
        "epoch",
        "loss",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "balanced_accuracy",
        "fold_time_sec",
    ])
    log_lines.append(header)
    
    # ---- y_all senza creare tutti i Data ----
    y_all = None
    try:
        files = getattr(dataset, "files", None)
        labels_map = getattr(dataset, "labels", None) or getattr(dataset, "labels_map", None)
        if files is not None and labels_map is not None:
            y_all = np.array([int(labels_map[p.stem.split('_')[0]]) for p in files], dtype=int)
    except Exception:
        y_all = None

    if y_all is None:
        y_all = np.array([int(dataset[i].y.item()) for i in range(len(dataset))], dtype=int)
    unique_labels = np.unique(y_all)
    n_classes = int(unique_labels.max() + 1)
    if not np.array_equal(unique_labels, np.arange(n_classes)):
        raise ValueError(f"Labels non contigue o non in [0..K-1]. Trovate={unique_labels}. Attese={list(range(n_classes))}.")

    # set output channels automatically
    if out_channels is None:
        out_channels = n_classes


    # input dimension
    print(dataset[0])
    #print(f" shape dataset: {dataset.shape}")
    first_data = dataset[0]
    if DEBUG:
        print("Shape first_data.x:", first_data.x.shape)
    #in_channels = int(first_data.x.size(1))
    in_channels = first_data.x.size(1)
    del first_data
    gc.collect()

    if DEBUG:
        print("⚠️ START DEBUG")
        print(f"Len dataset: {len(dataset)}")
        print(f"Len labels: {len(y_all)}")
        print(f"GCN PARAMETERS: in_channels - hid_dim: {in_channels} - {hidden_dim}")
        print("END DEBUG ⚠️")

    # ---- factory del modello ----
    def make_model():
        name = model_name.lower()
        if name == "gcn":
            return GCNGraphClassifier(in_channels, hidden_dim, out_channels=out_channels)
        elif name == "gcn2":
            return GCN2GraphClassifier(in_channels, hidden_dim, out_channels=out_channels, dropout = 0.2)
        elif name == "sage":
            return GraphSAGEGraphClassifier(in_channels, hidden_dim, out_channels=out_channels)
        elif name == "gat":
            return GATGraphClassifier(in_channels, hidden_dim, out_channels=out_channels)
        else:
            raise ValueError("model_name must be: gcn | sage | gat")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_metrics = []
    total_start = time.perf_counter()

    pin = bool(pin_memory)

    # ---- loop sui fold ----
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.zeros_like(y_all), y_all), 1):
        fold_start = time.perf_counter()

         # NEW: log locale per questo fold, da arricchire con fold_time a fine fold
        fold_epoch_logs = []   # (epoch, loss, metrics_dict)
        
        # subset per train e test
        train_subset = torch.utils.data.Subset(dataset, train_idx)
        test_subset  = torch.utils.data.Subset(dataset, test_idx)

        # distribuzione delle classi nel fold (per controllo)
        if DEBUG:
            y_train_fold = y_all[train_idx]
            y_test_fold  = y_all[test_idx]
            u_train, c_train = np.unique(y_train_fold, return_counts=True)
            u_test,  c_test  = np.unique(y_test_fold,  return_counts=True)
            print(f"\n[FOLD {fold_idx}]")
            print(f"  Train distribution: {dict(zip(u_train, c_train))}  (tot={len(train_subset)})")
            print(f"  Test  distribution: {dict(zip(u_test,  c_test))}  (tot={len(test_subset)})")
            print("-------------------------------------------------------------")

        # DataLoader standard (niente sampler, ci appoggiamo sul dataset già ridotto/bilanciato)
        train_loader = DataLoader(
            train_subset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin,
        )
        test_loader = DataLoader(
            test_subset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin,
        )

        # modello e ottimizzatore
        model = make_model().to(device)
        '''
        # calcolo pos_weight per BCE: minoritaria = label 0
        # (se cambi mapping ricordati di aggiornare questa parte)
        y_train_fold = y_all[train_idx]
        count_0 = (y_train_fold == 0).sum()
        count_1 = (y_train_fold == 1).sum()
        if count_0 == 0 or count_1 == 0:
            # fallback nel caso estremo in cui in un fold manchi una classe
            pos_weight_value = 1.0
        else:
            # pos_weight = #neg / #pos = count_1 / count_0 se consideriamo "1" la classe rara
            # ma noi sotto facciamo y_bin = 1 - y, quindi:
            #   y=0 (minoritaria) -> y_bin=1 (positiva)
            #   y=1 (maggioritaria)-> y_bin=0 (negativa)
            # quindi pos_weight = #neg / #pos = count_1 / count_0
            pos_weight_value = float(count_1 / count_0)*0.5

        pos_weight = torch.tensor([pos_weight_value], device=device, dtype=torch.float32)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        '''
        #applicando weights
        y_train_fold = y_all[train_idx]
        '''
        class_counts = np.bincount(y_train_fold, minlength=n_classes)
        total = class_counts.sum()
        # peso inversamente proporzionale alla frequenza
        class_weights = total / (n_classes * class_counts + 1e-8)
        # ad esempio se abbiamo 15% / 85%, la 0 pesa ~2.8 rispetto alla 1
        class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
        '''
        w_np = compute_class_weights(y_train_fold, mode='inverse', beta=0.99)
        w = torch.tensor(w_np, dtype=torch.float32, device=device)
        
        #loss_fn=nn.CrossEntropyLoss(weight=class_weights)
        #opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = FocalLoss(weight=w, gamma=float(2.0))

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        # ------- EARLY STOPPING STATE -------
        patience = 12
        patience_counter = 0
        best_score = -float("inf")
        best_state_dict = None

        epoch_bar = tqdm(range(epochs),
                         desc=f"Fold {fold_idx}/{n_folds} | epochs",
                         ncols=140, leave=False)

        for epoch in epoch_bar:
            model.train()
            iterator = train_loader
            if show_batch_bar:
                iterator = tqdm(train_loader, desc=f"  Train batches @ epoch {epoch + 1}", ncols=140, leave=False)

            running_loss = 0.0
            n_batches = 0

            for batch in iterator:
                batch = batch.to(device, non_blocking=True)
                opt.zero_grad()
                # SANITY CHECK
                
                # ==== DEBUG: controlli su batch prima del forward ====
                #tqdm.write(f"DEBUG BEFORE FORWARD, BATCH.X= {batch.x}")
                check_finite("batch.x", batch.x)
                if hasattr(batch, "edge_attr"):
                    check_finite("batch.edge_attr", batch.edge_attr)
                # controllo anche su edge_weight che passo alla GCN
                
                # forward -> logits [batch, 1]
                if hasattr(batch, "edge_weight") and isinstance(model, GCN2GraphClassifier):
                    #print('IN HASH')
                    logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight) #attr[:, 0])
                else:
                    logits = model(batch.x, batch.edge_index, batch.batch)

                #logits = logits.view(-1)  # [batch]
                # ==== DEBUG: controlli sui logits ====
                
                if not torch.isfinite(logits).all():#torch.isnan(logits).any():
                    tqdm.write("[DEBUG] NaN/inf nei logits subito dopo il forward!")
                    tqdm.write(f"  logits sample: {logits[:5].detach().cpu().numpy()}")
                    tqdm.write(f"  x min/max: {batch.x.min().item()} / {batch.x.max().item()}")
                    tqdm.write(f"  edge_attr min/max: {batch.edge_attr[:,0].min().item()} / {batch.edge_attr[:,0].max().item()}")
                    raise RuntimeError("NaN/inf nei logits")
                '''
                # rimappo la classe rara (0) a 1 per BCE
                y_bin = 1 - batch.y.view(-1)  # y=0 ->1 (positiva), y=1 ->0 (negativa)
                y_bin = y_bin.float()
                '''
                y= batch.y.view(-1).long()
                #tqdm.write(f" size logits: {logits.shape} \n size y: {y.size()}")
                loss = loss_fn(logits, y)#y_bin)
                loss.backward()
                opt.step()

                running_loss += loss.item()
                n_batches += 1

            avg_loss = running_loss / max(n_batches, 1)

            # ---- mini-validazione sul test set del fold (come nel tuo codice) ----
            model.eval()
            preds_all, y_true = [], []
            with torch.no_grad():
                iterator = test_loader
                if show_batch_bar:
                    iterator = tqdm(test_loader, desc=f"mini Validation Test batches @ epoch {epoch + 1}",
                                    ncols=140, leave=False)

                for batch in iterator:
                    batch = batch.to(device, non_blocking=True)
                    if hasattr(batch, "edge_weight") and isinstance(model, GCNGraphClassifier):
                        logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight) #attr[:, 0])
                    else:
                        logits = model(batch.x, batch.edge_index, batch.batch)
                    ''' when using BCE
                    logits = logits.view(-1)
                    print(f"logits {logits}")
                    probs = torch.sigmoid(logits)
                    print(f"probs {probs}")
                    preds = (probs > 0.5).long()

                    # anche qui usiamo y_bin = 1 - y per coerenza con il training
                    y_bin = 1 - batch.y.view(-1)
                    preds_all.extend(preds.cpu().numpy())
                    y_true.extend(y_bin.cpu().numpy())
                    '''
                    preds = torch.argmax(logits, dim=1)          # predizione 0/1
                    
                    y = batch.y.view(-1).long() 
                    preds_all.extend(preds.cpu().numpy())
                    y_true.extend(y.cpu().numpy())
                    #print(f"logits: {logits[:5].detach().cpu().numpy()}")
                    #print(f"probs (classe 1): {probs[:5].detach().cpu().numpy()}")
                    #print(f"preds: {preds[:5].detach().cpu().numpy()}")

            preds_all = np.array(preds_all)
            y_true = np.array(y_true)
            metrics_epoch = _metrics_from(preds_all, y_true, n_classes)
            current_score = metrics_epoch.get("balanced accuracy", metrics_epoch.get("f1", 0.0))
            
            # NEW: salva i dati di questa epoca in memoria (per questo fold)
            fold_epoch_logs.append(
                (
                    epoch + 1,       # epoch index 1-based
                    avg_loss,        # loss media epoca
                    metrics_epoch,   # dict con accuracy, precision, recall, f1, balanced accuracy
                )
            )

            if DEBUG:
                from sklearn.metrics import confusion_matrix
                tqdm.write(f"[Fold {fold_idx}] Epoch {epoch + 1} mini-val balanced acc: {current_score:.3f}")
                tqdm.write(f"  loss: {avg_loss:.4f}")
                tqdm.write(f"  confusion matrix:\n{confusion_matrix(y_true, preds_all)}")

            epoch_bar.set_postfix({
                "epoch": epoch + 1,
                "loss": f"{avg_loss:.3f}",
                "accuracy": f"{metrics_epoch['accuracy']:.3f}",
                "bal acc": f"{metrics_epoch['balanced accuracy']:.3f}",
                "f1": f"{metrics_epoch['f1']:.3f}",
            })

            # ------- EARLY STOPPING CHECK -------
            if current_score > best_score:
                best_score = current_score
                patience_counter = 0
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            if patience_counter >= patience:
                if not show_batch_bar:
                    print(f"[Fold {fold_idx}] Early stopping at epoch {epoch + 1}/{epochs} "
                          f"(best_score={best_score:.4f})")
                break

        # ricarico i pesi migliori del fold
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        # ---- valutazione finale sul test set del fold ----
        model.eval()
        preds_all, y_true = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device, non_blocking=True)
                if hasattr(batch, "edge_weight") and isinstance(model, GCNGraphClassifier):
                    logits = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight) #attr[:, 0])
                else:
                    logits = model(batch.x, batch.edge_index, batch.batch)
                '''
                logits = logits.view(-1)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).long()

                y_bin = 1 - batch.y.view(-1)
                preds_all.extend(preds.cpu().numpy())
                y_true.extend(y_bin.cpu().numpy())
                '''
                preds = torch.argmax(logits, dim=1)

                #all_preds.extend(preds.cpu().numpy())
                #all_trues.extend(batch.y.view(-1).cpu().numpy())
                preds_all.extend(preds.cpu().numpy())
                y_true.extend(batch.y.view(-1).cpu().numpy())

        preds_all = np.array(preds_all)
        y_true = np.array(y_true)
        m = _metrics_from(preds_all, y_true, n_classes)
        fold_metrics.append(m)
        # ===== SAVE EXPLAINER ARTIFACTS (per fold) =====
        if save_dir is not None and save_best_each_fold:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)

            model_kwargs = {
                "in_channels": int(in_channels),
                "hidden_channels": int(hidden_dim),
                "out_channels": int(out_channels),
                "dropout": float(getattr(model, "dropout", 0.5)),
            }

            ckpt_obj = {
                "model_state_dict": model.state_dict(),
                "model_class": model.__class__.__name__,   # "GCNGraphClassifier"
                "model_kwargs": model_kwargs,
                "fold_id": int(fold_idx),
                "n_folds": int(n_folds),
                "seed": int(seed),
                "metrics": m,
                "train_idx": train_idx.tolist(),
                "test_idx": test_idx.tolist(),
            }

            ckpt_path = save_path / f"{tag}_fold{fold_idx}_checkpoint.pt"
            torch.save(ckpt_obj, ckpt_path)

            # If dataset has files list, save the sample ids for test fold (useful for explain scripts)
            files = getattr(dataset, "files", None)
            if files is not None:
                # NOTE: your earlier y_all uses p.stem.split('_')[0]
                train_files = [str(files[i]) for i in train_idx]
                test_files  = [str(files[i]) for i in test_idx]
                # sample_id extracted like in y_all
                train_sample_ids = [Path(p).stem.split("_")[0] for p in train_files]
                test_sample_ids  = [Path(p).stem.split("_")[0] for p in test_files]
            else:
                train_files = test_files = None
                train_sample_ids = test_sample_ids = None

            meta = {
                "checkpoint": str(ckpt_path),
                "fold_id": int(fold_idx),
                "n_folds": int(n_folds),
                "seed": int(seed),
                "metrics": m,
                "train_files": train_files,
                "test_files": test_files,
                "train_sample_ids": train_sample_ids,
                "test_sample_ids": test_sample_ids,
                "model_class": model.__class__.__name__,
                "model_kwargs": model_kwargs,
            }

            meta_path = save_path / f"{tag}_fold{fold_idx}_meta.json"
            meta_path.write_text(json.dumps(meta, indent=2))

            tqdm.write(f"[Fold {fold_idx}] Saved explainer artifacts:")
            tqdm.write(f" - {ckpt_path}")
            tqdm.write(f" - {meta_path}")
        
        # ===============================================
        fold_time = time.perf_counter() - fold_start
        tqdm.write(
            f"[Fold {fold_idx}/{n_folds}] "
            + ", ".join([f"{k}={v:.3f}" for k, v in m.items()])
            + f" | time={str(timedelta(seconds=int(fold_time)))}"
        )
        # LOG
        for (ep, ep_loss, ep_metrics) in fold_epoch_logs:
            log_lines.append("\t".join([
                str(fold_idx),
                str(ep),
                f"{ep_loss:.6f}",
                f"{ep_metrics['accuracy']:.6f}",
                f"{ep_metrics['precision']:.6f}",
                f"{ep_metrics['recall']:.6f}",
                f"{ep_metrics['f1']:.6f}",
                f"{ep_metrics['balanced accuracy']:.6f}",
                f"{fold_time:.2f}",  # stesso tempo per tutte le epoche del fold
            ]))
        # cleanup fold
        del train_loader, test_loader, model, opt, train_subset, test_subset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_time = time.perf_counter() - total_start
    keys = fold_metrics[0].keys()
    avg = {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}

    tqdm.write("—" * 72)
    tqdm.write("Average over folds: " + ", ".join([f"{k}={v:.3f}" for k, v in avg.items()]))
    tqdm.write(f"Total time: {str(timedelta(seconds=int(total_time)))}")
        # NEW: riga di media finale (fold='AVG', epoch='-')
    log_lines.append("\t".join([
        "AVG",
        "-",
        "nan",  # nessuna loss di epoca specifica qui
        f"{avg['accuracy']:.6f}",
        f"{avg['precision']:.6f}",
        f"{avg['recall']:.6f}",
        f"{avg['f1']:.6f}",
        f"{avg['balanced accuracy']:.6f}",
        f"{total_time:.2f}",
    ]))
        # NEW: scrivi il file di log se richiesto
    if log_path is not None:
        try:
            with open(log_path, "w") as f:
                f.write("\n".join(log_lines))
            tqdm.write(f"Saved training log to: {log_path}")
        except Exception as e:
            tqdm.write(f"⚠️ Could not write log file {log_path}: {e}")
    return avg, fold_metrics
