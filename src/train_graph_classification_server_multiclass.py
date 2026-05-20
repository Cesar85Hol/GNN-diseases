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

# import your models
from GNN_classificators import (
    GCNGraphClassifier,
    GraphSAGEGraphClassifier,
    GATGraphClassifier,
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
def _metrics_from_(preds, trues, n_classes):
    avg = "binary" if n_classes == 2 else "macro"
    metrics= {
        "accuracy": accuracy_score(trues, preds),
        "precision": precision_score(trues, preds, average=avg, zero_division=0),
        "recall": recall_score(trues, preds, average=avg, zero_division=0),
        "f1": f1_score(trues, preds, average=avg, zero_division=0),
        "balanced accuracy": balanced_accuracy_score(trues, preds),
    }
    if n_classes == 2:
        cm = confusion_matrix(trues, preds, labels=[0, 1])
        TN, FP, FN, TP = cm.ravel()
        # tassi per classe
        recall_0 = TN / (TN + FP) if (TN + FP) > 0 else 0.0  # specificity
        recall_1 = TP / (TP + FN) if (TP + FN) > 0 else 0.0  # sensitivity
        f1_0 = f1_score(trues, preds, pos_label=0, zero_division=0)
        f1_1 = f1_score(trues, preds, pos_label=1, zero_division=0)
        metrics.update({
            "recall_0": recall_0,
            "recall_1": recall_1,
            "f1_0": f1_0,
            "f1_1": f1_1,
        })
    return metrics
def crossval_graph_cls_progress_old2(
    dataset,
    model_name="gcn",
    hidden_dim=64,
    lr=1e-3,
    weight_decay=5e-4,
    epochs=60,
    batch_size=8,
    n_folds=5,
    num_workers=0,
    pin_memory=False,
    show_batch_bar=False,     # set True only if you want an inner bar per epoch
    seed=42,
):
    # ---- setup
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    print(f"Running on device: {device}")

    y_all = np.array([int(d.y.item()) for d in dataset])
    print(f"len yall: {len(y_all)}")
    print(f" unique labels read: {np.unique(y_all)}")
    n_classes = int(y_all.max() + 1)
    print(f"n_classes found: {n_classes}")
    in_channels = int(dataset[0].x.size(1))

    def make_model():
        name = model_name.lower()
        if name == "gcn":
            return GCNGraphClassifier(in_channels, hidden_dim, n_classes)
        elif name == "sage":
            return GraphSAGEGraphClassifier(in_channels, hidden_dim, n_classes)
        elif name == "gat":
            return GATGraphClassifier(in_channels, hidden_dim, n_classes)
        else:
            raise ValueError("model_name must be: gcn | sage | gat")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_metrics = []
    total_start = time.perf_counter()

    # Outer progress over folds
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.zeros_like(y_all), y_all), 1):
        fold_start = time.perf_counter()

        train_data = [dataset[i] for i in train_idx]
        test_data  = [dataset[i] for i in test_idx]

        train_loader = DataLoader(
            train_data, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
        )
        test_loader = DataLoader(
            test_data, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )
        print(f"Fold {fold_idx}: train size: {len(train_subset)}, test size: {len(test_subset)}")
        # print count of labels of train_subset and test_subset
        unique, counts = np.unique(y_all[train_idx], return_counts=True)
        print(f"Labels count: {dict(zip(unique, counts))}")

        model = make_model().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

        # Epoch progress bar (nested inside folds)
        epoch_bar = tqdm(
            range(epochs),
            desc=f"Fold {fold_idx}/{n_folds} | epochs",
            ncols=100,
            leave=False,             # don't leave epochs bars on screen
            dynamic_ncols=True,
        )

        for epoch in epoch_bar:
            ep_start = time.perf_counter()
            model.train()

            # optional inner bar by batches (disabled by default to reduce noise on HPC logs)
            iterator = train_loader
            if show_batch_bar:
                iterator = tqdm(train_loader, desc=f"  Train batches @ epoch {epoch+1}", ncols=90, leave=False)

            running_loss = 0.0
            n_batches = 0

            for batch in iterator:
                batch = batch.to(device, non_blocking=True)
                opt.zero_grad()

                if hasattr(batch, "edge_weight") and isinstance(model, GCNGraphClassifier):
                    out = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight)
                else:
                    out = model(batch.x, batch.edge_index, batch.batch)

                loss = F.cross_entropy(out, batch.y.view(-1))
                loss.backward()
                opt.step()

                running_loss += loss.item()
                n_batches += 1

            # simple validation each epoch (fast)
            model.eval()
            preds_all, y_true = [], []
            with torch.no_grad():
                for batch in test_loader:
                    batch = batch.to(device, non_blocking=True)
                    if hasattr(batch, "edge_weight") and isinstance(model, GCNGraphClassifier):
                        out = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight)
                    else:
                        out = model(batch.x, batch.edge_index, batch.batch)
                    preds_all.extend(out.argmax(dim=1).cpu().numpy())
                    y_true.extend(batch.y.view(-1).cpu().numpy())

            print(f"unique values in y_true: {np.unique(y_true)}")
            print(f"unique values in preds_all: {np.unique(preds_all)}")
            metrics_epoch = _metrics_from(np.array(preds_all), np.array(y_true), n_classes)
            ep_time = time.perf_counter() - ep_start

            # Update epoch bar postfix with quick stats
            avg_loss = running_loss / max(n_batches, 1)
            epoch_bar.set_postfix({
                "loss": f"{avg_loss:.4f}",
                "acc": f"{metrics_epoch['accuracy']:.3f}",
                "f1": f"{metrics_epoch['f1']:.3f}",
                "t/ep": str(timedelta(seconds=int(ep_time))),
            })

        # Final evaluation at the end of the fold (on test split)
        model.eval()
        preds_all, y_true = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device, non_blocking=True)
                if hasattr(batch, "edge_weight") and isinstance(model, GCNGraphClassifier):
                    out = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight)
                else:
                    out = model(batch.x, batch.edge_index, batch.batch)
                preds_all.extend(out.argmax(dim=1).cpu().numpy())
                y_true.extend(batch.y.view(-1).cpu().numpy())

        m = _metrics_from(np.array(preds_all), np.array(y_true), n_classes)
        fold_metrics.append(m)
        fold_time = time.perf_counter() - fold_start

        # Print a compact fold summary (one line) with timing
        tqdm.write(
            f"[Fold {fold_idx}/{n_folds}] "
            + ", ".join([f"{k}={v:.3f}" for k, v in m.items()])
            + f" | time={str(timedelta(seconds=int(fold_time)))}"
        )

    total_time = time.perf_counter() - total_start
    keys = fold_metrics[0].keys()
    avg = {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}

    tqdm.write("—" * 72)
    tqdm.write("Average over folds: " + ", ".join([f"{k}={v:.3f}" for k, v in avg.items()]))
    tqdm.write(f"Total time: {str(timedelta(seconds=int(total_time)))}")

    return avg, fold_metrics

def crossval_graph_cls_progress_old1(
    dataset,
    model_name="gcn",
    hidden_dim=64,
    lr=5e-4,
    weight_decay=5e-4,
    epochs=60,
    batch_size=8,
    n_folds=5,
    num_workers=4,
    pin_memory=True,
    show_batch_bar=True,
    seed=42,
    DEBUG=True,
    out_channels=2
):
    """
    Versione RAM-light:
    - evita di materializzare tutte le liste di Data
    - usa Subset + DataLoader per caricare grafi on-the-fly
    - calcola y_all senza costruire i grafi se dataset.files e dataset.labels esistono
    """
    import gc, time
    from datetime import timedelta
    from tqdm.auto import tqdm
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    print(f"Running on device: {device}")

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
    
    n_classes = int(y_all.max() + 1)
    
    first_data = dataset[0]
    in_channels = int(first_data.x.size(1))
    del first_data
    gc.collect()

    if out_channels is None:
        out_channels = n_classes

    #WEIGHTED TRANING
    class_counts = np.bincount(y_all) # --> bincount conta quante volte ci sono i valori unici in y_all -> sarà un array con i conteggi di ogni valore unico
    n_classes = len(class_counts)
    total = class_counts.sum()

    class_weights = total / (n_classes * class_counts)  # inverso alla frequenza
    #class_weights = np.array([1.11,1])
    #class_weights = class_counts.max()/class_counts
    class_weights = torch.tensor(class_weights, dtype=torch.float32)
    if DEBUG:
    # print dataset shape ⚠️

        print (f"⚠️ START DEBUG")
        print(f"Len dataset: {len(dataset)}")
        print(f"Len labels: {len(y_all)}")
        print(f"GCN PARAMETERS: in_channels - hid_dim - n_classes: {in_channels} - {hidden_dim} - {n_classes}")

        print(f"Tot classes: {n_classes}")
        print(f"class_weights: {class_weights}")
        print (f"END DEBUG ⚠️")
    def make_model():
        name = model_name.lower()
        if name == "gcn":
            return GCNGraphClassifier(in_channels, hidden_dim,out_channels)# n_classes)
        elif name == "sage":
            return GraphSAGEGraphClassifier(in_channels, hidden_dim, n_classes)
        elif name == "gat":
            return GATGraphClassifier(in_channels, hidden_dim, n_classes)
        else:
            raise ValueError("model_name must be: gcn | sage | gat")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_metrics = []
    total_start = time.perf_counter()

    pin = bool(pin_memory)
    pw = True if num_workers and num_workers > 0 else False
    pf = 2 if (num_workers and num_workers > 0) else None

    # ---- loop sui fold ----
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(np.zeros_like(y_all), y_all), 1):
        fold_start = time.perf_counter()

        # Subset-based loader -> nessuna lista in RAM
        train_subset = torch.utils.data.Subset(dataset, train_idx)
        test_subset  = torch.utils.data.Subset(dataset, test_idx)
                
        #modifica 3 --> WEIGHTED RANDOM SAMPLER
        ''' opzione 1 --> model don't learn
        y_train_fold=y_all[train_idx]
        class_counts_fold = np.bincount(y_train_fold)
        class_weights_fold= 1.0/class_counts_fold
        #class_weights_fold= class_counts.max()/class_counts_fold
        sample_weights=[class_weights_fold[y] for y in y_train_fold]
        '''
        # opzione 2
        # conteggio classi nel train del fold
        y_train_fold=y_all[train_idx]
        class_counts = np.bincount(y_train_fold)

        max_count = class_counts.max()             # 2125

        # peso per classe: maggiore frequenza -> peso 1, rara -> peso >1
        inv = max_count / class_counts   # es. [2125/375 ≈ 5.66, 1.0]

        # ora limitiamo per non farlo diventare troppo aggressivo
        inv = np.clip(inv, 1.0, 2.0)  # es. [2.0, 1.0]


        sample_weights = inv[y_train_fold]
        if DEBUG: print(f"weighted random sampler inv: {inv}")#class_weights_fold}")
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples= len(sample_weights),
            replacement=True,
        )
        #####################
        
        train_loader = DataLoader(
            train_subset, batch_size=batch_size, shuffle=True,#sampler=sampler,
            num_workers=num_workers, pin_memory=pin,
        )
        test_loader = DataLoader(
            test_subset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin,
        )

        
        if DEBUG:
            # print count of labels of train_subset and test_subset
            unique, counts = np.unique(y_all[train_idx], return_counts=True)
            print(f"Fold {fold_idx}: train size: {len(train_subset)}, test size: {len(test_subset)}")
            print(f"Train: Labels count: {dict(zip(unique, counts))}")
            unique, counts = np.unique(y_all[test_idx], return_counts=True)
            print(f"Test: Labels count: {dict(zip(unique, counts))}")

        model = make_model().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        # ------- EARLY STOPPING STATE -------
        patience = 20  # quante epoche senza miglioramento prima di fermare
        patience_counter = 0
        best_score = -float("inf")
        best_state_dict = None  # opzionale: salviamo i pesi migliori per il fold

        epoch_bar = tqdm(range(epochs),
                         desc=f"Fold {fold_idx}/{n_folds} | epochs",
                         ncols=140, leave=False)
        
        #WEIGHTED TRANING
        class_weights = class_weights.to(device)
        ################

        for epoch in epoch_bar:
            model.train()
            # optional inner bar by batches (disabled by default to reduce noise on HPC logs)
            iterator = train_loader
            if show_batch_bar:
                iterator = tqdm(train_loader, desc=f"  Train batches @ epoch {epoch + 1}", ncols=140, leave=False)
            running_loss=0
            n_batches=0
            for batch in iterator: #train_loader:
                batch = batch.to(device, non_blocking=True)
                ##DEBUG
                #if DEBUG: 
                    #labels = batch.y.view(-1).cpu().numpy()
                    #print("batch labels:", labels, "0:", (labels==0).sum(), "1:", (labels==1).sum())
                ## END DEBUG
                opt.zero_grad()
                if hasattr(batch, "edge_weight") and isinstance(model, GCNGraphClassifier):
                    out = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_attr[:,0])
                    logits= out.view(-1)
                else:
                    out = model(batch.x, batch.edge_index, batch.batch)
                
                #y_bin = 1 - batch.y
                #pos_w = torch.tensor([5.67], device=device, dtype=torch.float32)
                #loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
                #loss = loss_fn(logits, y_bin)
                loss = F.cross_entropy(out, batch.y.view(-1), weight=class_weights)
                loss.backward()
                opt.step()
                
                running_loss += loss.item()
                n_batches += 1

            # mini validazione
            model.eval()
            preds_all, y_true = [], []
            #tqdm.write("➡️  validazione in corso...")
            with torch.no_grad():
                iterator=test_loader
                if show_batch_bar:
                    iterator = tqdm(test_loader, desc=f"mini Validation  Test batches @ epoch {epoch + 1}", ncols=140, leave=False)
                
                for batch in iterator:#test_loader:
                    batch = batch.to(device, non_blocking=True)
                    if hasattr(batch, "edge_weight") and isinstance(model, GCNGraphClassifier):
                        ew = batch.edge_attr[:, 0]
                        out = model(batch.x, batch.edge_index, batch.batch, edge_weight=ew)
                        #out = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight)
                    else:
                        out = model(batch.x, batch.edge_index, batch.batch)
                    preds_all.extend(out.argmax(dim=1).cpu().numpy())
                    y_true.extend(batch.y.view(-1).cpu().numpy())
            metrics_epoch = _metrics_from(np.array(preds_all), np.array(y_true), n_classes)
            current_score = metrics_epoch.get("balanced accuracy", metrics_epoch.get("f1", 0.0))
            avg_loss = running_loss / max(n_batches, 1)
            if DEBUG: 
                tqdm.write(f"current_score mini val: {current_score}")
                tqdm.write(f" confusion matrix: {confusion_matrix(np.array(y_true), np.array(preds_all))}")
                tqdm.write(f"loss: {avg_loss}")
            #current_score = metrics_epoch.get("f1", metrics_epoch.get("accuracy", 0.0))
            
            #avg_loss = running_loss / max(n_batches, 1)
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
                # salva i pesi migliori del modello per questo fold (opzionale)
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1

            if patience_counter >= patience:
                # non miglioriamo da 'patience' epoche -> stop anticipato
                if not show_batch_bar:
                    print(f"[Fold {fold_idx}] Early stopping at epoch {epoch_id+1}/{epochs} "
                          f"(best_score={best_score:.4f})")
                break  # esci dal ciclo delle epoche
        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)

        # valutazione finale
        model.eval()
        preds_all, y_true = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device, non_blocking=True)
                if hasattr(batch, "edge_weight") and isinstance(model, GCNGraphClassifier):
                    ew = batch.edge_attr[:, 0]
                    out = model(batch.x, batch.edge_index, batch.batch, edge_weight=ew)
                    #out = model(batch.x, batch.edge_index, batch.batch, edge_weight=batch.edge_weight)
                else:
                    out = model(batch.x, batch.edge_index, batch.batch)
                preds_all.extend(out.argmax(dim=1).cpu().numpy())
                y_true.extend(batch.y.view(-1).cpu().numpy())
        m = _metrics_from(np.array(preds_all), np.array(y_true), n_classes)
        fold_metrics.append(m)
        fold_time = time.perf_counter() - fold_start
        tqdm.write(
            f"[Fold {fold_idx}/{n_folds}] "
            + ", ".join([f"{k}={v:.3f}" for k, v in m.items()])
            + f" | time={str(timedelta(seconds=int(fold_time)))}"
        )

        # cleanup fold
        del train_loader, test_loader, model, opt, train_subset, test_subset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_time = time.perf_counter() - total_start
    keys = fold_metrics[0].keys()
    avg = {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}

    tqdm.write("—" * 72)
    tqdm.write("Average over folds: " + ", ".join([f"{k}={v:.3f}" for k,v in avg.items()]))
    tqdm.write(f"Total time: {str(timedelta(seconds=int(total_time)))}")

    return avg, fold_metrics

def crossval_graph_cls_progress(
    dataset,
    model_name="gcn",
    hidden_dim=64,
    lr=5e-4,
    weight_decay=5e-4,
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
        class_counts = np.bincount(y_train_fold, minlength=n_classes)

        total = class_counts.sum()

        # peso inversamente proporzionale alla frequenza
        class_weights = total / (n_classes * class_counts + 1e-8)
        # ad esempio se abbiamo 15% / 85%, la 0 pesa ~2.8 rispetto alla 1

        class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
        
        loss_fn=nn.CrossEntropyLoss(weight=class_weights)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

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
                if hasattr(batch, "edge_weight") and isinstance(model, GCNGraphClassifier):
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
