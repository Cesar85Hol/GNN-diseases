# GNN-based Cancer Classification via Sample-Specific Gene Regulatory Networks

Thesis project — Politecnico di Torino.  
Graph Neural Network classification of cancer subtypes using sample-specific Gene Regulatory Networks (GRNs) derived from RNA-seq data via PANDA/LIONESS.

Two experimental settings are covered:
- **Leukemia** — 3-class classification (AML, ALL, Normal) using TARGET RNA-seq data
- **Cross-Cancer** — multi-cancer classification using TCGA RNA-seq data with a Highly Variable Genes (HVG) pipeline

---

## Pipeline overview

```
[GDC Portal]                    LOCAL
     │
     ▼
Step 1.  Data download              ← GDC portal / GDC API  →  data/raw/
     │
     ▼
Step 2.  Preprocessing & HVG        ← notebooks/GRN_Creation.ipynb
         selection                    notebooks/dataset_process_4_GRN_Seurat_crossCancer.ipynb
                                       src/data_preprocess.py
     │
     ▼
Step 3.  Motif / PPI extraction     ← src/motif_ppi_extraction.py
         (Ensembl, STRING, BEDTools)   data/processed/forGRN/
     │
     ▼
Step 4.  PANDA bulk GRN             ← src/run_panda.py
         (exploration)                 notebooks/GRN_Creation.ipynb
                                       notebooks/PANDA_GRNs_Analysis.ipynb
     │
     ▼  ─────────────────── HPC from here ───────────────────
     │
Step 5.  LIONESS per-sample GRNs    ← sbatch_files/run_lioness.sbatch
         → one parquet per sample      src/lioness_single_creation.py
     │
     ▼
Step 5b. Filter positive edges      ← sbatch_files/run_filter_lioness_positive.sbatch
                                       src/save_lioness_files_positives.py
     │
     ├── [optional] Step 6. Hyperparameter search  ← sbatch_files/run_hyper_param_search_*.sbatch
     │
     ▼
Step 7.  GNN training               ← sbatch_files/run_1_gnn_Leukemia_finaltest.sbatch
         (cross-validation)            sbatch_files/run_02_gnn_CrossCancer_CV_finaltest.sbatch
                                       sbatch_files/run_02_gnn_CrossCancer_hvg_1_5_CV_finaltest.sbatch
     │
     ▼
Step 8.  Prepare explainability     ← sbatch_files/run_explainer_prepare_input.sbatch
         input                         src/explainer_prepare_grn_input_correct.py
     │
     ▼
Step 9.  Run GNN explainers         ← sbatch_files/run_explainer_models_mod_CrossCancer*.sbatch
         IG, Saliency, SHAP,           src/explainer_graph_classifier_new.py
         GNNExplainer
     │
     ▼  ─────────────────── back LOCAL ───────────────────────
     │
Step 10. Results analysis           ← notebooks/results.ipynb
                                       load_artifacts_and_explain.py
```

---

## Repository structure

```
gnn-diseases-clean/
├── data/
│   ├── raw/
│   │   └── downloaded/              # TF, Cofactor, Paralog reference lists (AnimalTFDB4)
│   ├── processed/
│   │   ├── forGRN/                  # PPI & motif-binding TSVs (PANDA/LIONESS priors)
│   │   │   ├── crossCancer/         # Cross-cancer network priors (centrality / diversity)
│   │   │   └── hvg_pipeline/        # HVG-pipeline priors (cc1_5 version)
│   │   ├── sample_sheet_*.tsv       # Sample metadata
│   │   ├── y_labels*.json           # Sample labels (Leukemia 3-class, CrossCancer)
│   │   └── gex_matrix_total_hvg_pipeline_cc1_5.tsv  # HVG expression matrix
│   └── explain_in/
│       └── h.all.v2023.2.Hs.symbols.gmt  # MSigDB Hallmarks gene sets (GNNExplainer)
│
├── notebooks/
│   ├── dataset_process_4_GRN_Seurat_crossCancer.ipynb  # Cross-cancer preprocessing (Seurat/scanpy)
│   ├── GRN_Creation.ipynb                              # Leukemia data preprocessing, QC, PANDA creation
│   ├── GRN_Creation BreastCancer.ipynb                 # Breast cancer equivalent
│   ├── GRN_crossCancer.ipynb                           # Cross-cancer GRN creation
│   ├── PANDA_GRNs_Analysis.ipynb                       # PANDA network exploration & diagnostics
│   ├── ML_DL_GNN on gexpress norm - 3 classes.ipynb   # Leukemia GNN results
│   ├── ML_DL_GNN on gexpress norm - 3 classes-withExplain.ipynb  # + explainability
│   └── results.ipynb                                   # Final results & figures
│
├── src/
│   ├── data_preprocess.py                  # RNA-seq loading and filtering utilities
│   ├── normalize_gex.py                    # Gene expression normalisation (log2, z-score)
│   ├── motif_ppi_extraction.py             # Motif/PPI prior extraction (Ensembl, STRING, BEDTools)
│   ├── run_panda.py                        # Bulk PANDA GRN creation
│   ├── pandas_single_creation.py           # Per-sample PANDA helper
│   ├── lioness_single_creation.py          # LIONESS per-sample GRN generation (HPC)
│   ├── save_lioness_files_positives.py     # Filter LIONESS output to positive-force edges
│   ├── preprocess_raw_to_parquet.py        # CSV → Parquet conversion for LIONESS output
│   ├── analyze_force_distribution_lioness*.py  # LIONESS edge-weight statistics
│   ├── graph_csv_lazy_list.py              # Memory-efficient lazy graph loader (LazyGraphList)
│   ├── GNN_classificators.py              # GNN model definitions (GCN, GCN2, GIN, …)
│   ├── GNN_classificators_advanced.py     # Advanced GNN architectures (RGCN, NNConv, Transformer)
│   ├── utils.py / utils_multiclass.py     # Graph construction from LIONESS/PANDA, training utils
│   ├── train_graph_classification*.py     # Training loops
│   ├── run_train_*.py                     # Entry-point scripts for GNN training (HPC)
│   ├── explainer_run_train_LazyList_*.py  # Training + explainability combined entry points
│   ├── explainer_prepare_grn_input_correct.py  # Prepare GRN data for explainability (HPC)
│   ├── explainer_graph_classifier_new.py  # Run explainability methods (HPC)
│   ├── infer_checkpoint_test_fold.py      # Re-run inference on a saved fold checkpoint
│   └── verify_fold_alignment.py           # Sanity-check fold/sample alignment
│
├── sbatch_files/                    # SLURM job scripts for HPC (see "HPC workflow" below)
├── slurm_outputs/                   # SLURM stdout/stderr logs
│
├── environment.yml                  # Conda env — LOCAL preprocessing & notebooks
├── environment_tesi_full.yml        # Conda env — fully pinned (reproducibility)
├── Singularity.def                  # Singularity definition — Ubuntu + Miniconda base
├── Singularity_copy.def             # Singularity definition — GNN + CUDA (HPC training)
├── Singularity_copy_captum.def      # Singularity definition — GNN + CUDA + Captum (explainability)
├── load_artifacts_and_explain.py    # Load saved checkpoints and run light explanation locally
└── README.md
```

> **Not tracked by git** (see `.gitignore`): raw/processed expression matrices (`.tsv`, `.csv`, `.gz`),
> LIONESS parquet files, model checkpoints (`.pt`), NumPy arrays, Singularity `.sif` images.

---

## Environment setup

### Local — conda

Used for preprocessing, motif/PPI extraction, PANDA, and notebook analysis.

```bash
# create from the minimal spec (resolves latest compatible versions)
conda env create -f environment.yml
conda activate tesi_env

# — or — create from the fully pinned spec for exact reproducibility
conda env create -f environment_tesi_full.yml
conda activate tesi_env
```

Key packages: `scanpy`, `netZooPy` (PANDA/LIONESS), `torch`, `torch-geometric`, `pybedtools`, `bedtools`.

### HPC — Singularity / Apptainer

Two container flavours are provided. Build them once on the HPC (requires root or `--fakeroot`):

```bash
# Container for LIONESS generation and GNN training (CUDA 11.8)
apptainer build gnn-container_gpu_2710.sif Singularity_copy.def

# Container for explainability runs (same as above + captum)
apptainer build gnn-container_gpu_060326.sif Singularity_copy_captum.def
```

The `.def` files install Python 3.10 with PyTorch (CUDA 11.8), PyTorch Geometric, netZooPy, and all required packages via `pip`.

---

## Step-by-step workflow

### Step 1 — Data download (local)

Download RNA-seq count matrices and clinical metadata from the [GDC Data Portal](https://portal.gdc.cancer.gov/analysis_page?app=Downloads):
- **Leukemia**: TARGET program — AML, ALL, Normal tissue (~2000 cases)
- **Cross-Cancer**: TCGA program — multiple tumour types

You can place raw files under `data/raw/` but better to use GDC API to download cohorts and use your output directory

Reference annotation files already included in the repo (`data/raw/downloaded/`):
- `Homo_sapiens_TF.txt` / `Homo_sapiens_TF_protein.fasta` — transcription factors (AnimalTFDB4)
- `Homo_sapiens_Cof.txt` / `Homo_sapiens_Cof_protein.fasta` — co-factors
- `Homo_sapiens_paralog.txt` — paralog pairs

### Step 2 — Preprocessing & HVG selection (local)

Use the notebooks for exploratory preprocessing:
- [`notebooks/GRN_Creation.ipynb`](notebooks/GRN_Creation.ipynb) — Leukemia data preprocessing, QC, normalisation
- [`notebooks/GRN_Creation BreastCancer.ipynb`](<notebooks/GRN_Creation BreastCancer.ipynb>) — Breast cancer equivalent
- [`notebooks/dataset_process_4_GRN_Seurat_crossCancer.ipynb`](notebooks/dataset_process_4_GRN_Seurat_crossCancer.ipynb) — Cross-cancer integration via Seurat/scanpy, HVG selection, UMAP

Outputs written to `data/processed/`:
- `expression_matrix_total.tsv` — normalised expression matrix (genes × samples)
- `gex_matrix_total_hvg_pipeline_cc1_5.tsv` — HVG-filtered expression for cross-cancer
- `sample_sheet_filtered.tsv`, `sample_sheet_AllNormal.tsv` — sample metadata
- `y_labels*.json` — integer class labels per sample

### Step 3 — Motif & PPI extraction (local)

```bash
conda activate tesi_env
python src/motif_ppi_extraction.py
```

Queries the **Ensembl REST API** for gene coordinates, **STRING DB** for protein-protein interactions, and uses **pybedtools/BEDTools** to find TF–promoter overlaps. Outputs are already committed for the main experiments:

| File | Description |
|------|-------------|
| [`data/processed/forGRN/ppi_DGE_know-like.tsv`](data/processed/forGRN/ppi_DGE_know-like.tsv) | PPI edges — knowledge-based, Leukemia |
| [`data/processed/forGRN/tf_bindings_promoters_know-like.tsv`](data/processed/forGRN/tf_bindings_promoters_know-like.tsv) | Motif edges — knowledge-based, Leukemia |
| [`data/processed/forGRN/crossCancer/`](data/processed/forGRN/crossCancer/) | PPI & motif for cross-cancer (centrality / diversity variants) |
| [`data/processed/forGRN/hvg_pipeline/`](data/processed/forGRN/hvg_pipeline/) | PPI & motif for HVG pipeline |

### Step 4 — PANDA bulk GRN (local or HPC)

```bash
python src/run_panda.py          # bulk network (optional, for exploration)
python src/pandas_single_creation.py  # per-sample PANDA (if needed)
```

PANDA integrates the expression matrix, motif matrix, and PPI to produce a regulatory network.  
For large cohorts the LIONESS extension (next step) is preferred and PANDA is run internally by netZooPy. You can use notebook GRN_creation for PANDA creation and PANDA_GRNs_Analysis for digging into GRNs.

### Step 5 — LIONESS per-sample GRNs (HPC) ⬅ start of HPC section

> **Resource requirements**: 1 GPU, 16 CPUs, 128 GB RAM.

LIONESS uses PANDA as a base model and applies leave-one-out perturbation to derive a sample-specific regulatory network for every case. Each network is saved as a Parquet file (columns: `tf`, `gene`, `force`).

```bash
# Edit paths in the script if needed, then submit
sbatch sbatch_files/run_lioness.sbatch
```

Script: [`src/lioness_single_creation.py`](src/lioness_single_creation.py)  
Container: `gnn-container_gpu_2710.sif` (from [`Singularity_copy.def`](Singularity_copy.def))

Output directory on HPC: `data/processed/lioness_per_sample_parquet_*/`

### Step 5b — Filter to positive-force edges (HPC)

LIONESS edge weights (`force`) can be negative. Keeping only positive edges reduces storage by ~50 % and focuses the GNN on activating regulatory interactions.

```bash
sbatch sbatch_files/run_filter_lioness_positive.sbatch
```

Script: [`src/save_lioness_files_positives.py`](src/save_lioness_files_positives.py)  
Output: `data/processed/lioness_per_sample_parquet_know-like-positive/`

### Step 6 — (Optional) Hyperparameter search (HPC)

> **Resource requirements**: 1 GPU, 16 CPUs, 256 GB RAM.

This step is important to narrow down the search space — an exhaustive grid search can take weeks even on HPC. A 3-stage random search is implemented to identify the most promising hyperparameter configurations before the final training run.
```bash
sbatch sbatch_files/run_hyper_param_search_GCN2_MULTICLASS3.sbatch   # Leukemia
sbatch sbatch_files/run_hyper_param_search_GCN2_crossCancer.sbatch   # CrossCancer
```

Scripts: [`src/run_train_quick_search_gcn2.py`](src/run_train_quick_search_gcn2.py)

### Step 7 — GNN training (HPC)

> **Resource requirements**: 1 GPU, 32 CPUs, 128 GB RAM.

Stratified k-fold cross-validation. The entry-point scripts load LIONESS parquets lazily (via [`src/graph_csv_lazy_list.py`](src/graph_csv_lazy_list.py)), construct PyG `Data` objects on the fly with node features from the expression matrix, and train a GCN2 graph classifier.

```bash
# Leukemia — 3-class
sbatch sbatch_files/run_1_gnn_Leukemia_finaltest.sbatch

# Cross-Cancer — centrality variant
sbatch sbatch_files/run_02_gnn_CrossCancer_CV_finaltest.sbatch

# Cross-Cancer — HVG 1:5 balanced pipeline
sbatch sbatch_files/run_02_gnn_CrossCancer_hvg_1_5_CV_finaltest.sbatch
```

| sbatch | Python script | Experiment |
|--------|---------------|------------|
| [`run_1_gnn_Leukemia_finaltest.sbatch`](sbatch_files/run_1_gnn_Leukemia_finaltest.sbatch) | `src/explainer_run_train_LazyList_withgex_multiclass3_leuk.py` | Leukemia 3-class |
| [`run_02_gnn_CrossCancer_CV_finaltest.sbatch`](sbatch_files/run_02_gnn_CrossCancer_CV_finaltest.sbatch) | `src/explainer_run_train_LazyList_withgex_multiclass2.py` | Cross-Cancer centrality |
| [`run_02_gnn_CrossCancer_hvg_1_5_CV_finaltest.sbatch`](sbatch_files/run_02_gnn_CrossCancer_hvg_1_5_CV_finaltest.sbatch) | `src/explainer_run_train_LazyList_withgex_multiclass2_CC_hvg.py` | Cross-Cancer HVG |

Container: `gnn-container_gpu_2710.sif`  
Outputs: fold checkpoints (`.pt`) + fold metadata (`.json`) in `explain_artifacts_*/`

To re-run inference on a saved checkpoint:
```bash
sbatch sbatch_files/run_verify_inference_fold.sbatch
# script: src/infer_checkpoint_test_fold.py
```

### Step 8 — Prepare explainability input (HPC)

> **Resource requirements**: 1 GPU, 16 CPUs, 256 GB RAM.

Normalises LIONESS edge weights across samples, builds dense NPZ edge arrays, and saves a GEX subset — optimised for repeated explainability queries.

```bash
sbatch sbatch_files/run_explainer_prepare_input.sbatch
```

Script: [`src/explainer_prepare_grn_input_correct.py`](src/explainer_prepare_grn_input_correct.py)  
Key arguments: `--parquet_dir`, `--gex_tsv`, `--force_positive`, `--out_edges_npz_dir`, etc.

### Step 9 — Run GNN explainability (HPC)

> **Resource requirements**: 1 GPU, 16 CPUs, 256 GB RAM.

Four attribution methods are available: **Integrated Gradients** (Captum), **Saliency**, **SHAP-like**, **GNNExplainer**. Results are saved per fold.

```bash
# Full run (IG + Saliency + SHAP + GNNExplainer)
sbatch sbatch_files/run_explainer_models_mod_CrossCancer.sbatch

# SHAP only
sbatch sbatch_files/run_explainer_models_mod_CrossCancer_shap.sbatch

# GNNExplainer only
sbatch sbatch_files/run_explainer_models_mod_CrossCancer_gnnexpl.sbatch

# HVG variant
sbatch sbatch_files/run_explainer_models_mod_CrossCancer_hvg_IG.sbatch
sbatch sbatch_files/run_explainer_models_mod_CrossCancer_hvg_shap.sbatch
sbatch sbatch_files/run_explainer_models_mod_CrossCancer_hvg_gnnexpl.sbatch
```

Script: [`src/explainer_graph_classifier_new.py`](src/explainer_graph_classifier_new.py)  
Container: `gnn-container_gpu_060326.sif` (from [`Singularity_copy_captum.def`](Singularity_copy_captum.def))  
Gene-set enrichment uses MSigDB Hallmarks: [`data/explain_in/h.all.v2023.2.Hs.symbols.gmt`](data/explain_in/h.all.v2023.2.Hs.symbols.gmt)

### Step 10 — Results analysis (local) ⬅ back to local

```bash
conda activate tesi_env
jupyter notebook
```

- [`notebooks/results.ipynb`](notebooks/results.ipynb) — consolidated metrics, figures, UMAP of embeddings
- [`notebooks/ML_DL_GNN on gexpress norm - 3 classes.ipynb`](<notebooks/ML_DL_GNN on gexpress norm - 3 classes.ipynb>) — Leukemia GNN evaluation
- [`notebooks/ML_DL_GNN on gexpress norm - 3 classes-withExplain.ipynb`](<notebooks/ML_DL_GNN on gexpress norm - 3 classes-withExplain.ipynb>) — with explainability summaries

For lightweight local explanation (no GPU needed):

```bash
python load_artifacts_and_explain.py
```

---

## Data included in the repository
Important: data is put just per consultation, not all the files needed are uploaded (too big). You can consult them as per double check

| Path | Description |
|------|-------------|
| `data/raw/downloaded/` | TF, cofactor, paralog reference lists from [AnimalTFDB4](https://guolab.wchscu.cn/AnimalTFDB4/) |
| `data/processed/forGRN/` | Pre-computed PPI and TF-binding motif files (PANDA/LIONESS network priors) |
| `data/processed/y_labels*.json` | Sample class labels |
| `data/processed/sample_sheet_*.tsv` | Sample metadata |
| `data/processed/gex_matrix_total_hvg_pipeline_cc1_5.tsv` | HVG-filtered expression matrix (cross-cancer) |
| `data/explain_in/h.all.v2023.2.Hs.symbols.gmt` | MSigDB Hallmarks gene sets |

**Not included** (too large / generated): raw RNA-seq files, full expression matrices, LIONESS parquet files, model checkpoints, Singularity `.sif` images.

---

## Key dependencies

| Package | Purpose |
|---------|---------|
| `netZooPy` | PANDA & LIONESS GRN inference |
| `torch` / `torch-geometric` | GNN models and training |
| `captum` | Integrated Gradients and Saliency (explainability) |
| `scanpy` / `leidenalg` | Single-cell/bulk RNA-seq preprocessing |
| `pybedtools` / `bedtools` | TF–promoter overlap for motif extraction |
| `pyarrow` | Parquet I/O for LIONESS output |

---

## References

- [PANDA / LIONESS — netZooPy](https://github.com/netZoo/netZooPy)
- [GDC Data Portal](https://portal.gdc.cancer.gov)
- [AnimalTFDB4](https://guolab.wchscu.cn/AnimalTFDB4/#/Download)
- [STRING Protein Network](https://string-db.org)
- [MSigDB Hallmarks](https://www.gsea-msigdb.org/gsea/msigdb/)
- [PyTorch Geometric](https://pytorch-geometric.readthedocs.io)
- [Captum — Model Interpretability for PyTorch](https://captum.ai)
