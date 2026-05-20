#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=serics_gpu
#SBATCH --job-name=Lio_GridSearch
#SBATCH --output=./slurm_outputs/GRID_SEARCH_GCNknow-like_%j.out
#SBATCH --error=./slurm_outputs/GRID_SEARCH_GCNknow-like_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases


# -----------------------
# Paths
# -----------------------
DATA_DIR=/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_norm/
LABELS_JSON=/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels_3classes.json


# Esegui 2 script in sequenza, se fallisce il primo esegue il secondo

apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/run_train_quick_search.py \
    --data_dir ${DATA_DIR} \
    --labels_json ${LABELS_JSON} \
    --expr_path /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/gex_matrix_total_fpkm-log2.tsv \
    --out_dir hparam_gcn_quick-know-like \
    --max_trials 24
