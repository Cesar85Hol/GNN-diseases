#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=serics_gpu
#SBATCH --job-name=crossC_GridSearch
#SBATCH --output=./slurm_outputs/2_GRID_SEARCH_GCN2_crossCancer_%j.out
#SBATCH --error=./slurm_outputs/2_GRID_SEARCH_GCN2_crossCancer_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases


# -----------------------
# Paths
# -----------------------
DATA_DIR=/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_crossCancer/
LABELS_JSON=/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels_crossCancer_centrality.json


# Esegui 2 script in sequenza, se fallisce il primo esegue il secondo

apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/run_train_quick_search_gcn2.py \
    --data_dir ${DATA_DIR} \
    --labels_json ${LABELS_JSON} \
    --expr_path /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/gex_matrix_crossCancer_centrality.tsv \
    --out_dir hparam_gcn2_quick-crossCancer \
    --max_trials 24 \
    --batch_size 1 \
    --num_workers 1 \

