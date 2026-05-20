#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=serics_gpu
#SBATCH --job-name=grnformer
#SBATCH --output=./slurm_outputs/grnformer_seq-like_test2_%j.out
#SBATCH --error=./slurm_outputs/grnformer_seq-like_test2_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases


# -----------------------
# Paths
# -----------------------
DATA_DIR=/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_seqLike-log2/
LABELS_JSON=/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels_3classes.json


# Esegui 2 script in sequenza, se fallisce il primo esegue il secondo

apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/run_train_LazyList_quick_advanced_multiclass.py \
    --model grnformer \
    --data_dir ${DATA_DIR} \
    --labels_json ${LABELS_JSON} \
    --epochs 30 \
    --lr 5e-4 \
    --batch_size 1 \
    --accum_steps 4 \
    --early_stop 8 \
    --log_dir logs_quick \
    --device cuda


# Esegui il container con GPU abilitata (--nv) e lancia lo script Lioness
#apptainer exec --nv gnn-container_gpu_2710.sif \
#    python3 -u src/run_train_LazyList_withgex.py
#    python3 -u src/run_train_LazyList_balanced.py
