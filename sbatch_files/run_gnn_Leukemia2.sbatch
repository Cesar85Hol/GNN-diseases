#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=serics_gpu
#SBATCH --job-name=lion_3class_gat
#SBATCH --output=./slurm_outputs/train_GAT_know-like_test2_multiclas_%j.out
#SBATCH --error=./slurm_outputs/train_GAT_know-like_test2_multiclas_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases

# Esegui 2 script in sequenza, se fallisce il primo esegue il secondo

apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/run_train_LazyList_balanced_multiclass2.py


# Esegui il container con GPU abilitata (--nv) e lancia lo script Lioness
#apptainer exec --nv gnn-container_gpu_2710.sif \
#    python3 -u src/run_train_LazyList_withgex.py
#    python3 -u src/run_train_LazyList_balanced.py
