#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=serics_gpu
#SBATCH --job-name=reduce_pos_lioness
#SBATCH --output=./slurm_outputs/reducing_lioness_positive_%j.out
#SBATCH --error=./slurm_outputs/reducing_lioness_positive_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases

# Esegui 2 script in sequenza, se fallisce il primo esegue il secondo

apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/save_lioness_files_positives.py


# Esegui il container con GPU abilitata (--nv) e lancia lo script Lioness
#apptainer exec --nv gnn-container_gpu_2710.sif \
#    python3 -u src/run_train_LazyList_withgex.py
#    python3 -u src/run_train_LazyList_balanced.py
