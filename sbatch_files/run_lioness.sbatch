#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=serics_gpu
#SBATCH --job-name=stats_CC_lio
#SBATCH --output=./slurm_outputs/0a_hvg_crossCancer_Liostats_%j.out
#SBATCH --error=./slurm_outputs/0a_hvg_crossCancer_Liostats_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases

# Esegui il container con GPU abilitata (--nv) e lancia lo script Lioness
apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/analyze_force_distribution_lioness.py 
    #lioness_single_creation.py
    #src/ analyze_force_distribution_lioness_thesis
