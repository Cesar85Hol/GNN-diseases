#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=gpu_a40
#SBATCH --job-name=expl_inputs
#SBATCH --output=./slurm_outputs/3a_expl_preparing_input_%j.out
#SBATCH --error=./slurm_outputs/3a_expl_preparing_input_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases

# Esegui il container con GPU abilitata (--nv) e lancia lo script Lioness
apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/explainer_prepare_grn_input.py \
    --parquet_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_norm \
    --gex_tsv /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/gex_matrix_total_fpkm-log2.tsv \
    --force_positive \
    --out_meta_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/_exp_meta_prepared_forcepos \
    --out_gex_tsv /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/_exp_gex_filtered_forcepos_10k.tsv.gz \
    --out_edges_npz_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/_exp_edges_npz_forcepos \
    --out_pos_parquet_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/_exp_lioness_forcepos_parquet_norm
    #src/lioness_single_creation.py
