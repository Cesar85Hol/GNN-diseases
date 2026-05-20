#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=serics_gpu
#SBATCH --job-name=inex_CC15
#SBATCH --output=./slurm_outputs/0a_hvg_crossCancer_preparing_input_%j.out
#SBATCH --error=./slurm_outputs/0a_hvg_crossCancer_preparing_input_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases

# Esegui il container con GPU abilitata (--nv) e lancia lo script Lioness
apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/explainer_prepare_grn_input_correct.py \
    --parquet_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_crossCancer_hvg_1_5 \
    --gex_tsv /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/gex_matrix_total_hvg_pipeline_cc1_5.tsv \
    --force_positive \
    --out_meta_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/exp_meta_prepared_forcepos_CC15 \
    --out_gex_tsv /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/exp_gex_filtered_forcepos_10k_CC15.tsv.gz \
    --out_edges_npz_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/exp_edges_npz_forcepos_CC15 \
    --out_pos_parquet_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/exp_lioness_forcepos_parquet_norm_CC15
    #src/lioness_single_creation.py
