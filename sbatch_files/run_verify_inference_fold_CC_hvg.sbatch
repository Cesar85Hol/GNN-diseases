#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=gpu_a40
#SBATCH --job-name=inf_Leu
#SBATCH --output=./slurm_outputs/00_inference_Leuk_%j.out
#SBATCH --error=./slurm_outputs/00_inference_Leuk_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases

# Esegui il container con GPU abilitata (--nv) e lancia lo script Lioness
apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/infer_checkpoint_test_fold.py \
  --ckpt  /home/smilies/thesis/yrigoyen/gnn-diseases/explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality_hvg_1_5/finaltest_GCN2_GRN_forcepos_crossCancer_CV_hvg_1_5_fold5_checkpoint.pt\
  --fold_meta_json  /home/smilies/thesis/yrigoyen/gnn-diseases/explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality_hvg_1_5/finaltest_GCN2_GRN_forcepos_crossCancer_CV_hvg_1_5_fold5_meta.json\
  --parquet_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_crossCancer_hvg_1_5 \
  --gex_tsv /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/exp_gex_filtered_forcepos_10k_CC15.tsv.gz \
  --labels_json /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels_crossCancer_centrality_balanced_1_5.json \
  --global_mean 0.4701047338956614 \
  --global_std 2.1721654950490605 \
  --device cuda \
  --outdir /home/smilies/thesis/yrigoyen/gnn-diseases/inference_outputs_CrossCancer_hvg_fold5