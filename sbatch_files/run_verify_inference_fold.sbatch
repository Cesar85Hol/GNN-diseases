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
  --ckpt  /home/smilies/thesis/yrigoyen/gnn-diseases/explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality/finaltest_GCN2_GRN_forcepos_crossCancer_CV_fold3_checkpoint.pt\
  --fold_meta_json  /home/smilies/thesis/yrigoyen/gnn-diseases/explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality/finaltest_GCN2_GRN_forcepos_crossCancer_CV_fold3_meta.json\
  --parquet_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_crossCancer \
  --gex_tsv /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/gex_matrix_crossCancer_centrality.tsv \
  --labels_json /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels_crossCancer_centrality.json \
  --global_mean 0.23308519403035835 \
  --global_std 1.585186969087668 \
  --device cuda \
  --outdir /home/smilies/thesis/yrigoyen/gnn-diseases/inference_outputs_CrossCancer_fold3