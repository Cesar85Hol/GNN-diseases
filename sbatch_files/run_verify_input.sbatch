#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=gpu_a40
#SBATCH --job-name=stats_CC_lio
#SBATCH --output=./slurm_outputs/0a1_CC_hv_verify_inference_fold5_%j.out
#SBATCH --error=./slurm_outputs/0a1_CC_hv_verify_inference_fold_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases

# Esegui il container con GPU abilitata (--nv) e lancia lo script Lioness
apptainer exec --nv gnn-container_gpu_2710.sif \
    python3 -u src/verify_ckpt_test_inference.py \
  --ckpt /home/smilies/thesis/yrigoyen/gnn-diseases/explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality_hvg_1_5/finaltest_GCN2_GRN_forcepos_crossCancer_CV_hvg_1_5_fold5_checkpoint.pt \
  --fold_meta_json /home/smilies/thesis/yrigoyen/gnn-diseases/explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality_hvg_1_5/finaltest_GCN2_GRN_forcepos_crossCancer_CV_hvg_1_5_fold5_meta.json \
  --labels_json /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/y_labels_crossCancer_centrality_balanced_1_5.json \
  --gene_names /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/exp_meta_prepared_forcepos_CC15/gene_names.json \
  --gex_tsv /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/exp_gex_filtered_forcepos_10k_CC15.tsv.gz \
  --edges_npz_dir /home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/exp_edges_npz_forcepos_CC15 \
  --device cuda \
  --save_preds_json /home/smilies/thesis/yrigoyen/gnn-diseases/explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality_hvg_1_5/debug_fold5_preds.json