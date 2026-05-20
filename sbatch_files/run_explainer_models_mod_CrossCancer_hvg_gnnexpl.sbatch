#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=gpu_a40
#SBATCH --job-name=ex_cc_hvg
#SBATCH --output=./slurm_outputs/0a_hvg_expl_models_%j.out
#SBATCH --error=./slurm_outputs/0a_hvg_expl_models_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G

cd /home/smilies/thesis/yrigoyen/gnn-diseases

apptainer exec --nv gnn-container_gpu_060326.sif \
    python3 -u src/explainer_graph_classifier_new.py \
    --ckpt explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality_hvg_1_5/finaltest_GCN2_GRN_forcepos_crossCancer_CV_hvg_1_5_fold5_checkpoint.pt \
    --parquet_dir data/processed/lioness_per_sample_parquet_crossCancer_hvg_1_5 \
    --gex_tsv data/processed/gex_matrix_total_hvg_pipeline_cc1_5.tsv \
    --labels_json data/processed/y_labels_crossCancer_centrality_balanced_1_5.json \
    --fold_meta_json explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality_hvg_1_5/finaltest_GCN2_GRN_forcepos_crossCancer_CV_hvg_1_5_fold5_meta.json \
    --split test \
    --num_classes 2 \
    --device cuda \
    --outdir explain_outputs_CrossCancer_hvg_15_correct/fold5 \
    --run_gnnexplainer \
    --shap_max_per_class 20 \
    --shap_samples 32 \
    --gnnexp_epochs 150 \
    --gnnexp_max_per_class 40 \
    --gnnexplainer_top_k_edges 15000 \
    --gmt data/explain_in/h.all.v2023.2.Hs.symbols.gmt \
    --prob_threshold 0.0 \
    --baseline_mode median \
    --target_mode pred \
    --only_correct
    #    --run_shap_like \

