#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=serics_gpu
#SBATCH --job-name=ex_cc_1
#SBATCH --output=./slurm_outputs/0a_CC_expl_models_gexpl_%j.out
#SBATCH --error=./slurm_outputs/0a_CC_expl_models_gexpl_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G

cd /home/smilies/thesis/yrigoyen/gnn-diseases

apptainer exec --nv gnn-container_gpu_060326.sif \
    python3 -u src/explainer_graph_classifier_new.py \
    --ckpt explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality/finaltest_GCN2_GRN_forcepos_crossCancer_CV_fold3_checkpoint.pt \
    --parquet_dir data/processed/lioness_per_sample_parquet_crossCancer \
    --gex_tsv data/processed/gex_matrix_crossCancer_centrality.tsv \
    --labels_json data/processed/y_labels_crossCancer_centrality.json \
    --fold_meta_json explain_artifacts_grn_gcn2_finaltest_crossCancer_centrality/finaltest_GCN2_GRN_forcepos_crossCancer_CV_fold3_meta.json \
    --split test \
    --num_classes 2 \
    --device cuda \
    --outdir explain_outputs_CrossCancer_centr/fold3_correct \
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
    #--run_shap_like \
