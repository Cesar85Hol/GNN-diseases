#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --partition=serics_gpu
#SBATCH --job-name=expl_gnn
#SBATCH --output=./slurm_outputs/3b_expl_running_leukemia%j.out
#SBATCH --error=./slurm_outputs/3b_expl_running_leukemia%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G

# Vai nella cartella del progetto (fondamentale!)
cd /home/smilies/thesis/yrigoyen/gnn-diseases

# Esegui il container con GPU abilitata (--nv) e lancia lo script Lioness
apptainer exec --nv gnn-container_gpu_060326.sif \
    python3 -u src/explainer_graph_classifier.py \
    --ckpt explain_artifacts_grn_gcn2_finaltest_leukemia2/finaltest_GCN2_GRN_forcepos_leukemia2_fold1_checkpoint.pt \
    --gene_names data/processed/exp_meta_prepared_forcepos/gene_names.json \
    --gex_tsv data/processed/exp_gex_filtered_forcepos_10k.tsv.gz \
    --labels_json data/processed/y_labels_3classes.json \
    --edges_npz_dir data/processed/exp_edges_npz_forcepos \
    --num_classes 3 \
    --device cuda \
    --outdir explain_outputs/fold1 \
    --run_gnnexplainer --gmt data/explain_in/h.all.v2023.2.Hs.symbols.gmt --gnnexp_epochs 200 --gnnexp_max_per_class 120
        
    #src/lioness_single_creation.py
    #--run_shap_like --shap_samples 128 --shap_max_per_class 400 \
