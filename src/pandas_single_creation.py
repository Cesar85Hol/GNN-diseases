import pandas as pd
import os
from netZooPy.panda.panda import Panda
from tqdm import tqdm
import torch

import torch
#%% #CREATING 1 PANDA OBJECT FOR EACH CASE ID
input_path = '../data/processed/'
expr_matrix = pd.read_csv(input_path + 'expression_matrix_AllNormal.tsv', sep='\t', index_col=0)  #expression_matrix_total.tsv
sample_sheet = pd.read_csv(input_path + 'sample_sheet_AllNormal.tsv', sep='\t', index_col=0)

# Filter expression matrix to only include samples in sample sheet
files = sample_sheet['File Name'].apply(lambda x: x.split('.')[0]).to_list()
expr_matrix_filtered = expr_matrix[[col for col in files if col in expr_matrix.columns]]

# print expression matrix shape
print(f"Filtered expression matrix shape: {expr_matrix_filtered.shape}")

# intersection of common files
# transpose expression matrix --> (cases, genes)  sample cases as rows and genes as columns
expr_matrix_filtered_T = expr_matrix_filtered.T

# getting labels
y= sample_sheet['Tissue Type']
y.index = files

# find intersection of indices
common_indices = expr_matrix_filtered_T.index.intersection(y.index)
# filter both dataframes to only include common indices
expr_matrix_filtered_T = expr_matrix_filtered_T.loc[common_indices]
y = y.loc[common_indices]

'''
# updating y_labels.json
# UPDATING Y_LABELS
y_dict = {idx: 0 if label == 'Normal' else 1 for idx, label in y.items()}
import json
# Load y_labels.json into a dictionary
with open('../data/processed/y_labels.json', 'r') as f:
    y_dict_imported = json.load(f)

print(f"Loaded {len(y_dict_imported)} labels")

# add missing items from y_dict to y_dict_imported
for key, value in y_dict.items():
    if key not in y_dict_imported:
        y_dict_imported[key] = value

print(f"Updated y_labels.json with {len(y_dict_imported)} labels")
output_path = '../data/processed/y_labels_updated.json'
with open(output_path, 'w') as f:
    json.dump(y_dict_imported, f, indent=2)
print(f"Labels dictionary saved to {output_path}")

'''

# print shapes
print(f"Expression matrix shape: {expr_matrix_filtered_T.shape}")
print(f"Sample type shape: {y.shape}")

gexpress_not0 = expr_matrix_filtered[expr_matrix_filtered.sum(axis=1) > 0]
print(f"dimensions of gexpress after removing rows with all 0s: {gexpress_not0.shape}")

name='Leukemia'
input_path= os.path.join(os.getcwd(), "../data/processed/forGRN")
ppi_path = os.path.join(input_path, name+"_ppi_DGE.tsv") # PPI
motif_path = os.path.join(input_path, name+"_tf_bindings_promoters_DGE.tsv") # MOTIF

# detecting pandas
gex=gexpress_not0.copy()
print(f"tot genes in expression df: {gex.shape[0]}")

ppi = pd.read_csv(ppi_path, sep="\t", header=None, index_col=None)
motif = pd.read_csv(motif_path, sep="\t", header=0, index_col=False)

gex = gex[gex.index.isin(ppi[0]) | gex.index.isin(ppi[1]) | gex.index.isin(motif['Gene']) | gex.index.isin(motif['TF'])]
print(f"tot genes in expression df after filtering with ppi and motif data: {gex.shape[0]}")
print(f"gex dimensions genes x cases: {gex.shape}")

#%% CREATING PANDAS OBJECTS

output_panda_df='../data/processed/panda_per_sample_Normal/'
import time
cases=gex.columns.to_list()
panda_networks=[]
panda_networks_df=[]
start = time.time()
start_case=0
end_case=len(cases)
device = 'gpu' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
for case in tqdm(cases[start_case:end_case], desc='Creating PANDA df '):
    #print(f"Creating PANDA object for case: {case}")
    gex_case = gex[[case]]
    panda_obj_case = Panda(gex_case, motif, ppi,computing=device, precision='single',save_tmp=True,save_memory = False, remove_missing=False, keep_expression_matrix = False)
    panda_df = pd.DataFrame(panda_obj_case.export_panda_results, columns=["tf", "gene", "motif", "force"])
    name=output_panda_df+case+"_panda.csv"
    panda_df.to_csv(name)
    #panda_networks.append(panda_obj_case)
    #panda_networks_df.append(panda_df)
end = time.time()
print(f"Time taken to create PANDA {end_case-start_case} objects is: {end - start} seconds")

