import pandas as pd
import os
from netZooPy.panda.panda import Panda
from tqdm import tqdm
import torch
from preprocess_raw_to_parquet import clean_force_series
import torch
from netZooPy.lioness.lioness import Lioness
import time
import pathlib
import h5py
import numpy as np
from pathlib import Path
#%% #CREATING 1 PANDA OBJECT FOR EACH CASE ID
#input_path = '../data/processed/'
input_path= '/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/'
#input_path='/Users/cesaraugustoseminarioyrigoyen/Documents/CORSI/DATA_SCIENCE_POLI/3_year/Thesis/gnn-diseases/data/processed/'
#expr_matrix = pd.read_csv(input_path + 'expression_matrix_total.tsv', sep='\t', index_col=0)  #expression_matrix_total.tsv
expr_matrix = pd.read_csv(input_path + 'gex_matrix_total_hvg_pipeline_cc1_5.tsv', sep='\t', index_col=0)  #expression_matrix_total.tsv
#expr_matrixN = pd.read_csv(input_path + 'expression_matrix_AllNormal.tsv', sep='\t', index_col=0)  #expression_matrix_total.tsv
#expr_matrix=pd.concat((expr_matrix,expr_matrixN),axis=1)

''' not necessary for cross cancer dataset
sample_sheet = pd.read_csv(input_path + 'sample_sheet_filtered.tsv', sep='\t', index_col=0)
sample_sheetN = pd.read_csv(input_path + 'sample_sheet_AllNormal.tsv', sep='\t', index_col=0)
sample_sheet=pd.concat((sample_sheet,sample_sheetN),axis=0)
sample_sheet=sample_sheet.drop_duplicates()

expr_matrix = expr_matrix.loc[:, ~expr_matrix.columns.duplicated(keep='first')]
print("Colonne uniche in expr_matrix:", expr_matrix.shape[1])
print("Righe uniche in sample_sheet:", sample_sheet.shape[0])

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

# print shapes
print(f"Expression matrix shape: {expr_matrix_filtered_T.shape}")
print(f"Sample type shape: {y.shape}")

gexpress_not0 = expr_matrix_filtered[expr_matrix_filtered.sum(axis=1) > 0]
print(f"dimensions of gexpress after removing rows with all 0s: {gexpress_not0.shape}")
'''
#=====LEUKEMIA DATA=======

name='Leukemia'
input_path= os.path.join(os.getcwd(), "data/processed/forGRN/hvg_pipeline")
ppi_path = os.path.join(input_path, "ppi_hvg_pipeline_cc1_5.tsv") # PPI ppi_hvg_pipeline
motif_path = os.path.join(input_path, "motif_hvg_pipeline_cc1_5.tsv") # MOTIF

'''old method
input_path= "..data/processed/forGRN"
ppi_path = os.path.join(input_path+ name+"_ppi_DGE.tsv") # PPI
motif_path = os.path.join(input_path+ name+"_tf_bindings_promoters_DGE.tsv") # MOTIF
'''
#==========================

'''
#=====CROSSCANCER DATA=======

name='crossCancer'
input_path= os.path.join(os.getcwd(), "data/processed/forGRN/crossCancer")
ppi_path = os.path.join(input_path, "ppi_DGE_know-like_central.tsv") # PPI
motif_path = os.path.join(input_path, "tf_bindings_promoters_know-like_central.tsv") # MOTIF
#motif_path = os.path.join(input_path, name+"_tf_bindings_promoters_DGE.tsv") # MOTIF
#===========================
'''

# detecting pandas
#gex=gexpress_not0.copy()
gex=expr_matrix.copy()
print(f"tot genes in expression df: {gex.shape[0]}")

ppi = pd.read_csv(ppi_path, sep="\t", header=None, index_col=None)
motif = pd.read_csv(motif_path, sep="\t", header=0, index_col=False)

genes_of_interest = set(ppi[0]) | set(ppi[1]) | set(motif['Gene']) | set(motif['TF'])
gex = gex.loc[gex.index.intersection(genes_of_interest)]

#gex = gex[gex.index.isin(ppi[0]) | gex.index.isin(ppi[1]) | gex.index.isin(motif['Gene']) | gex.index.isin(motif['TF'])]
print(f"tot genes in expression df after filtering with ppi and motif data: {gex.shape[0]}")
print(f"gex dimensions genes x cases: {gex.shape}")


#%% LIONESS
BASE_DIR = pathlib.Path(__file__).resolve().parent
output_lioness_df = "/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_crossCancer_hvg_1_5" #BASE_DIR / "data" / "processed" / "lioness_per_sample_parquet_norm"
#output_lioness_df='..data/processed/lioness_per_sample_parquet/'
print(f"output parquet lioness folder: {output_lioness_df}")
cases=gex.columns.to_list()
start = time.time()
start_case=0
end_case=len(cases)
device = 'gpu' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")
#gex_test=gex[cases[start_case:end_case]]

# gex_all: dataframe genes x samples (columns = sample IDs)
# motif, ppi: come li usavi già in PANDA (file o DataFrame)


panda_obj = Panda(
    expression_file=gex, #[start_case:end_case],#gex_test,    # può essere anche path del file
    motif_file=motif,
    ppi_file=ppi,
    computing=device,            # o 'cpu'
    precision='single',
    save_memory=False,
    save_tmp=True,
    remove_missing=False,
    keep_expression_matrix=True   # ⚠️ OBBLIGATORIO per Lioness
)
print(f"panda Object total created")
end = time.time()
print(f"Time taken to create PANDA object is: {end - start} seconds")

# Ora usi Lioness sull'oggetto Panda

BASE_DIR = pathlib.Path(__file__).resolve().parent
lioness_h5 = BASE_DIR.parent / "lioness_output" / "lioness_gex_norm.h5"
lioness_dir = "/home/smilies/thesis/yrigoyen/gnn-diseases/lioness_output" #BASE_DIR.parent / "lioness_output"
print(f"input path for raw input lioness: {lioness_dir}")

''' #commented for crossCancer
if lioness_h5.exists():
    print(f"Trovato file LIONESS esistente: {lioness_h5}, lo carico...") # il .h5 che salva non è h5 ma un csv in realta
   # with h5py.File(lioness_h5, "r") as f:
       # print("Dataset disponibili in lioness.h5:", list(f.keys()))
        # di solito il dataset principale si chiama 'network' o simile
        #data = f["network"][:]   # se il nome è diverso, usa quello stampato sopra
    # data ha forma (n_edges, n_samples)
    # le colonne sono i campioni, nell’ordine dei campioni in gex
    lioness_table = pd.read_csv(lioness_h5,
        sep="\t",          # se fosse spazio usa sep="\s+"
        header=0,          # prima riga = nomi dei sample
        dtype="float32"
    )
    print("lioness_table shape (edges x samples):", lioness_table.shape)
    
    common_samples = [c for c in gex.columns if c in lioness_table.columns]
    lioness_table = lioness_table[common_samples]
    print("lioness_table shape riordinata:", lioness_table.shape)
    #lioness_table = pd.DataFrame(data, columns=gex.columns)
else:
    print("Nessun lioness.h5 trovato, lancio LIONESS da zero...")
    start = time.time()
    lioness_obj = Lioness(
        panda_obj,
        computing=device,
        precision='single',
        save_dir=str(lioness_dir),
        save_fmt='npy',
        output='network',
        save_single=True,
        export_filename=None,
        ignore_final=True,
    )
    # calcola tutte le reti singole e salva l'h5
    # (se necessario, decommenta la riga seguente a seconda della versione di netZooPy)
    #lioness_obj.lioness_loop()
    end = time.time()
    print(f"Time taken to create LIONESS object is: {end - start} seconds")

    #lioness_table = lioness_obj.export_lioness_results
''' #commented for crossCancer

# Recuperi la matrice edge-by-sample con nomi TF/Gene come PANDA
#lioness_table = lioness_obj.export_lioness_results   # DataFrame: edges x samples

print("EXPORTING PARQUET FILES.....\n")

# Edge list base (unica, comune a tutti)
panda_base_df = pd.DataFrame(
    panda_obj.export_panda_results,
    columns=["tf", "gene", "motif", "force"]
)

# ci serve solo tf, gene, motif come metadati
edge_info = panda_base_df[["tf", "gene"]].copy()
edge_info["tf"]=edge_info["tf"].astype("category")
edge_info["gene"]=edge_info["gene"].astype("category")
	
#%% RUNNING LIONESS AND SAVING DATA
start=time.time()
out_dir = Path(output_lioness_df)
#out_dir = output_lioness_df
out_dir.mkdir(parents=True, exist_ok=True)

files = os.listdir(lioness_dir)
for sample_name in tqdm(files,desc='Creating Lioness parquet files'):
    # pesi per questo individuo
    # readn numpy file
    np_file = os.path.join(lioness_dir, sample_name)
    weights = np.load(np_file)
    weights = weights.astype("float32",copy=False)
    weights = np.nan_to_num(weights,nan=0.0,posinf=0.0,neginf=0.0)
    #weights = lioness_table[sample_name].values
    # costruisci il df nello stesso formato dei vecchi PANDA
    df_sample = edge_info.copy(deep=False)
    df_sample["force"] = weights.reshape(-1) #flatten() # in numpy data is stacked as 2D array
    
    mask = df_sample["force"] > 0
    df_sample = df_sample[mask]
    
    #df_sample["force"] = clean_force_series(df_sample["force"]) #clean force values as per pandas

    #compression to save memory and space in disk
    #df_sample["tf"] = df_sample["tf"].astype("category")
    #df_sample["gene"] = df_sample["gene"].astype("category")
    # force è già float32
    #df_sample["force"] = df_sample["force"].astype("float32")
    
    # colonna 'motif' già in edge_info
    # salva in parquet con lo stesso schema usato prima
    s=sample_name.split(".")[1]
    #out_path = out_dir + f"/{s}_lioness.parquet" #/ f"{s}_lioness.parquet"
    out_path = out_dir / f"{s}_lioness.parquet"

    df_sample.to_parquet(out_path, index=False,compression="zstd") 
    tqdm.write(f"file: {out_path}. Shape: {df_sample.shape}")
print(f"converted all lioness files in parquet files")
end=time.time()
print(f"time requested:{end-start}")

'''
#out_dir = pathlib.Path(output_lioness_df)
out_dir = output_lioness_df
out_dir.mkdir(parents=True, exist_ok=True)

start_case=2
end_case=6
cols=lioness_table.columns

for sample_name in tqdm(cols[2:],desc='Creating Lioness parquet files'):
    # pesi per questo individuo
    weights = lioness_table[sample_name].values
files = os.listdir(lioness_dir)
    filenames=[ f.split(".")[1] for f in files ]
    for sample_name in tqdm(files,desc='Creating Lioness parquet files'):
        # pesi per questo individuo
        # readn numpy file
        np_file = os.path.join(out_dir, sample_name)
        weights = np.load(np_file)
        #weights = lioness_table[sample_name].values

        # costruisci il df nello stesso formato dei vecchi PANDA
        df_sample = edge_info.copy()
        df_sample["force"] = weights.flatten() # in numpy data is stacked as 2D array
        df_sample["force"] = clean_force_series(df_sample["force"]) #clean force values as per pandas
        
        #compression to save memory and space in disk
        df_sample["tf"] = df_sample["tf"].astype("category")
        df_sample["gene"] = df_sample["gene"].astype("category")
        # force è già float32
        df_sample["force"] = df_sample["force"].astype("float32")
        
        # colonna 'motif' già in edge_info
        # salva in parquet con lo stesso schema usato prima
        s=sample_name.split(".")[1]
        out_path = out_dir / f"{s}_lioness.parquet"
        df_sample.to_parquet(out_path, index=False,compression="zstd") 
    # costruisci il df nello stesso formato dei vecchi PANDA
    df_sample = edge_info.copy()
    df_sample["force"] = weights
    df_sample["force"] = clean_force_series(df_sample["force"]) #clean force values as per pandas
    
    #compression to save memory and space in disk
    df_sample["tf"] = df_sample["tf"].astype("category")
    df_sample["gene"] = df_sample["gene"].astype("category")
    # force è già float32
    df_sample["force"] = df_sample["force"].astype("float32")
    
    # colonna 'motif' già in edge_info
    # salva in parquet con lo stesso schema usato prima
    out_path = out_dir / f"{sample_name}_lioness.parquet"
    df_sample.to_parquet(out_path, index=False,compression="zstd")

print(f"lioness parquet created!")
#read a parquet
#pr_lioness=pd.read_parquet(out_path)
#pr_pd=pd.read_parquet("/Users/cesaraugustoseminarioyrigoyen/Documents/CORSI/DATA_SCIENCE_POLI/3_year/Thesis/gnn-diseases/data/processed/parquet_per_sample/1bf57ae7-682b-479e-9d04-f4b4618e3266_panda.parquet")
#%% CREATING PANDAS 
'''
