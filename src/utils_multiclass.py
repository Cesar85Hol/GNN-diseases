import tarfile
import glob
import os
import pandas as pd
import shutil
import networkx as nx
from tqdm import tqdm
import numpy as np
import torch
from torch_geometric.data import Data
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

#reading gene expression data
def read_tar_gz(gexpr_path):
    '''
    Read and extract all .tar.gz files in the specified directory.
    Function returns the expression matrix and manifest.
    '''
    tar_files = glob.glob(os.path.join(gexpr_path, '*.tar.gz'))
    extracted_files = []
    # Function to read tar.gz files and extract their contents
    todelete_tar = []
    with tarfile.open(tar_files[0], 'r:gz') as tar:
        for member in tar.getmembers():
            if member.isfile():
                todelete_tar.append(member.name)
                tar.extract(member, path=os.path.dirname(tar_files[0]))
                # member is a folder path, so we need to rename it to the full path
                extracted_files.append(os.path.join(os.path.dirname(tar_files[0]), member.name))
    
    if not extracted_files:
        print(f"No files found in {tar_files[0]}")
    else:
        print(f"Extracted {len(extracted_files)} files from {tar_files[0]}")
    expr_matrix, manifest = extract_expression_matrix(extracted_files)
    for folder in os.listdir(gexpr_path):
        dir_path = os.path.join(gexpr_path, folder)
        if os.path.isdir(dir_path):
            shutil.rmtree(dir_path)
    
    return expr_matrix, manifest

def read_GDC_client_data(gexpr_path):
    '''
    Read GDC client data from the specified directory.
    returns expression matrix and manifest
    '''
    tsv_paths = []
    for root, dirs, files in os.walk(gexpr_path):
        for file in files:
            if file.endswith('.tsv'):
                tsv_paths.append(os.path.join(root, file))
    expr_matrix, manifest = extract_expression_matrix(tsv_paths)
    return expr_matrix, manifest

def extract_expression_matrix_old(tsv_paths):
    expr_matrix = pd.DataFrame()
    manifest = pd.DataFrame()
    for f in tqdm(tsv_paths, desc="Processing TSV files"): #files
        if f.endswith('.txt'):
            manifest = pd.read_csv(f,sep='\t',index_col=0,engine='python') # col1: gene_name, for gen_id, select index_col=0
        else:
            df = pd.read_csv(f, sep='\t', index_col=1,skiprows=1, engine='python')#skip first row
            #skip first 4 rows
            df = df.iloc[4:,:]
            sample_id = os.path.basename(f).split(".")[0]
            #expr_matrix[sample_id] = df.iloc[:, 7]  # selecting fpkm uq unstranded
            expr_matrix = pd.concat([expr_matrix, df.iloc[:, 7]], axis=1)
            #expr_matrix.columns[-1] = sample_id  # rename the last column to sample_id
            expr_matrix.columns=list(expr_matrix.columns[:-1]) + [sample_id]
    print("Expression matrix shape: ", expr_matrix.shape)
    return expr_matrix, manifest

def extract_expression_matrix(tsv_paths):
    expr_list = []
    manifest = None

    for f in tqdm(tsv_paths, desc="Processing TSV files"):
        if f.endswith('.txt'):
            manifest = pd.read_csv(f, sep='\t', index_col=0, engine='c')
        else:
            df = pd.read_csv(f, sep='\t', index_col=1, skiprows=1, engine='c')
            df = df.iloc[4:, :]  # skip first 4 rows
            sample_id = os.path.basename(f).split(".")[0]
            expr_list.append(df.iloc[:, 7].rename(sample_id))

    expr_matrix = pd.concat(expr_list, axis=1)
    print("Expression matrix shape:", expr_matrix.shape)
    return expr_matrix, manifest

# reading Metadata functions
def read_tar(file_path):
    with tarfile.open(file_path, "r:gz") as tar:
        tar.extractall(path=os.path.dirname(file_path))
        extracted_files = tar.getnames()
    return extracted_files

def read_tarData(tar_file):
    extracted_files = read_tar(tar_file)
    dataframes = {}
    for file in extracted_files:
        if file.endswith('.tsv'):
            df = pd.read_csv(os.path.join(os.path.dirname(tar_file), file), sep='\t')
            #search for each cell if == '-- replace with NaN
            df.replace("'--", pd.NA, inplace=True)
            df = df.dropna(axis=1, how='all')  # Drop empty columns
            file=file.split('.')[-2]
            if not df.empty:
                dataframes[file] = df
    
    # delete extracted_files from the tar_file
    for file in extracted_files:
        os.remove(os.path.join(os.path.dirname(tar_file), file))
    return dataframes

def read_tar_Metadata(metadata_path):
    tar_files= glob.glob(os.path.join(metadata_path, "*.tar.gz"))

    for tar_file in tar_files:
        if tar_file.find("biospecimen") != -1:
            print(f"Reading biospecimen data from {tar_file}")
            df_biospecimen = read_tarData(tar_file)
            if df_biospecimen:
                print(f"Data from {tar_file} loaded files (not empty): {df_biospecimen.keys()}")
            else:
                print(f"No valid data found in {tar_file}")
        
        elif tar_file.find("clinical") !=-1:
            print(f"Reading clinical data from {tar_file}")
            df_clinical = read_tarData(tar_file)
            if df_clinical:
                print(f"Data from {tar_file} loaded files (not empty): {df_clinical.keys()}")
            else:
                print(f"No valid data found in {tar_file}")
    print(f"\nMetadata reading completed.\n biospecimen files: {df_biospecimen.keys()}\n clinical files: {df_clinical.keys()}")
    return df_biospecimen, df_clinical




def calcola_topk_hub_authority(df_grn, k):
    """
    Calcola i top-k nodi (hub e authority) in una rete GRN utilizzando l'algoritmo HITS.

    Args:
        df_grn (pd.DataFrame): DataFrame con le colonne 'tf', 'gene', 'force'.
        k (int): Il numero di hub e authority da restituire.

    Returns:
        tuple: Una tupla contenente due liste, una per i top-k hub e una per i top-k authority.
               Ogni lista contiene tuple del tipo (nome_nodo, punteggio).
    """
    # 1. Creazione del grafo diretto
    # Un grafo GRN è diretto perché la regolazione va da TF a Gene.
    G = nx.DiGraph()

    # 2. Aggiunta degli archi (collegamenti) con il peso 'force'
    for _, row in df_grn.iterrows():
        G.add_edge(row['tf'], row['gene'], weight=row['force'])

    # 3. Calcolo dei punteggi Hub e Authority con l'algoritmo HITS
    # Il parametro 'weight' fa sì che il calcolo utilizzi la 'force' dell'interazione.
    hubs, authorities = nx.hits(G)

    # 4. Ordine dei nodi per punteggio (dal più alto al più basso)
    # Trasformiamo i dizionari in liste di tuple per poterli ordinare.
    sorted_hubs = sorted(hubs.items(), key=lambda item: item[1], reverse=True)
    sorted_authorities = sorted(authorities.items(), key=lambda item: item[1], reverse=True)

    # 5. Selezione dei top-k nodi
    top_k_hubs = sorted_hubs[:k]
    top_k_authorities = sorted_authorities[:k]

    return top_k_hubs, top_k_authorities

def read_panda_file(path, tf_col='tf', gene_col='gene', weight_col='force'):
    """returns a normalized dataframe with columns TF, Gene, Weight
    """
    #df = pd.read_csv(path, sep=',', header=0)
    #df=pd.DataFrame()

    # Attempt to read the file normally with UTF-8
    df = pd.read_csv(path, sep=',', header=0)
    # Rinomina colonne se necessario
    cols = {tf_col: 'tf', gene_col: 'gene', weight_col: 'force'}
    df = df.rename(columns=cols)
    # Keep only relevant columns
    #df = df[['tf', 'gene', 'motif', 'force']].copy()
    # Drop NA e duplicati
    df = df.dropna()
    df = df.drop_duplicates()

    return df

def load_all_panda(folder='../data/processed/panda_per_sample', pattern='*_panda.csv'):
    """Load all panda files in a folder matching a pattern.
       Returns a dictionary of dataframes, keyed by sample name.
    """
    
    #files = glob.glob(os.path.join(folder, pattern))

    folder = Path(folder)
    files = [f for f in folder.iterdir() if f.is_file()]

    #files = glob.glob(os.path.join(folder, pattern))
    res = {}
    for f in files:
        if(str(f).endswith('.DS_Store')==True):
            continue
        #print(f"Loading {f}...")
        fname = os.path.basename(f)
        # Assumiamo nome <sample_id>_panda.tsv
        if fname.endswith('_panda.csv'):
            sample = fname.replace('_panda.csv','')
        else:
            sample = os.path.splitext(fname)[0]
        df = read_panda_file(f)
        res[sample] = df
    #print(f"Loaded {len(res)} samples of PANDA GRNs")
    return res
           
def load_expression_matrix(path='data/processed/expression_matrix.tsv', gene_col='gene_name'):
    """Load the gene x samples expression matrix. Returns DataFrame with index = gene.
    Ensures that sample names (columns) match the sample_id from PANDA files.
    """
    #expr = pd.read_csv(path, sep="\t", header=None, index_col=0, skiprows=1)
    expr = pd.read_csv(path, sep='\t', index_col=0)
    expr.index = expr.index.astype(str)
    return expr

def determine_expressed_genes(expr_df, sample_id, threshold=1.0, metric='fpkm'):
    """determine expressed genes for a single sample.
    Args:
        expr_df (pd.DataFrame): DataFrame with gene expression data (genes x samples).
        sample_id (str): The sample ID to analyze.
        threshold (float): The expression threshold to consider a gene as expressed.
        metric (str): The metric used for expression (e.g., 'fpkm', 'tpm', 'counts').
    Returns:
        set: A set of gene names that are considered expressed in the given sample.
    """
    if sample_id not in expr_df.columns:
        raise ValueError(f"Sample {sample_id} non trovato nella matrice di espressione")
    values = expr_df[sample_id]
    expressed = values[values > threshold].index.to_list()
    return set(expressed)

def add_motif_flag(df_edges, motif_prior_df):
    """add in_motif column if tf-gene is available in prior tf
    """
    motif_prior_df = motif_prior_df[['tf','gene']].drop_duplicates()
    # merge con left join
    merged = df_edges.merge(motif_prior_df.assign(in_motif=1), on=['tf','gene'], how='left')
    merged['in_motif'] = merged['in_motif'].fillna(0).astype(int)
    return merged

def filter_edges_by_expression(df_edges, expressed_genes_set, keep_if_tf_not_expressed=False):
    """remove edges in which gene is not expressed in this sample.
    if keep_if_tf_not_expressed==False anche se TF non espresso si può rimuovere (opzionale).
    """
    df = df_edges[df_edges['gene'].isin(expressed_genes_set)].copy()
    if not keep_if_tf_not_expressed:
        # opzionale: se TF non è una stringa di gene (es. non in expr), puoi valutare rimuoverli
        pass
    return df

def threshold_edges(df_edges, weight_col='force', method='abs_thresh', thresh=0.1, top_k=None):
    """filter edges by weight
    method:
      - 'abs_thresh': keep edges with abs(weight) >= thresh
      - 'top_k': keep top_k edges by abs(weight)
    """
    df = df_edges.copy()
    if method == 'abs_thresh':
        df = df[np.abs(df[weight_col]) >= thresh]
    elif method == 'top_k':
        df = df.reindex(df[weight_col].abs().sort_values(ascending=False).index)
        if top_k is not None:
            df = df.head(top_k)
    else:
        raise ValueError('method unknown')
    return df

# PyG graph creation from Panda dataframe
def create_Graph_from_Panda_new(df):
    # strategy:
    # 1. Node establishment (N)
    # 2. Edge definition (E)
    # 3. Edge features (E)
    # 4. Node features (X) - optional, can be empty or dummy features   
    
    #tests: 
    #0: nodes: dummy - edges: force (if edge_weight error --> use edge_attribute)
    #1: nodes: dummy - edges: force z_score global (to correct just for training fold stats)
    #2: nodes: [out_force, in_force] - edges: force
    
    # values useful to map nodes to indices
    unique_genes = pd.unique(df[['tf', 'gene']].values.ravel('K'))
    gene_to_index = {gene: i for i, gene in enumerate(unique_genes)}
    num_nodes = len(unique_genes)

    # 2. Edges/Nodes definition
    source_nodes = np.array(df['tf'].map(gene_to_index).values, dtype =np.int64)
    target_nodes = np.array(df['gene'].map(gene_to_index).values, dtype =np.int64)
    
    nodes_array=np.stack((source_nodes,target_nodes))
    edge_index = torch.tensor(nodes_array, dtype=torch.long)

    GLOBAL_MEAN = -0.1258948938 #from data analysis
    GLOBAL_STD  =  1.7642717152

    force = df["force"].to_numpy(dtype="float32")
    force_z = (force - GLOBAL_MEAN) / (GLOBAL_STD + 1e-8)
    force_z = np.clip(force_z, -5.0, 5.0)
    force_z = np.nan_to_num(force_z, nan=0.0, posinf=5.0, neginf=-5.0)
 
    edge_attr = torch.as_tensor(force_z[:, None], dtype=torch.float32)

    #VERSION QUICKER
    # 1) somme (come prima)
    out_sum = np.bincount(source_nodes, weights=force_z, minlength=num_nodes).astype('float32')
    in_sum  = np.bincount(target_nodes, weights=force_z, minlength=num_nodes).astype('float32')

    # 2) gradi (numero archi per nodo)
    out_deg = np.bincount(source_nodes, minlength=num_nodes).astype('float32')
    in_deg  = np.bincount(target_nodes, minlength=num_nodes).astype('float32')

    # 3) medie pesi per nodo (in [-5,5])
    out_mean = np.zeros_like(out_sum, dtype='float32')
    in_mean  = np.zeros_like(in_sum,  dtype='float32')

    mask_out = out_deg > 0
    mask_in  = in_deg > 0

    out_mean[mask_out] = out_sum[mask_out] / out_deg[mask_out]
    in_mean[mask_in]   = in_sum[mask_in]   / in_deg[mask_in]

    # 4) opzionale: log-degree per dare info di connettività, ma compressa
    out_deg_log = np.log1p(out_deg)   # log(1+deg)
    in_deg_log  = np.log1p(in_deg)

    # 5) costruisci x con 4 feature per nodo
    x_np = np.stack([out_mean, in_mean], axis=1)#, out_deg_log, in_deg_log], axis=1)

    # 6) clippa x in un range ragionevole, per evitare follie numeriche
    x_np = np.clip(x_np, -10.0, 10.0)          # valori estremi tagliati
    x_np = np.nan_to_num(x_np, nan=0.0)        # just in case

    x = torch.as_tensor(x_np, dtype=torch.float32)
    
    # Data for PyG
    data = Data(x=x, # Node features
                edge_index=edge_index, # Archi
                edge_attr=edge_attr, # Edge features
                num_nodes=num_nodes,
                is_directed=True) # Imposta il grafo come diretto (GRN) 
    return data

def create_Graph_from_Panda(df,case_id=None):
    # strategy:
    # 1. Node establishment (N)
    # 2. Edge definition (E)
    # 3. Edge features (E)
    # 4. Node features (X) - optional, can be empty or dummy features   

    #tests:
    # 0: node:dummy - edge:force
    # 1: node:dummy - edge: force_z_score
    # 2: node:[out_sum, in_sum]- edge: force

    # values useful to map nodes to indices
    df=df[df['force']>0] #& (df['force']<5)]
    unique_genes = pd.unique(df[['tf', 'gene']].values.ravel('K'))
    gene_to_index = {gene: i for i, gene in enumerate(unique_genes)}
    num_nodes = len(unique_genes)

    # 2. Edges/Nodes definition
    source_nodes = np.array(df['tf'].map(gene_to_index).values, dtype =np.int64)
    target_nodes = np.array(df['gene'].map(gene_to_index).values, dtype =np.int64)
    #print(f"source_nodes dim: {source_nodes.shape}")
    #print(f"target_nodes dim: {target_nodes.shape}")
    #concatenate both lists
    nodes_array=np.stack((source_nodes,target_nodes))
    #nodes_array=np.unique(nodes_array)
    #print(f"nodes_array dim: {nodes_array.shape}")
    #edge_index = torch.tensor([source_nodes, target_nodes], dtype=torch.long)
    edge_index = torch.tensor(nodes_array, dtype=torch.long)
    

    force = df["force"].to_numpy(dtype="float32")
    test=2

    if (test==0):
        edge_attr = torch.as_tensor(force[:, None], dtype=torch.float32)
        edge_weight = torch.as_tensor(force, dtype=torch.float32)
        x = torch.zeros((num_nodes, 1), dtype=torch.float32) # 1 feature dummy
    
    if (test==1):
        GLOBAL_MEAN =  0.3174052 #0.5582687 #0.125122 #0.6001417577330159 #from data analysis --> just positive
        GLOBAL_STD  = 1.89993 #2.651311  #3.615694106922048
        
        force_z = (force - GLOBAL_MEAN) / (GLOBAL_STD + 1e-8)
        force_z = np.clip(force_z, 0.0, 5.0)
        force_z = np.nan_to_num(force_z, nan=0.0, posinf=5.0, neginf=0.0)
        edge_attr = torch.as_tensor(force_z[:, None], dtype=torch.float32)
        edge_weight = torch.as_tensor(force_z, dtype=torch.float32)
        x = torch.zeros((num_nodes, 1), dtype=torch.float32) # 1 feature dummy

        #force_z = np.clip(force, 0.0, 5.0) # 95%ile is 1.17, those higher than 5 are limited to 5 (outliers)
        #force_z = np.nan_to_num(force_z, nan=0.0, posinf=5.0, neginf=0.0)

    if (test ==2):
        #VERSION QUICKER
        out_strength = np.bincount(source_nodes, weights=force, minlength=num_nodes).astype('float32') #f_np
        in_strength = np.bincount(target_nodes, weights=force, minlength=num_nodes).astype('float32')
        x = np.stack([out_strength, in_strength], axis=1) 
        x = torch.tensor(x, dtype=torch.float32)
        
        edge_attr = torch.as_tensor(force[:, None], dtype=torch.float32)
        edge_weight = torch.as_tensor(force, dtype=torch.float32)


    # Data for PyG
    data = Data(x=x, # Node features
                edge_index=edge_index, # Archi
                edge_attr=edge_attr, # Edge features
                edge_weight=edge_weight,
                num_nodes=num_nodes,
                is_directed=True) # Imposta il grafo come diretto (GRN) 
    return data

# work with gene expression & lazy list modified
def create_Graph_from_Lioness_with_expr(
    df: pd.DataFrame,
    case_id: str,
    expr_df: pd.DataFrame,
    force_threshold: float = 0.0,
    global_mean: float = 0.6001417577330159,
    global_std: float  = 3.615694106922048,
) -> Data:
    """
    Crea un grafo PyG a partire da una rete PANDA/LIONESS per un singolo case,
    usando la gene expression normalizzata come node features.

    Parametri
    ---------
    df : DataFrame
        Deve contenere almeno colonne ['tf','gene','force'].
    case_id : str
        ID del campione (colonna di expr_df).
    expr_df : DataFrame
        Matrice genes x samples, già normalizzata (log + zscore).
        index = gene names, columns = case_id.
    force_threshold : float
        Usa solo edge con force > threshold (tipicamente 0).
    global_mean, global_std : float
        Parametri per z-score globale della force (come nella tua versione).

    Ritorna
    -------
    data : torch_geometric.data.Data
        Oggetto PyG con:
          - x: node features (1 valore: espressione normalizzata del gene/TF nel case)
          - edge_index: archi tf->gene
          - edge_attr: force z-scored (colonna singola)
          - edge_weight: stessa force z-scored (vetto).
    """

    # 1) Filtro sugli edge (come facevi già)
    df = df[df["force"] > force_threshold].copy()

    # 2) Node establishment
    unique_genes = pd.unique(df[["tf", "gene"]].values.ravel("K"))
    gene_to_index = {gene: i for i, gene in enumerate(unique_genes)}
    num_nodes = len(unique_genes)

    # 3) edge_index
    source_nodes = np.array(df["tf"].map(gene_to_index).values, dtype=np.int64)
    target_nodes = np.array(df["gene"].map(gene_to_index).values, dtype=np.int64)
    edge_index = torch.as_tensor(
        np.stack((source_nodes, target_nodes)), dtype=torch.long
    )

    # 4) edge_attr / edge_weight (force normalizzata come prima)
    force = df["force"].to_numpy(dtype="float32")
    force_z = (force - global_mean) / (global_std + 1e-8)
    force_z = np.clip(force, 0.0, 5.0)
    force_z = np.nan_to_num(force, nan=0.0, posinf=5.0, neginf=0.0)
    
    edge_attr = torch.as_tensor(force_z[:, None], dtype=torch.float32) #force_z
    edge_weight = torch.as_tensor(force_z, dtype=torch.float32) #force_z

    # 5) Node features = gene expression del case (1 feature per nodo)
    #    Assumo expr_df: index = gene, columns = sample/case_id
    expr_df = expr_df.copy()
    expr_df.index = expr_df.index.astype(str)

    if case_id not in expr_df.columns:
        # Se il case non esiste nella matrice, fallback a zeri
        expr_col = None
    else:
        expr_col = expr_df[case_id]

    node_features = []
    for gene in unique_genes:
        if expr_col is not None and gene in expr_col.index:
            val = float(expr_col.loc[gene])
        else:
            val = 0.0
        node_features.append([val])

    x = torch.tensor(node_features, dtype=torch.float32)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_weight=edge_weight,
        num_nodes=num_nodes,
        is_directed=True,
    )
    return data

def create_Graph_from_Lioness_with_expr_final(
    df: pd.DataFrame,
    case_id: str,
    expr_df: pd.DataFrame,
    force_threshold: float = 0.0,
    global_mean: float = 0.6001417577330159,
    global_std: float  = 3.615694106922048,
    clip_max: float = 5.0,
) -> Data:

    # 1) filtro edge
    df = df.loc[df["force"].to_numpy() > force_threshold, ["tf", "gene", "force"]].copy()

    # 2) nodi
    unique_genes = pd.unique(df[["tf", "gene"]].to_numpy().ravel("K"))
    gene_to_index = {g: i for i, g in enumerate(unique_genes)}
    num_nodes = len(unique_genes)

    # 3) edge_index
    src = df["tf"].map(gene_to_index).to_numpy(dtype=np.int64, copy=False)
    dst = df["gene"].map(gene_to_index).to_numpy(dtype=np.int64, copy=False)
    edge_index = torch.from_numpy(np.vstack([src, dst])).long()

    # 4) edge weights: z-score + clip + nan guard
    force = df["force"].to_numpy(dtype=np.float32, copy=False)
    force_z = (force - global_mean) / (global_std + 1e-8)

    # clip in z-space (coerente con "edge_weight z-scored")
    force_z = np.clip(force_z, 0.0, clip_max).astype(np.float32, copy=False)
    force_z = np.nan_to_num(force_z, nan=0.0, posinf=clip_max, neginf=0.0)

    edge_weight = torch.from_numpy(force_z)                 # [E]
    edge_attr   = edge_weight.view(-1, 1)                   # [E,1] (senza extra copy)

    # 5) node features: allineamento vettoriale
    #    expr_df: index=gene, columns=case_id
    if case_id in expr_df.columns:
        expr_col = expr_df[case_id]
        # allinea esattamente all'ordine dei nodi
        x_np = expr_col.reindex(unique_genes).fillna(0.0).to_numpy(dtype=np.float32)
    else:
        x_np = np.zeros(num_nodes, dtype=np.float32)

    x = torch.from_numpy(x_np).view(-1, 1)                  # [N,1]

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_weight=edge_weight,
        num_nodes=num_nodes,
    )
    data.is_directed = True
    data.gene_names = tuple(map(str, unique_genes))
    return data

def create_Graph_from_Panda_pos(df):
    GLOBAL_MEAN = -0.1258948938  # dalla tua analisi
    GLOBAL_STD  =  1.7642717152
    # 1) Tieni solo i link con force > 0 (come nel paper LIONESS)
    df_pos = df[df["force"] > 0].copy()
    if df_pos.empty:
        # Fallback: se per un sample non ci sono force>0, prendi i top 1000 archi per forza
        df_pos = df.nlargest(1000, "force").copy()

    # 2) Mappa nodi
    unique_genes = pd.unique(df_pos[["tf", "gene"]].values.ravel("K"))
    gene_to_index = {gene: i for i, gene in enumerate(unique_genes)}
    num_nodes = len(unique_genes)

    # 3) edge_index
    source_nodes = df_pos["tf"].map(gene_to_index).to_numpy(dtype=np.int64)
    target_nodes = df_pos["gene"].map(gene_to_index).to_numpy(dtype=np.int64)
    edge_index = torch.tensor(np.stack([source_nodes, target_nodes]), dtype=torch.long)

    # 4) Edge weights: z-score globale -> non negativi -> clip
    force = df_pos["force"].to_numpy(dtype="float32")

    force_z = (force - GLOBAL_MEAN) / (GLOBAL_STD + 1e-8)
    force_z = np.maximum(force_z, 0.0)        # niente negativi per GCNConv
    force_z = np.clip(force_z, 0.0, 5.0)
    force_z = np.nan_to_num(force_z, nan=0.0, posinf=5.0, neginf=0.0)

    edge_attr = torch.as_tensor(force_z[:, None], dtype=torch.float32)
    edge_weight = torch.as_tensor(force_z, dtype=torch.float32)

    # 5) Node features: medie di peso + log-degree
    out_sum = np.bincount(source_nodes, weights=force_z, minlength=num_nodes).astype("float32")
    in_sum  = np.bincount(target_nodes, weights=force_z, minlength=num_nodes).astype("float32")

    out_deg = np.bincount(source_nodes, minlength=num_nodes).astype("float32")
    in_deg  = np.bincount(target_nodes, minlength=num_nodes).astype("float32")

    out_mean = np.zeros_like(out_sum, dtype="float32")
    in_mean  = np.zeros_like(in_sum,  dtype="float32")

    mask_out = out_deg > 0
    mask_in  = in_deg > 0

    out_mean[mask_out] = out_sum[mask_out] / out_deg[mask_out]
    in_mean[mask_in]   = in_sum[mask_in]   / in_deg[mask_in]

    out_deg_log = np.log1p(out_deg)
    in_deg_log  = np.log1p(in_deg)

    x_np = np.stack([out_mean, in_mean, out_deg_log, in_deg_log], axis=1)
    x_np = np.clip(x_np, 0.0, 10.0)
    x_np = np.nan_to_num(x_np, nan=0.0)

    x = torch.as_tensor(x_np, dtype=torch.float32)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        edge_weight=edge_weight,
        num_nodes=num_nodes,
        is_directed=True,
    )
    return data

def convert_nx_to_pyg_data(G, motif_prior=None):
        # Nodes
        node_mapping = {node: i for i, node in enumerate(G.nodes())}
        x = torch.ones((len(node_mapping), 1))  # Placeholder node features

        # Edges
        edge_index = []
        edge_attr = []
        for u, v, attr in G.edges(data=True):
            edge_index.append([node_mapping[u], node_mapping[v]])
            # Use edge weight if available, else 1.0
            edge_attr.append([attr.get('weight', 1.0)])
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        # Optionally add motif_prior info as node/edge attributes if needed
        if motif_prior is not None:
            # Example: add a binary flag for each edge if present in motif_prior
            motif_set = set(zip(motif_prior['TF'], motif_prior['Gene']))
            motif_flag = []
            for u, v in G.edges():
                motif_flag.append(int((u, v) in motif_set))
            data.motif_flag = torch.tensor(motif_flag, dtype=torch.long)
        return data

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")
    #device = get_device()
    #print(f"✅ Using device: {device}")

# Define dtypes
DTYPES = {
    "tf": "string",
    "gene": "string",
    "motif": "float32",
    "force": "float32",
}

def read_one_csv(p: Path, dtypes=None):
    """Read one CSV file with specified dtypes and fast engine."""
    df = pd.read_csv(
        p,
        engine="pyarrow",
        dtype=dtypes
        #memory_map=False
    )
    #df.dropna(inplace=True)
    #df.drop_duplicates(inplace=True)
    return p.stem, df


def load_all_pandas_csv_dict(folder, pattern="*.csv", dtypes=None, workers=os.cpu_count()):
    """
    Load all CSVs in a folder into a dict {sample_name: DataFrame},
    with a tqdm progress bar showing loading progress.
    """
    folder = Path(folder)
    files = list(folder.glob(pattern))
    data_dict = {}

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(read_one_csv, f, dtypes): f for f in files}

        # tqdm progress bar
        for future in tqdm(as_completed(futures), total=len(futures), desc="Loading CSV files", unit="file"):
            try:
                name, df = future.result()
                name= name.replace('_panda.csv','')
                data_dict[name] = df
            except Exception as e:
                print(f"⚠️ Error reading {futures[future].name}: {e}")

    return data_dict
