import pandas as pd
import numpy as np

'''& NORMALIZE GEX
path1="/home/ldapusers/z-tesisti/yrigoyen/gnn-diseases/data/processed/expression_matrix_AllNormal.tsv"
path2="/home/ldapusers/z-tesisti/yrigoyen/gnn-diseases/data/processed/expression_matrix_total.tsv"

expr = pd.read_csv(path2, sep="\t", index_col=0)

# 1. log-transform
expr_log = np.log2(expr + 1)

# 2. z-score per gene
expr_z = expr_log.sub(expr_log.mean(axis=1), axis=0)
expr_z = expr_z.div(expr_log.std(axis=1) + 1e-8, axis=0)

path_mod= path2[:-4]+"_norm_as_Panda.tsv"

expr_z.to_csv(path_mod, sep="\t")
'''

'''
#check geni lioness / gex
import pandas as pd

# Esempio: espressione normalizzata
expr_norm = pd.read_csv("/home/ldapusers/z-tesisti/yrigoyen/gnn-diseases/data/processed/expression_matrix_total_norm_as_Panda.tsv",
                        sep="\t", index_col=0)  # genes x samples

# Esempio: rete LIONESS/PANDA per un sample
lioness_df = pd.read_parquet("/home/ldapusers/z-tesisti/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet/0a33ed9c-2b98-4e15-a89e-d595876c2ce5_lioness.parquet")

# Assumo colonne:
# lioness_df.columns -> ['TF', 'Gene', 'Weight', 'Motif'] (adatta se diverso)
lioness_df = lioness_df.rename(columns={"gene": "Gene", "tf": "TF"}, errors="ignore")

# set di nodi usati nel grafo (TF + Gene)
genes_in_edges = set(lioness_df["Gene"].astype(str))
tfs_in_edges   = set(lioness_df["TF"].astype(str))
nodes_in_graph = genes_in_edges.union(tfs_in_edges)

# genes disponibili in espressione
genes_in_expr = set(expr_norm.index.astype(str))

intersect = nodes_in_graph.intersection(genes_in_expr)
missing   = nodes_in_graph.difference(genes_in_expr)

print(f"Totale nodi nel grafo (TF + gene): {len(nodes_in_graph)}")
print(f"  - presenti in espressione: {len(intersect)}")
print(f"  - NON trovati in espressione: {len(missing)}")

# opzionale: vedere qualche gene mancante
print("Esempio nodi mancanti:", list(missing)[:20])
output manca solo 1 gene
'''

#create 1 unique gexpression nromalized
path1="/home/ldapusers/z-tesisti/yrigoyen/gnn-diseases/data/processed/expression_matrix_AllNormal_norm_as_Panda.tsv"
path2="/home/ldapusers/z-tesisti/yrigoyen/gnn-diseases/data/processed/expression_matrix_total_norm_as_Panda.tsv"

df1=pd.read_csv(path1, sep='\t', index_col=0)
print(f"all_normal shape: {df1.shape}")
df2=pd.read_csv(path2, sep='\t', index_col=0)
print(f"total file shape: {df2.shape}")
df_final=pd.concat((df1,df2),axis =1)
df_final = df_final.loc[:, ~df_final.columns.duplicated(keep='first')]
print(f"global gex final shape with no duplicates: {df_final.shape}")

path= "/home/ldapusers/z-tesisti/yrigoyen/gnn-diseases/data/processed/expression_matrix_normalized.tsv"
df_final.to_csv(path, sep= '\t')