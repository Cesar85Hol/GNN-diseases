# file: build_panda_graph_dataset.py
from pathlib import Path
import torch
from torch_geometric.data import Data
from utils import load_all_panda, create_Graph_from_Panda,load_all_pandas_csv_dict  # :contentReference[oaicite:3]{index=3}
from tqdm import tqdm

def build_dataset(panda_folder, labels_dict):
    """
    panda_folder: path with <sample>_panda.csv files
    labels_dict:  {sample_id: int_label}
    returns: list[Data]
    """
    DTYPES={"tf":"string","category":"category","motif":"float32","force":"float32"}
    all_pandas=load_all_pandas_csv_dict(panda_folder,dtypes=DTYPES,workers=4)
    #all_pandas = load_all_panda(panda_folder)
    dataset = []
    for sample_id, df in tqdm(all_pandas.items(), desc='Processing PANDA files'):#all_pandas.items():
        data: Data = create_Graph_from_Panda(df)
        # Optional: use PANDA force as edge_weight for GCN
        data.edge_weight = data.edge_attr[:, 0]  # force
        # Add graph label
        sample=sample_id.split('_')[0]
        data.y = torch.tensor([labels_dict[sample]], dtype=torch.long)
        dataset.append(data)
    return dataset
