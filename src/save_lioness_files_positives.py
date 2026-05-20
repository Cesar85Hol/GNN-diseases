import glob
import pandas as pd
import numpy as np
import os
from tqdm import tqdm
DATA_DIR_ORIGIN="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_norm/"
DATA_DIR_DEST="/home/smilies/thesis/yrigoyen/gnn-diseases/data/processed/lioness_per_sample_parquet_know-like-positive/"

# read all parquet files in the origin directory
files = glob.glob(DATA_DIR_ORIGIN + "*.parquet")
# create folder dest if not exist
if not os.path.exists(DATA_DIR_DEST):
    os.makedirs(DATA_DIR_DEST)

perc=[]
for file in tqdm(files, desc="Processing files"):
    lioness = pd.read_parquet(file)
    lioness_pos= lioness[lioness['force']>0].copy()
    lioness_pos['tf'] = lioness_pos['tf'].astype(str)
    lioness_pos['gene'] = lioness_pos['gene'].astype(str)
    lioness_pos['force'] = lioness_pos['force'].astype(np.float32)
    perc.append(lioness_pos.shape[0]/lioness.shape[0]*100)
    name= os.path.join(DATA_DIR_DEST,os.path.basename(file))
    lioness_pos.to_parquet(name)

print(f"average gain of space: {(100-np.mean(perc)):.2f}%")

    