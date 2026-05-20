'''
import os

import pandas as pd

path_parquet='../data/processed/lioness_per_sample_parquet/'
files=os.listdir(path_parquet)
min=0
max=0
for file in files:
    df=pd.read_parquet(path_parquet+file)
    print(df.head(2))
    if df['force'].max()>max: max=df['force'].max()
    if df['force'].min()<min: min=df['force'].min()
    if df['force'].shape[0]<50: print(f"file with genes <50: {file}")
    if(df['force'].isna().sum()>0):
        print(file)
        print(f"number of NaN values in force column: {df['force'].isna().sum()}")
print(f"max value of force columns: {df['force'].max()}")
print(f"min value of force columns: {df['force'].min()}")
'''
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
path_parquet = '../data/processed/lioness_per_sample_parquet/'
files = os.listdir(path_parquet)

global_min = float('inf')
global_max = float('-inf')

print(f"Checking {len(files)} parquet files...\n")

for file in tqdm(files):
    full_path = os.path.join(path_parquet, file)
    df_origin = pd.read_parquet(full_path)
    df = df_origin[df_origin['force']>0]
    print(f"original rows: {df_origin.shape}.\npositive rows: {df.shape} ")
    # --- DEBUG preview ---
    #print(f"\n--- {file} ---")
    #print(df.head(2))
    '''
    # --- Check dtype ---
    if df['force'].dtype != 'float32':
        print(f"⚠️  WARNING: {file} force is dtype {df['force'].dtype} instead of float32")

    # --- Check for NaN ---
    nan_count = df['force'].isna().sum()
    if nan_count > 0:
        print(f"❌ ERROR: {file} contains {nan_count} NaN values in 'force'")

    # --- Check for inf values ---
    inf_count = np.isinf(df['force']).sum()
    if inf_count > 0:
        print(f"❌ ERROR: {file} contains {inf_count} INF values in 'force'")

    # --- Check for non-numeric values ---
    non_numeric = df['force'].apply(lambda x: isinstance(x, (int, float, np.number))).sum()
    if non_numeric != df.shape[0]:
        print(f"❌ ERROR: {file} contains NON-NUMERIC entries in force!")

    # --- Check abnormal extreme values (>100 or <-100) ---
    # Adjust threshold based on LIONESS distribution
    if df['force'].max() > 100 or df['force'].min() < -100:
        print(f"⚠️  WARNING: {file} has extreme force values (min={df['force'].min()}, max={df['force'].max()})")

    # --- Gene count check ---
    if df.shape[0] < 50:
        print(f"⚠️  WARNING: {file} has less than 50 genes!")
    '''
    # --- Update global min/max ---
    file_max = df['force'].max()
    file_min = df['force'].min()

    if file_max > global_max:
        global_max = file_max

    if file_min < global_min:
        global_min = file_min


print("\n========== GLOBAL RESULTS ==========")
print(f"Global max force: {global_max}")
print(f"Global min force: {global_min}")
print("====================================")