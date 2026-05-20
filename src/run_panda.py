################################################################
# AnimalTFDB4: https://guolab.wchscu.cn/AnimalTFDB4/#/Download #
# TFLINK: https://tflink.net/download/ 						   #	
################################################################

import os
import pandas as pd
import requests 
from tqdm import tqdm
import pickle
from netZooPy.panda.panda import Panda 
from src.helpers.panda_plot import plot_top_genes 
		

if __name__=="__main__":
	# Path to data  
	output_path = os.path.join(os.getcwd(), "data/PDO_cetuximab")
	gex_path = os.path.join(output_path, "no_treated_dataset.tsv") # GEX 
	ppi_path = os.path.join(output_path, "ppi.tsv") # PPI 
	motif_path = os.path.join(output_path, "tf_bindings_promoters.tsv") # MOTIF
	panda_output = os.path.join(output_path, "panda_output_no_treated.txt") # PANDA OUTPUT PATH

	gex = pd.read_csv(gex_path, sep="\t", header=None, index_col=0, skiprows=1)
	ppi = pd.read_csv(ppi_path, sep="\t", header=None, index_col=None)
	motif = pd.read_csv(motif_path, sep="\t", header=0, index_col=False)
	

	#######################################################################
	# PANDA CALL 							      # 
	#######################################################################
	print("Creating PANDA object!")
	panda_obj = Panda(gex, motif, ppi, save_tmp=True,save_memory = False, remove_missing=False, keep_expression_matrix = False)
	panda_obj.save_panda_results(panda_output)	
	with open(os.path.join(os.getcwd(), "data/PDO_cetuximab", "panda_obj_no_treated-.pkl"), "wb") as f:
		pickle.dump(panda_obj, f)

	print("PANDA object created!")

	#######################################################################
	# PLOTTING TOP GENES AND TFs IN THE GRN				      #
	#######################################################################
	print("Plotting top genes and TFs in the GRN!")
	# Plotting top genes and TFs in the GRN
	plot_top_genes(panda_obj, top=50, saving_path=os.path.join(os.getcwd(), "data/PDO_cetuximab", "top_genes_no_treated.png"))
