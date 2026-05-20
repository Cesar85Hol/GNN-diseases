import os
import json
import requests
import pandas as pd
from tqdm import tqdm
import pybedtools # version 0.12.0 



def identify_promoter_region(gene, upstream:int=1000, downstream:int=0) -> pd.Series:
	'''
		Function identifying promoter region based on gene coordinates and strand.
		Input:
		------
		- gene: coordinates from Ensembl 
		- upstream: number of basepairs to consider before TSS for promoter region.
		- downstream: int, number of base pairs to consider after TSS for promoter region.
	
		Output:
		------
		- pd.Series: containing start and end position of the promoter region for the gene. 
	''' 
	if gene["Strand"] == "+":
		promoter_start = max(0, gene["Start"]-upstream)
		promoter_end = gene["Start"] + downstream
	else:
		promoter_start = gene["End"] - downstream
		promoter_end = gene["End"] + upstream 
	return pd.Series([promoter_start, promoter_end])

def process_coordinates(response):
	'''
		Function processing the result from Ensembl API.
	'''	
	results = []
	if not response.ok:
		print(f"Response ended with code {response.status_code}")
		return results # empty
	
	data = response.json()
	for symbol, info in data.items():
		results.append( ( symbol, 
							info.get("seq_region_name", None),
							info.get("start", None),
							info.get("end", None),
							info.get("strand", None) ) 
						)
	return results


def process_string_response(response: requests.models.Response, threshold:float = 0.7) -> list:
	'''
		Function processing the output of string API.
		Input:
		-------
		- response: requests.model.Response object from string API.
		- threshold: float, threshold for score.

		Output:
		-------
		- list of tuples in the format (TF1, TF2, score).
		
	'''
	result = []
	if not response.ok:
		print(f"Response ended with code {response.status_code}")
		return result # empty

	for line in response.text.strip().split("\n"):
		l = line.strip().split("\t")
		score = float(l[5])
		if score >= threshold:
			result.append((l[2].upper(), l[3].upper(), score))

	return result	


def extract_tss_regions(gex_path, output_path, output_name="Leukemia",offset=100, upstream_tss=1000, downstream_tss=0, organism='homo_sapiens'):
	"""    Function to extract gene coordinates from Ensembl API based on gene expression matrix.
    It retrieves the coordinates of genes and identifies the promoter region based on TSS.
    The promoter region is defined as the region upstream and downstream of the TSS.
    The results are saved in a TSV file.
    """


	# Read gene expression
	#genes = list(set(pd.read_csv(gex_path, sep="\t", header=None, index_col=0).index))
	#genes=list(set(gex_path['gene_name']))
	genes=list(set(gex_path.index))

	print(f"Number of genes from gene expression matrix: {len(genes)}")
	
	# Vedi https://rest.ensembl.org/documentation/info/symbol_post
	server = "https://rest.ensembl.org"
	ext = f"/lookup/symbol/{organism}"
	headers = {"Content-Type": "application/json", "Accept": "application/json"}

	coordinates = []
	
	for i in tqdm(range(0, len(genes), offset), desc="Downloading Coordinates"):
		payload = json.dumps({ "symbols": genes[i: i+offset]})
		response = requests.post(server+ext, headers=headers, data=payload)
		coordinates = coordinates + process_coordinates(response)

	coordinates = pd.DataFrame(coordinates, columns = ["Symbol", "Chromosome", "Start", "End", "Strand"])
	mask = coordinates.isna().any(axis=1)
	coordinates = coordinates[~mask]
	coordinates["Strand"] = coordinates["Strand"].map(lambda strand: "-" if strand =="-1" else "+")
	coordinates["Chromosome"] = "chr" + coordinates["Chromosome"]
	coordinates = coordinates.astype({"Start":int, "End":int})

	# Non tutti i geni hanno le coordinate 	
	print(f"Number of genes with available coordinates: {coordinates.shape[0]}")
#	no_coordinates_available = pd.DataFrame(set(genes).difference(set(coordinates.Symbol))).to_csv("no_coordinates_available.tsv")

	coordinates[["PR_Start", "PR_End"]] = coordinates.apply(lambda gene: identify_promoter_region(gene, upstream_tss, downstream_tss), axis=1, result_type="expand")
	coordinates.to_csv(os.path.join(output_path, output_name + "_gene_coordinates.tsv"), sep="\t", header=True, index=True)

	return os.path.join(output_path, output_name + "_gene_coordinates.tsv")
	

def find_promoter_regulations(gex_positions_path, binding_site_path, TF_path, output_path,name="Leukemia"):

	promoter_coordinates = pd.read_csv(gex_positions_path, sep="\t", header=0, index_col=False)
	print(gex_positions_path)
	promoter_coordinates = promoter_coordinates[["Chromosome", "PR_Start", "PR_End", "Symbol", "Strand"]]
	promoter_coordinates = promoter_coordinates.astype({"PR_Start":int, "PR_End":int})

	binding_sites = pd.read_csv(binding_site_path, sep = "\t", header=0, index_col=0)

	binding_sites["Name.TF"] = binding_sites["Name.TF"].apply(lambda x: x.upper())
	
	tfs_list = list(set(pd.read_csv(TF_path, sep="\t", index_col=False, header=0)["Symbol"].dropna().apply(lambda x: x.upper())))

	# Mantengo solo le righe in cui ho TFs del mio organismo in AnimalTFDB4
	binding_sites = binding_sites[binding_sites["Name.TF"].isin(tfs_list)]

	mask = binding_sites[["Assembly", "Chromosome", "Start", "End"]].isin(["-"]).any(axis=1)
	binding_sites = binding_sites[~mask]
	binding_sites = binding_sites[["Chromosome", "Start", "End", "Name.TF", "Strand"]]
	binding_sites = binding_sites.astype({"Start":int, "End":int})


	# Estraggo i geni con overlap per il TFs
	binding_bed = pybedtools.BedTool.from_dataframe(binding_sites)
	promoter_bed = pybedtools.BedTool.from_dataframe(promoter_coordinates)
	intersection = binding_bed.intersect(promoter_bed, wa=True, wb=True)
	
	intersection = intersection.to_dataframe().iloc[:, [3,8]]
	intersection.columns = [["TF", "Gene"]]
	intersection["Value"] = 1
	intersection.to_csv(os.path.join(output_path, name+"_tf_bindings_promoters_DGE.tsv"), sep="\t", header=True, index=False)
	
def string_call(gex_path, TF_path, output_path, name="Leukemia", species_id=9606, caller_identity="bigmech", offset=500, threshold=0.7):
	
	#gex=gex_path['gene_name']
	gex=gex_path.index
	#gex = pd.read_csv(gex_path, sep="\t", header=None, index_col=0)
	TFs = pd.read_csv(TF_path, sep="\t", header=0, index_col=None)
	available_TFs = list(set(gex).intersection(set(TFs.Symbol.str.upper())))
	#available_TFs = list(set(gex.index).intersection(set(TFs.Symbol.str.upper())))

	print(f"Number of detected TFs in the expression matrix {len(available_TFs)}")
	# Download PPI from STRING + save ppi network 
	string_api_url = "https://version-12-0.string-db.org/api"
	output_format = "tsv-no-header"
	method = "network"
	request_url = "/".join([string_api_url, output_format, method])

	ppi = []
	
	for i in tqdm(range(0, len(available_TFs), offset), desc="Download PPI"):
		request_params = {
						"identifiers": "%0d".join(available_TFs[i: i + offset]),
						"species": species_id,
						"caller_identity": caller_identity
		}
		response = requests.post(request_url, data=request_params)
		ppi = ppi + process_string_response(response, threshold) 

	ppi = pd.DataFrame(ppi, columns = ["TF1", "TF2", "score"])
	ppi.to_csv(os.path.join(output_path, name+'_ppi_DGE.tsv'), sep="\t", header=False, index=False)

	
if __name__ == "__main__":
    output_path = os.path.join(os.getcwd(), "data/PDO_cetuximab")
    gex_path = os.path.join(output_path, "treated_dataset_DGE_filtered.tsv")
    binding_site_path = os.path.join(output_path, "TFLink_Homo_sapiens_bindingSites_SS_annotation_v1.0.tsv") # file di TFLink 
    TF_path = os.path.join(output_path, "Homo_sapiens_TF.txt") # file di AnimalTFDB4
    gex_positions_path = extract_tss_regions(gex_path, output_path)
    find_promoter_regulations(gex_positions_path, binding_site_path, TF_path, output_path)
    string_call(gex_path, TF_path, output_path)
	
	
