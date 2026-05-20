import os
import pickle
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from typing import Optional
from netZooPy.panda.panda import Panda


def __constructGraph__(unique_genes: pd.DataFrame, links: pd.DataFrame) -> nx.DiGraph:
	'''
		Function that constructs the graph from the GRN.	
		Input:
		------
			- unique_genes: pandas.DataFrame with name and identifier (integer) for each gene or TFs
			- links: pandas.DataFrame with idetifier for the TF, for the gene and the strenght of the reuglation
		Output:
		-------
			- nx.DiGraph representing the GRN
	'''
	def _split_label_(label:str) -> str:
		'''
			Function that splits labels in multiple lines.
			Input:
			------
				- label: str, label to split
			Output:
			------
				- splitted label
		'''
		ll = len(label)
		if ll>6: 
			return (label[0: int(np.ceil(ll/2))] 
					+ "\n" + 
					label[int(np.ceil(ll/2)):])
		return label
	
	g = nx.DiGraph()
	g.clear()
	g.add_nodes_from(unique_genes["index"])
	edges = []
	for i in range(0, len(links)):
		edges = edges + [( links.iloc[i]["tf_index"], links.iloc[i]["gene_index"], float(links.iloc[i]["force"]/200) )]
	g.add_weighted_edges_from(edges)

	labels  = {}
	for i in range(len(unique_genes)):
		gene_name, gene_type = unique_genes.iloc[i,0], unique_genes.iloc[i,2]
		labels[i] = {"gene_name":_split_label_(gene_name), "gene_type": gene_type}
	nx.set_node_attributes(g, labels)
	
	return g 


def _plot_network_(g:nx.DiGraph, plot_bipart:bool=False, saving_path:Optional[str]=None, k:float = 2.0, scalar_factor:float=0.5) -> None:
	'''
		Actual plotting function.
		Inputs:
		-------
		- g: nx.Digraph to be plot
		- plot_bipart: bool, plot bipartite graph. Default is false.
		- saving_path: str, path for saving the plot, optional 
		- k: float, regulates edge length. Default is 2
		- scalar_factor: float, regulates node size. Default is 0.5
	'''
	if plot_bipart:
		tfs_nodes = [node[0] for node in g.nodes(data=True) if node[1].get("gene_type", "") == "TF"]
		pos = nx.bipartite_layout(g, nodes=tfs_nodes)
		colors = [data["weight"] for _, _, data in g.edges(data=True)] 
	else:
		pos = nx.spring_layout(g, k=k)
		colors = list(range(len(g.edges)))

	node_color = ["lightcoral" if node[1].get("gene_type", "") == "TF" else "skyblue" for node in g.nodes(data=True)]
	labels = {}
	
	for n, data in g.nodes(data=True):
		gene_name, gene_type = data.get("gene_name", ""), data.get("gene_type", "GENE")
		labels[n] = gene_name

	node_size = max(100, 3000 / len(g.nodes))        # più nodi ⇒ nodi più piccoli
	font_size = max(4, 20 / (len(g.nodes)**0.5))     # più nodi ⇒ font più piccolo

	nx.draw_networkx_nodes(g, pos, nodelist= g.nodes(), node_color= node_color, node_shape= 'o', node_size=node_size, alpha=0.7)
	nx.draw_networkx_edges(g, pos, edge_color=colors, edge_cmap=plt.cm.Blues, arrows=True, width=1.5)
	nx.draw_networkx_labels(g, pos, labels, font_size=font_size)
	
	if saving_path is not None:
		plt.savefig(saving_path)
	plt.show()
	return 


def _construct_graph_(panda_data: pd.DataFrame) -> nx.DiGraph:
	'''
		Function that constructs the directed graph from panda object. Interface to the actual __constructGraph__ which builds intermediate steps.
		Input:
		-----
			- panda_data: pd.DataFrame extracted from Panda object and representing the GRN.
		Output:
		------
			nx.DiGraph representing the network
	'''
	unique_symbols = list(set(panda_data["tf"].values).union(set(panda_data["gene"].values)))
	unique_symbols = pd.DataFrame(unique_symbols, columns=["name"])
	unique_symbols["index"] = unique_symbols.index

	tf_list = list(set(panda_data["tf"].values))
	unique_symbols["type"] = unique_symbols["name"].map(lambda x: get_type(x, tf_list))
	panda_data = panda_data.merge(unique_symbols, how="inner", left_on="tf", right_on="name")
	panda_data = panda_data.drop(labels=["name", "type"], axis=1).rename(columns={"index":"tf_index"})
	panda_data = panda_data.merge(unique_symbols, how="inner", left_on="gene", right_on="name")
	panda_data = panda_data.drop(labels=["name", "type"], axis=1).rename(columns={"index":"gene_index"})
	return __constructGraph__(unique_symbols, panda_data)
	
	
		
def plot_top_genes(panda_object: Panda, top:int, saving_path:Optional[str]=None, plot_bipart:bool=False) -> None:
	'''
		Function plotting the top genes and TFs with highest force.
		Input:
		------
			- panda_object: Panda,
			- top: int, number of top interactions to keep.
			- saving_path: str, path to store the figure, optional.
			- plot_bipart: boolean, whether to plot bipartite graph.
		Output:
		------
			None
	'''

	panda_data = pd.DataFrame(panda_object.export_panda_results, columns=["tf", "gene", "motif", "force"])
	panda_data = panda_data[panda_data.tf != panda_data.gene]
	panda_data = panda_data.sort_values( by=["force"], ascending=False) 
	panda_data = panda_data[0:top]
	panda_graph = _construct_graph_(panda_data)
	_plot_network_(panda_graph, plot_bipart=plot_bipart, saving_path=saving_path)


def plot_interactions_of_interest(panda_object:Panda, gene_names:list, tfs_names:list, saving_path:Optional[str]=None, plot_bipart:bool=False) -> None:
	'''
		Function plotting the prespecified genes and TFs.
		Input:
		------
			- panda_object: Panda,
			- gene_names: list, genes to consider.
			- tf_names: list, TFs to consider.
			- saving_path: str, path to store the figure, optional.
			- plot_bipart: boolean, whether to plot bipartite graph.
		Output:
		------
			None
	'''
	panda_data = pd.DataFrame(panda_object.export_panda_results, columns=["tf", "gene", "motif", "force"])
	if len(gene_names)==0:
		print(f"No gene list provided, considering all genes")
		gene_names = list(set(panda_data.gene.values))
	if len(tfs_names)==0:
		print(f"No TFs list provided, considering all genes")
		tfs_names = list(set(panda_data.tf.values))

	panda_data = panda_data[panda_data.tf != panda_data.gene]
	panda_data = panda_data[(panda_data.gene.isin(gene_names)) & (panda_data.tf.isin(tfs_names))]
	panda_graph = _construct_graph_(panda_data)
	_plot_network_(panda_graph, plot_bipart=plot_bipart, saving_path=saving_path)


def get_type(symbol:str, tf_list: list) -> str:
	'''
		Function identifying in the GRN whether the synbol is a gene or a TF.
		Input:
		------
			- symbol: str, gene name.
			- tf_list: list, names of TFs available in panda object.
		Output:
		------
			- str: identifying whether it is a TF or a gene in the panda object. 
	'''
	if symbol in tf_list:
		return "TF"
	return "GENE"

