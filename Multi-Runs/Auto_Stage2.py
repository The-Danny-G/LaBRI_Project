# Creating our own adata
import numpy as np
import pandas as pd
import liana as li
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
import argparse
import pickle

# Import parameters
parser = argparse.ArgumentParser(description="HPC Script")
parser.add_argument('-idx', '--model_index', 
                    type=int)

args = parser.parse_args()
index = args.model_index

def main(INDEX):

    # Loading Data
    def adata_maker(counts, sep_time=False, time=0):

        if sep_time:

            res = counts[counts['time']==time]

        else:
            res=counts

        # Convert indices to string FIRST
        res.index = res.index.astype(str)
        res.columns = res.columns.astype(str)

        # Converting to Anndata object
        sparse_matrix = sp.csr_matrix(res.iloc[:,3:].to_numpy(dtype=np.float32))
        synth_adata = ad.AnnData(sparse_matrix)

        # Naming rows and columns (now they're already strings)
        synth_adata.obs_names = res.index
        synth_adata.var_names = res.columns.to_list()[3:]

        # Adding metadata
        synth_adata.obs['celltype'] = res['celltype'].values
        if not sep_time:
            synth_adata.obs['time'] = res['time']

        return synth_adata

    counts = pd.read_csv("Data/counts.csv")




    # Converting to adata object
    synfull = adata_maker(counts)


    # Running LIANA
    # Getting magnitude ranks straight from adata
    li.mt.rank_aggregate(synfull,
                        groupby='celltype',
                        resource_name='consensus',
                        expr_prop=0.2,
                        min_cells=15,
                        verbose=True,
                        use_raw=False)  


    # Saving important results
    edge_data = synfull.uns['liana_res']
    edge_data.to_csv("Data/edge_data.csv", index=0)


    # Saving LIANA interaction graph
    with open('data/final_results_LIANA.pkl', 'rb') as f:
        liana_data = pickle.load(f)

    # Going from LIANA to inference graph
    ig = []

    for i in range(len(edge_data)):

        # Making funcs part
        node = "R_" + edge_data.loc[i,'target'] + "_" + edge_data.loc[i,'receptor_complex']
        rule = "L_" + edge_data.loc[i,'source'] + "_" + edge_data.loc[i,'ligand_complex']

        # Making igs part
        ig.append((rule,node,{'sign':1, 'label': '+'}))

    liana_data[INDEX] = ig    

    with open(f'data/final_results_LIANA.pkl', 'wb') as f:
        pickle.dump(liana_data, f)

if __name__ == "__main__":

    main(index)