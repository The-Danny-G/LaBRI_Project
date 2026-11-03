import pandas as pd
import pickle
import numpy as np
import re
import sys
import argparse

sys.path.append('functions/')
from pipeline_functions import *

# Import parameters
parser = argparse.ArgumentParser(description="HPC Script")
parser.add_argument('-idx', '--model_index', 
                    type=int)

args = parser.parse_args()
index = args.model_index

# Loading Data

def main(index):

    # Loading Boolean network and top edges
    with open('../CCCInference_CadotApplication/data/ensemble.pkl', 'rb') as f:
        BNlist = pickle.load(f)

    BN_0 = BNlist['funcs'][index]

    edgedata = pd.read_csv("Data/edge_data.csv")




    # Convering BN 

    cell_types = ["CLL_B", "T_CD8", "T_CD4", "NK"]
    edges = rules_to_edges(BN_0, cell_types)


    # Comparison

    # Define columns to check the rows are equal
    keys = ["source", "target", "ligand_complex", "receptor_complex"]

    edge_data_flagged, bn_edges_flagged = compare_edges(edgedata, edges, keys)
    bn_edges_flagged = bn_edges_flagged.fillna(2)

    # Seeing what percentage of edges are found by LIANA

    hits = np.array(bn_edges_flagged['is_in_LIANA'])

    print(f"Final Percentage is {np.sum(hits)/len(hits)*100}")



    # Typing up results
    rows_as_strings = bn_edges_flagged.iloc[:,:4].astype(str).agg(" & ".join, axis=1).tolist()

    # Load dataframe
    df = pd.read_csv("Data/final_results.csv")

    # For every edge we see in this BN
    for i, edge in enumerate(rows_as_strings):

        # If it's already in the data, add it
        if edge in df.columns:

            df.loc[index, edge] = bn_edges_flagged["magnitude_rank"].iloc[i]

        # If not, add the column, then add it
        else:

            df[edge] = np.nan
            df.loc[index, edge] = bn_edges_flagged["magnitude_rank"].iloc[i]

    # Save dataframe again
    df.to_csv("Data/final_results.csv", index = 0)

if __name__ == "__main__":

    main(index)