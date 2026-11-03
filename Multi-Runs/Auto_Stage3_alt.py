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

    # Splitting complexes

    # Getting node names
    df = pd.read_csv("Data/gene_names.csv")
    gene_names = df.columns[2:].to_list()

    edgedata = split_complexes(edgedata, gene_names)


    # Convering BN 
    cell_types = ["CLL_B", "T_CD8", "T_CD4", "NK"]
    true_edges = rules_to_edges(BN_0, cell_types)

    ########## Results 1) Typing up LIANA results

    # Getting
    rows_as_strings = edgedata.iloc[:,:4].astype(str).agg(" & ".join, axis=1).tolist()

    ##### Do the following for EACH metric (could be a bit long)
    metrics = ['lr_means', 'cellphone_pvals', 'expr_prod', 'scaled_weight', 'lr_logfc',
       'spec_weight', 'lrscore', 'specificity_rank', 'magnitude_rank']

    for metric in metrics:

        # Load dataframe
        df = pd.read_csv(f"Data/final_results_{metric}.csv")

        # For every edge we see in this BN
        for i, edge in enumerate(rows_as_strings):

            # If it's already in the data, add it
            if edge in df.columns:

                df.loc[index, edge] = edgedata[metric].iloc[i]

            # If not, add the column, then add it
            else:

                df[edge] = np.nan
                df.loc[index, edge] = edgedata[metric].iloc[i]

        # Save dataframe again
        df.to_csv(f"Data/final_results_{metric}.csv", index = 0)

    ######### Results 2) Typing up results for the ROC plot thing

    rows_as_strings_true = true_edges.iloc[:,:4].astype(str).agg(" & ".join, axis=1).tolist()

    true_hits = []

    for i, edge in enumerate(rows_as_strings):

        if edge in rows_as_strings_true:

            true_hits.append(1)

        else:

            true_hits.append(0)

    for i, edge in enumerate(rows_as_strings_true):

        if edge not in rows_as_strings:

            true_hits.append(2)

    # Saving
    with open(f'Data/TP_FP.pkl', 'rb') as f:
        holder = pickle.load(f)

    holder[index] = true_hits

    with open('Data/TP_FP.pkl', 'wb') as f:
        pickle.dump(holder, f)   



if __name__ == "__main__":

    main(index)