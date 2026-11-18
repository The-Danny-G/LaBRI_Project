import pandas as pd
import pickle
import numpy as np
import re
import sys
import argparse
from pathlib import Path

def find_project_root(marker="README.md"):
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / marker).exists():
            return p
    raise FileNotFoundError(f"No {marker} found above {here}")

ROOT = find_project_root()

sys.path.append(str(ROOT / "functions"))
from pipeline_functions import *

# Import parameters
parser = argparse.ArgumentParser(description="HPC Script")
parser.add_argument('-idx', '--model_index', 
                    type=int)
parser.add_argument('-sg1', '--stage1_method', 
                    type=int)
parser.add_argument('-sg2', '--stage2_method', 
                    type=int)
parser.add_argument('-mod', "--model",
                    type = str)

args = parser.parse_args()
index = args.model_index
stage2 = args.stage2_method
stage1 = args.stage1_method
model = args.model


# Loading Data

def main(index):

    # Loading Boolean network and top edges
    with open(ROOT/f'data/{model}.pkl', 'rb') as f:
        BNlist = pickle.load(f)

    BN_0 = BNlist['funcs'][index]
    edgedata = pd.read_csv(ROOT/"Multi-Runs/edge_data_holder.csv")

    # Splitting complexes

    # Getting node names
    df = pd.read_csv(ROOT/"Multi-Runs/counts_holder.csv")
    gene_names = df.columns[2:].to_list()

    edgedata = split_complexes(edgedata, gene_names)


    # Convering BN 
    cell_types = ["CLL_B", "T_CD8", "T_CD4", "NK"]
    true_edges = rules_to_edges(BN_0, cell_types)

    ########## Results 1) Typing up LIANA results

    # Getting
    rows_as_strings = edgedata.iloc[:,:4].astype(str).agg(" & ".join, axis=1).tolist()

    ##### Do the following for EACH metric (could be a bit long)
    #metrics = ['lr_means', 'cellphone_pvals', 'expr_prod', 'scaled_weight', 'lr_logfc',
    #   'spec_weight', 'lrscore', 'specificity_rank', 'magnitude_rank']
    metrics = edgedata.columns[4:].to_list()

    for metric in metrics:

        # Load dataframe
        df = pd.read_csv(ROOT/f"Results/met{stage1}_met{stage2}_mod_{model}/final_results_{metric}.csv")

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
        df.to_csv(ROOT/f"Results/met{stage1}_met{stage2}_mod_{model}/final_results_{metric}.csv", index = 0)



if __name__ == "__main__":

    main(index)