import sys
import pandas as pd
import pickle
import bonesis
import argparse
import re
import json
import numpy as np
import matplotlib.pyplot as plt
import liana as li
import scanpy as sc
from numba import njit, prange, types
from numba.typed import List
from scboolseq import scBoolSeq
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
parser.add_argument('-met', '--method', 
                    type=int)
parser.add_argument('-mod', "--model",
                    type = str)

args = parser.parse_args()
index = args.model_index
method = args.method
model = args.model

def method0(INDEX):

    # Importing 
    with open(ROOT/f'data/{model}.pkl', 'rb') as f:
        BNlist = pickle.load(f)

    # Choosing specific BN
    BN_0 = BNlist['funcs'][INDEX]

    print("1: IMPORT COMPLETE")




    # Defining nodes, receptors and ligands globally for simulation
    NODES = [x for x, y in BN_0.items()]
    RECEPTORS = [x for x in NODES if x.startswith('R')]
    LIGANDS = [x for x in NODES if x.startswith('L')]

    # Opening file
    with open(ROOT/'data/configurations.json', 'r') as f:
        time_point_data = json.load(f)

    init_state = time_point_data['M0']

    # Defining initial state from conf
    INITIAL_LIGANDS = {x: y for x, y in init_state.items() if x in LIGANDS}


    # Simulating
    boolean_trace = simulate_model(BN_0, NODES, RECEPTORS, LIGANDS, INITIAL_LIGANDS, max_steps = 3)

    # Converting to long format
    boolean_trace_long = pivot_celltypes_longer2(boolean_trace, ['CLL_B', 'NK', 'T_CD4', 'T_CD8'], keep_side= False)


    print("2: SIMULATION COMPLETE")

    # Loading full dataset
    cadotfull = sc.read_h5ad(ROOT/"data/scRNA_Data/cadotfull.h5ad")

    # Removing duplicates
    cadotfull.obs_names_make_unique()
    cadotfull.var_names_make_unique()

    # Ensure CSR float32 and not a view
    import scipy.sparse as sps
    if sps.issparse(cadotfull.X):
        cadotfull.X = sps.csr_matrix(cadotfull.X, dtype=np.float32).copy()
    else:
        cadotfull.X = np.asarray(cadotfull.X, dtype=np.float32).copy()

    # To dataframe
    fulldata = pd.DataFrame.sparse.from_spmatrix(cadotfull.X, columns=cadotfull.var_names, index = cadotfull.obs_names)

    # Subsetting to genes which appear in our model
    citegenes = cadotfull.var_names.to_list()
    modelgenes = boolean_trace_long.iloc[:,1:].columns.to_list()
    subsetdata = fulldata[[x for x in modelgenes if x in citegenes]]

    # Converting back to non sparse
    subsetdata = pd.DataFrame(np.array(subsetdata), columns = subsetdata.columns, index = subsetdata.index)

    # Train model on data
    scbool = scBoolSeq().fit(subsetdata)


    print("3: TRAINING COMPLETE")



    # Creating dataframe of Boolean trace
    boolean_trace_long = boolean_trace_long.fillna(0)

    # Adding time series element
    boolean_trace_long.insert(0, 'time', np.concatenate([np.repeat(0,4), np.repeat(3,4), np.repeat(27,4)]))

    # Get full matrix
    mat = np.array(boolean_trace_long.iloc[:,2:])

    # Duplicate it N times
    dups = 100
    dupmat = np.concatenate([mat for i in range(dups)],axis=0)

    # Put it back into a dataframe and keep the other columns 
    boolean_trace_long_dup = pd.DataFrame(dupmat,columns=boolean_trace_long.columns[2:])
    duptimes = np.concatenate([boolean_trace_long['time'] for i in range(dups)])
    dupcelltypes = np.concatenate([boolean_trace_long['celltype'] for i in range(dups)])

    boolean_trace_long_dup = boolean_trace_long_dup.astype(float)

    # Generating synthetic data
    counts = scbool.sample_counts(boolean_trace_long_dup)

    counts.insert(0,'celltype',dupcelltypes)
    counts.insert(0,'time',duptimes)

    counts['time'] = counts['time'].astype('category')

    counts.to_csv(ROOT/"Multi-Runs/counts_holder.csv", index=0)


    print("4: SYNTHESIS COMPLETE")


def method1(INDEX):

    # Importing 
    with open(ROOT/f'data/{model}.pkl', 'rb') as f:
        BNlist = pickle.load(f)

    # Choosing specific BN
    BN_0 = BNlist['funcs'][INDEX]

    print("1: IMPORT COMPLETE")


    # Defining nodes, receptors and ligands globally for simulation
    NODES = [x for x, y in BN_0.items()]
    RECEPTORS = [x for x in NODES if x.startswith('R')]
    LIGANDS = [x for x in NODES if x.startswith('L')]

    # Opening file
    with open(ROOT/'data/configurations.json', 'r') as f:
        time_point_data = json.load(f)

    init_state = time_point_data['M0']

    # Defining initial state from conf
    INITIAL_LIGANDS = {x: y for x, y in init_state.items() if x in LIGANDS}


    # Simulating
    boolean_trace = simulate_model(BN_0, NODES, RECEPTORS, LIGANDS, INITIAL_LIGANDS, max_steps = 3)

    # Converting to long format
    boolean_trace_long = pivot_celltypes_longer2(boolean_trace, ['CLL_B', 'NK', 'T_CD4', 'T_CD8'], keep_side= False)


    print("2: SIMULATION COMPLETE")




    # Loading full dataset
    cadotfull = sc.read_h5ad(ROOT/"data/scRNA_Data/cadotfull.h5ad")

    # Removing duplicates
    cadotfull.obs_names_make_unique()
    cadotfull.var_names_make_unique()

    # Ensure CSR float32 and not a view
    import scipy.sparse as sps
    if sps.issparse(cadotfull.X):
        cadotfull.X = sps.csr_matrix(cadotfull.X, dtype=np.float32).copy()
    else:
        cadotfull.X = np.asarray(cadotfull.X, dtype=np.float32).copy()

    # To dataframe
    fulldata = pd.DataFrame.sparse.from_spmatrix(cadotfull.X, columns=cadotfull.var_names, index = cadotfull.obs_names)

    # Subsetting to genes which appear in our model
    citegenes = cadotfull.var_names.to_list()
    modelgenes = boolean_trace_long.iloc[:,1:].columns.to_list()
    subsetdata = fulldata[[x for x in modelgenes if x in citegenes]]

    # Converting back to non sparse
    subsetdata = pd.DataFrame(np.array(subsetdata), columns = subsetdata.columns, index = subsetdata.index)

    # Train model on data
    scbool = scBoolSeq().fit(subsetdata)


    print("3: TRAINING COMPLETE")

    # Creating dataframe of Boolean trace
    boolean_trace_long = boolean_trace_long.fillna(0)

    # Adding time series element
    boolean_trace_long.insert(0, 'time', np.concatenate([np.repeat(0,4), np.repeat(3,4), np.repeat(27,4)]))

    # Duplicate EACH CELLTYPE for a different proportion of total sims
    total_sim = 3000

    # Four cell types
    celltypes = ['CLL_B', 'NK', 'T_CD4', 'T_CD8']

    # Split the total simulations into respective proportions of the real data
    test = cadotfull.obs['cell_type']
    props = [len(test[test==x]) for x in celltypes]
    celltype_sim = props/np.sum(props)*total_sim
    celltype_sim = [int(x) for x in celltype_sim]

    # Final output which will be added on
    final_times= []
    final_celltypes = []
    final_matrix = np.empty((0,len(modelgenes)))

    # FOR EACH CELL TYPE
    for i, celltype in enumerate(celltypes):

        # Take the subset
        boolean_trace_long_sub = boolean_trace_long[boolean_trace_long['celltype']==celltype]

        # Get full matrix
        mat = np.array(boolean_trace_long_sub.iloc[:,2:])

        # Duplicate it corresponding to its proportion
        dups = celltype_sim[i]
        dupmat = np.concatenate([mat for i in range(dups)],axis=0)

        # Put it back into a dataframe and keep the other columns 
        boolean_trace_long_dup = pd.DataFrame(dupmat,columns=boolean_trace_long_sub.columns[2:])
        boolean_trace_long_dup = boolean_trace_long_dup.astype(float)

        # Track these columns
        final_times.extend(np.concatenate([boolean_trace_long_sub['time'] for i in range(dups)]))
        final_celltypes.extend(np.concatenate([boolean_trace_long_sub['celltype'] for i in range(dups)]))

        # Generate scBoolseq data based off the subset
        counts_sub = scbool.sample_counts(boolean_trace_long_dup)

        # Add this to the final matrix
        final_matrix = np.vstack([final_matrix, counts_sub])

        
    # Assembling it all together
    final_counts = pd.DataFrame(final_matrix, columns = modelgenes)
    final_counts.insert(0,'celltype',final_celltypes)
    final_counts.insert(0,'time',final_times)

    final_counts['time'] = final_counts['time'].astype('category')

    final_counts.to_csv(ROOT/"Multi-Runs/counts_holder.csv", index = 0)


    print("4: SYNTHESIS COMPLETE")



if __name__ == "__main__":

    if method == 0:

        method0(index)

    if method == 1:

        method1(index)