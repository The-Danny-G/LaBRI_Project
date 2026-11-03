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

sys.path.append('functions/')
from pipeline_functions import *

# Import parameters
parser = argparse.ArgumentParser(description="HPC Script")
parser.add_argument('-idx', '--model_index', 
                    type=int)

args = parser.parse_args()
index = args.model_index

def main(INDEX):

    # Importing 
    with open('../CCCInference_CadotApplication/data/ensemble.pkl', 'rb') as f:
        BNlist = pickle.load(f)

    # List of BNs
    fullBNlist = []

    # Choosing specific BN
    BN_0 = BNlist['funcs'][INDEX]

    print("1: IMPORT COMPLETE")




    # Defining nodes, receptors and ligands globally for simulation
    NODES = [x for x, y in BN_0.items()]
    RECEPTORS = [x for x in NODES if x.startswith('R')]
    LIGANDS = [x for x in NODES if x.startswith('L')]

    # Opening file
    with open('Data/configurations.json', 'r') as f:
        time_point_data = json.load(f)

    init_state = time_point_data['M0']

    # Defining initial state from conf
    INITIAL_LIGANDS = {x: y for x, y in init_state.items() if x in LIGANDS}


    # Simulating
    boolean_trace = simulate_model(BN_0, NODES, RECEPTORS, LIGANDS, INITIAL_LIGANDS, max_steps = 3)

    # Possible removal of irrelevant nodes?
    removal = False

    if removal:
        
        key_nodes = ['L_CLL_B_CALM1', 'L_CLL_B_CD52', 'L_CLL_B_FCER2', 'L_CLL_B_GSTP1', 'L_CLL_B_HSP90AA1',
            'L_CLL_B_PTMA', 'L_NK_B2M', 'L_NK_CALM2', 'L_NK_CCL4', 'L_NK_HLA_DPA1', 'L_NK_HLA_DRA',
            'L_NK_HSPA8', 'L_NK_IL32', 'L_NK_LGALS1', 'L_NK_S100A4', 'L_T_CD4_CCL5', 'L_T_CD4_CD52',
                'L_T_CD4_HLA_B', 'L_T_CD4_HLA_C', 'L_T_CD4_HLA_DPA1', 'L_T_CD4_HLA_DRA', 'L_T_CD4_HSP90AA1',
                'L_T_CD4_RPS19', 'L_T_CD4_S100A8', 'L_T_CD8_CCL4', 'L_T_CD8_CCL5', 'L_T_CD8_CD48',
                    'L_T_CD8_CD52', 'L_T_CD8_CLEC2B', 'L_T_CD8_HSPA8', 'L_T_CD8_LGALS1', 'R_CLL_B_CD69',
                    'R_CLL_B_FFAR2', 'R_CLL_B_ITGA10', 'R_CLL_B_KLRF1', 'R_NK_ITGAX', 'R_NK_KIR2DL3',
                        'R_NK_KIR3DL2', 'R_T_CD4_CD2', 'R_T_CD4_TSPAN17', 'R_T_CD8_CD2', 'R_T_CD8_CD69',
                        'R_T_CD8_CD8A', 'R_T_CD8_IL2RG', 'R_T_CD8_KLRC2']

        boolean_trace = boolean_trace[[x for x in boolean_trace.columns if x in key_nodes]]

    # Converting to long format
    boolean_trace_long = pivot_celltypes_longer2(boolean_trace, ['CLL_B', 'NK', 'T_CD4', 'T_CD8'], keep_side= False)


    print("2: SIMULATION COMPLETE")




    # Loading full dataset
    cadotfull = sc.read_h5ad("Data/CITESeq/citeseq_cadot.h5ad")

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

    counts.to_csv("Data/counts.csv")


    print("4: SYNTHESIS COMPLETE")

if __name__ == "__main__":

    main(index)
