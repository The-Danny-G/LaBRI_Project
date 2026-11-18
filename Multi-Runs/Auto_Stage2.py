# Creating our own adata
import numpy as np
import pandas as pd
import liana as li
import scanpy as sc
import anndata as ad
import scipy.sparse as sp
import argparse
import pickle#
import sys
from pathlib import Path

def find_project_root(marker="README.md"):
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / marker).exists():
            return p
    raise FileNotFoundError(f"No {marker} found above {here}")

ROOT = find_project_root()

# Import parameters
parser = argparse.ArgumentParser(description="HPC Script")
parser.add_argument('-idx', '--model_index', 
                    type=int)
parser.add_argument('-met', '--method', 
                    type=int)

args = parser.parse_args()
index = args.model_index
method = args.method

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

def adata_maker_alt(counts, sep_time=False, time=0):

    if sep_time:

        res = counts[counts['time']==time]

    else:
        res=counts

    # Convert indices to string FIRST
    res.index = res.index.astype(str)
    res.columns = res.columns.astype(str)

    # Converting to Anndata object
    sparse_matrix = sp.csr_matrix(res.iloc[:,2:].to_numpy(dtype=np.float32))
    synth_adata = ad.AnnData(sparse_matrix)

    # Naming rows and columns (now they're already strings)
    synth_adata.obs_names = res.index
    synth_adata.var_names = res.columns.to_list()[2:]

    # Adding metadata
    synth_adata.obs['celltype'] = res['celltype'].values
    if not sep_time:
        synth_adata.obs['time'] = res['time']

    # Store the same matrix in .raw.X
    raw_adata = ad.AnnData(sparse_matrix.copy())
    raw_adata.obs_names = synth_adata.obs_names
    raw_adata.var_names = synth_adata.var_names
    synth_adata.raw = raw_adata

    return synth_adata


def method0(INDEX):

    counts = pd.read_csv(ROOT/"Multi-Runs/counts_holder.csv")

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
    edge_data.to_csv(ROOT/"Multi-Runs/edge_data_holder.csv", index=0)

def method1(INDEX):

    counts = pd.read_csv(ROOT/"Multi-Runs/counts_holder.csv")

    # Three different datasets for the three time points
    synM0 = adata_maker(counts, True, 0)
    synM3 = adata_maker(counts, True, 3)
    synM27 = adata_maker(counts, True, 27)

    # Getting magnitude ranks straight from adata
    def rank_getter(syndata):

        li.mt.rank_aggregate(syndata,
                            groupby='celltype',
                            resource_name='consensus',
                            expr_prop=0.2,
                            min_cells=4,
                            verbose=True,
                            use_raw=False)  

        return(syndata.uns['liana_res'])

    ranksM0 = rank_getter(synM0)
    ranksM3 = rank_getter(synM3)
    ranksM27 = rank_getter(synM27)

    def common_maker(ranksM0, ranksM3, ranksM27):

        # Common edges
        common = ranksM0.iloc[:,:4].merge(ranksM3.iloc[:,:4], how='inner').merge(ranksM27.iloc[:,:4], how='inner')

        # Adding extra columns
        common['magnitude_rank_0'] = 0
        common['magnitude_rank_3'] = 0
        common['magnitude_rank_27'] = 0

        ranks = [ranksM0, ranksM3, ranksM27]
        times = [0, 3, 27]

        # Getting corresponding magnitude data
        for j in range(3):

            rank = ranks[j]

            for i in range(len(common)):

                row = common.iloc[i,:4]
                idx = rank.iloc[:,:4].index[(rank.iloc[:,:4] == pd.Series(row)).all(axis=1)][0]

                common.loc[i,f'magnitude_rank_{times[j]}'] = rank.loc[i,'magnitude_rank']

        # Getting average magnitude rank
        common['magnitude_rank'] = 0

        for i in range(len(common)):

            common.loc[i,'magnitude_rank'] = np.mean([common.loc[i,'magnitude_rank_0'], common.loc[i,'magnitude_rank_3'], common.loc[i,'magnitude_rank_27']])

        # Min-max normalising this average rank 
        col = common['magnitude_rank']
        common['magnitude_rank'] = (col - col.min()) / (col.max() - col.min())

        # Sorting by this
        common = common.sort_values(by='magnitude_rank')

        return(common)

    common = common_maker(ranksM0, ranksM3, ranksM27)

    # Saving important results
    edge_data = common
    edge_data.to_csv(ROOT/"Multi-Runs/edge_data_holder.csv", index=0)

def method2(INDEX):

    counts = pd.read_csv(ROOT/"Multi-Runs/counts_holder.csv")

    synfull = adata_maker_alt(counts)

    resource = li.rs.select_resource('consensus')
    new_resource = resource.copy()

    for i in range(len(resource)):

        receptor = resource.loc[i,'receptor']

        split_receptor = receptor.split('_')

        if len(split_receptor) > 1:

            for gene in split_receptor:

                new_row = {'ligand':resource.loc[i,'ligand'], 'receptor': gene}
                new_resource = pd.concat([new_resource, pd.DataFrame([new_row])], ignore_index=True)

    synfull.var_names = synfull.var_names.str.replace("_", "-", regex=False)
    synfull.raw.var.index = synfull.raw.var.index.str.replace("_", "-", regex=False)

    li.mt.rank_aggregate(synfull,
                     groupby='celltype',
                     resource=new_resource,
                     expr_prop=0.2,
                     min_cells=4,
                     verbose=True,
                     use_raw=True,
                     return_all_lrs=False)  

    # Saving important results
    edge_data = synfull.uns['liana_res']
    # Changing names back
    edge_data.loc[:,'ligand_complex'] = edge_data.loc[:,'ligand_complex'].str.replace("-", "_", regex=False)
    edge_data.to_csv(ROOT/"Multi-Runs/edge_data_holder.csv", index=0)

def method3(INDEX):

    counts = pd.read_csv(ROOT/"Multi-Runs/counts_holder.csv")

    # Three different datasets for the three time points
    synM0 = adata_maker_alt(counts, True, 0)
    synM3 = adata_maker_alt(counts, True, 3)
    synM27 = adata_maker_alt(counts, True, 27)

    syns = [synM0, synM3, synM27]

    resource = li.rs.select_resource('consensus')

    new_resource = resource.copy()

    for i in range(len(resource)):

        receptor = resource.loc[i,'receptor']

        split_receptor = receptor.split('_')

        if len(split_receptor) > 1:

            for gene in split_receptor:

                new_row = {'ligand':resource.loc[i,'ligand'], 'receptor': gene}
                new_resource = pd.concat([new_resource, pd.DataFrame([new_row])], ignore_index=True)    

    for synfull in syns:

        synfull.var_names = synfull.var_names.str.replace("_", "-", regex=False)
        synfull.raw.var.index = synfull.raw.var.index.str.replace("_", "-", regex=False)

    # Getting magnitude ranks straight from adata
    def rank_getter(syndata):

        li.mt.rank_aggregate(syndata,
                            groupby='celltype',
                            resource=new_resource,
                            expr_prop=0.2,
                            min_cells=4,
                            verbose=True,
                            use_raw=True)  

        return(syndata.uns['liana_res'])

    ranksM0 = rank_getter(synM0)
    ranksM3 = rank_getter(synM3)
    ranksM27 = rank_getter(synM27)

    ascendings = [True, False, True, False, False, False, False, False, True]
    metrics = ['magnitude_rank', 'lr_means', 'cellphone_pvals', 'expr_prod', 'scaled_weight', 'lr_logfc',
        'spec_weight', 'lrscore', 'specificity_rank']

    def common_maker(ranksM0, ranksM3, ranksM27):

        # Union of edges: keep every edge that appears in any of the three frames
        common = (ranksM0.iloc[:, :4]
                .merge(ranksM3.iloc[:, :4], how='outer')
                .merge(ranksM27.iloc[:, :4], how='outer'))

        key_cols = common.columns.tolist()
        ranks = [ranksM0, ranksM3, ranksM27]
        times = [0, 3, 27]

        ############################
        # Repeat this for EACH metric
        for i, metric in enumerate(metrics):

            # Attach each frame's magnitude rank via a left merge on the edge columns.
            # Edges missing from a frame get NaN for that time point.
            for rank, t in zip(ranks, times):
                sub = rank[key_cols + [metric]].rename(
                    columns={f'{metric}': f'{metric}_{t}'})
                common = common.merge(sub, how='left', on=key_cols)

            
            rank_cols = [f'{metric}_{t}' for t in times]

            # Average over the time points where the edge is present (NaNs are skipped)
            #common['magnitude_rank'] = common[rank_cols].mean(axis=1)

            # Take the minimum or maximum rank for each
            if ascendings[i]:

                common[metric] = common[rank_cols].min(axis=1)

            else:

                common[metric] = common[rank_cols].max(axis=1)

        ##############################

        # Min-max normalise the average rank
        #col = common['magnitude_rank']
        #common['magnitude_rank'] = (col - col.min()) / (col.max() - col.min())

        # Sort by this
        common = common.sort_values(by='magnitude_rank').reset_index(drop=True)

        return common

    common = common_maker(ranksM0, ranksM3, ranksM27)
        
    # Saving important results
    edge_data = common

    # Changing names back
    edge_data.loc[:,'ligand_complex'] = edge_data.loc[:,'ligand_complex'].str.replace("-", "_", regex=False) 
    
    edge_data.to_csv(ROOT/"Multi-Runs/edge_data_holder.csv", index=0)

def method4(INDEX):

    counts = pd.read_csv(ROOT/"Multi-Runs/counts_holder.csv")

    synfull = adata_maker_alt(counts)

    resource = li.rs.select_resource('consensus')
    new_resource = resource.copy()

    for i in range(len(resource)):

        receptor = resource.loc[i,'receptor']

        split_receptor = receptor.split('_')

        if len(split_receptor) > 1:

            for gene in split_receptor:

                new_row = {'ligand':resource.loc[i,'ligand'], 'receptor': gene}
                new_resource = pd.concat([new_resource, pd.DataFrame([new_row])], ignore_index=True)

    synfull.var_names = synfull.var_names.str.replace("_", "-", regex=False)
    synfull.raw.var.index = synfull.raw.var.index.str.replace("_", "-", regex=False)

    from liana.method import singlecellsignalr, connectome, cellphonedb, natmi, logfc, cellchat, geometric_mean, scseqcomm

    methods = [singlecellsignalr, connectome, cellphonedb, natmi, logfc, cellchat, geometric_mean, scseqcomm]
    new_rank_aggregate = li.mt.AggregateClass(li.mt.aggregate_meta, methods=methods) 

    new_rank_aggregate(synfull,
                     groupby='celltype',
                     resource=new_resource,
                     expr_prop=0.2,
                     min_cells=4,
                     verbose=True,
                     use_raw=True,
                     return_all_lrs=False)  

    # Saving important results
    edge_data = synfull.uns['liana_res']
    # Changing names back
    edge_data.loc[:,'ligand_complex'] = edge_data.loc[:,'ligand_complex'].str.replace("-", "_", regex=False)
    edge_data.to_csv(ROOT/"Multi-Runs/edge_data_holder.csv", index=0)


if __name__ == "__main__":

    if method == 0:

        method0(index)

    if method == 1:

        method1(index)

    if method == 2:

        method2(index)

    if method == 3:

        method3(index)

    if method == 4:

        method4(index)