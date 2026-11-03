import os, json, pickle
import numpy as np
import pandas as pd

#####
# GLOBAL VARIABLES
#####

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # cadotapplication/ (this file lives in scripts/)
DATA_DIR = os.path.join(HERE, 'Data'); os.makedirs(DATA_DIR, exist_ok=True)
_DATA_CACHE = os.path.join(DATA_DIR, 'binarized_data.pkl')

CADOT_H5AD = ('Data/CITESeq/citeseq_cadot.h5ad')
CELL_TYPES = ['CLL_B', 'Monocytes', 'T_CD4', 'T_CD8', 'NK']
TIMEPOINTS = ['M0', 'M3', 'M27']
TP_TO_INT = {'M0': 0, 'M3': 3, 'M27': 27}
N_HVG, MIN_CELLS = 500, 20
DOR_THRESHOLD = 0.8            # scBoolSeq dropout-rate threshold (mc5)
STRATEGIES = ['mode', 'mean', 'median']


def prepare_data(force: bool = False) -> dict:
    """Load Cadot CITE-seq, pick HVGs per cell type, binarise with scBoolSeq (dor=0.8), aggregate
    per timepoint (mode/mean/median), and intersect with the LIANA consensus L/R gene sets.
    Returns (and caches) a dict with binarised_data, strategy_profiles, ligands, receptors, ..."""
    if os.path.exists(_DATA_CACHE) and not force:
        return pickle.load(open(_DATA_CACHE, 'rb'))
    import scanpy as sc
    from scboolseq import scBoolSeq
    from scboolseq.meta import CellAggregator
    import liana as li

    adata = sc.read_h5ad(CADOT_H5AD)

    def make_tmp(sub):
        tmp = sc.AnnData(X=sub.layers['log1p'].copy(),
                         obs=sub.obs[['timepoint']].copy(), var=sub.var.copy())
        tmp.obs['timepoint'] = tmp.obs['timepoint'].cat.remove_unused_categories()
        return tmp

    hvg_per_ct = {}
    for ct in CELL_TYPES:
        sub = adata[adata.obs['cell_type'] == ct].copy()
        tmp = make_tmp(sub)
        use_batch = tmp.obs['timepoint'].value_counts().min() >= 50
        sc.pp.highly_variable_genes(tmp, flavor='seurat_v3', n_top_genes=min(N_HVG, tmp.n_vars),
                                    batch_key='timepoint' if use_batch else None, subset=False)
        hvg_per_ct[ct] = set(tmp.var_names[tmp.var['highly_variable']].tolist())
        del tmp, sub

    strategy_profiles, expressed_genes, categories = {}, {}, {}
    for ct in CELL_TYPES:
        adata_ct = adata[adata.obs['cell_type'] == ct]
        if adata_ct.n_obs < MIN_CELLS:
            continue
        ref = adata_ct.to_df()[list(hvg_per_ct[ct])]
        expressed = ref.columns[ref.sum(axis=0) > 0].tolist()
        ref = ref[expressed]
        scb = scBoolSeq(dor_threshold=DOR_THRESHOLD, zeroinf_binarizer='quantile', confidence=0.75)
        scb.fit(ref)
        agg = CellAggregator(scb.binarize(ref), adata_ct.obs.groupby('timepoint'))
        strategy_profiles[ct] = {s: getattr(agg, s) for s in STRATEGIES}
        expressed_genes[ct] = expressed
        categories[ct] = scb.criteria_['Category'].value_counts().to_dict()

    binarized_data, rows = {}, []
    for ct, profs in strategy_profiles.items():
        mode_prof = profs['mode']; binarized_data[ct] = {}
        for tp in TIMEPOINTS:
            if tp in mode_prof.index:
                s = mode_prof.loc[tp]; binarized_data[ct][tp] = s
                rows.append(dict(cell_type=ct, timepoint=tp, n_genes=int(s.notna().sum()),
                                 n_on=int((s == 1).sum()), n_off=int((s == 0).sum()),
                                 n_nan=int(s.isna().sum())))
    binarized_summary = pd.DataFrame(rows)

    resource = li.rs.select_resource('consensus')
    ligand_genes, receptor_genes = set(), set()
    for lig in resource['ligand']:   ligand_genes.update(lig.split('_'))
    for rec in resource['receptor']: receptor_genes.update(rec.split('_'))
    ligands, receptors = {}, {}
    for ct, exp in expressed_genes.items():
        ligands[ct] = sorted(set(exp) & ligand_genes)
        receptors[ct] = sorted(set(exp) & receptor_genes)

    cache = dict(binarized_data=binarized_data, binarized_summary=binarized_summary,
                 strategy_profiles=strategy_profiles, expressed_genes=expressed_genes,
                 categories=categories, ligands=ligands, receptors=receptors,
                 ligand_genes=ligand_genes, receptor_genes=receptor_genes, hvg_per_ct=hvg_per_ct)
    pickle.dump(cache, open(_DATA_CACHE, 'wb'))
    return cache
