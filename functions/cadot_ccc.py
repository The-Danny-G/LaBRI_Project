"""cadot_ccc.py: self-contained pipeline for the CLL (Cadot et al.) data-driven CCC application.

The paper's data-driven counterpart of the toy model (`inference_ccc.py`): from a CITE-seq time
course it builds Boolean **observations**, infers the coupled cell-cell communication Boolean
network with BoNesis, and exposes it for Cytoscape / MaBoSS.

Configuration (the "mc5" setting used in the paper): scBoolSeq `dor_threshold=0.8`, BoNesis
`maxclause=5`, coupled multi-cell solve with the paper's PSS constraints (per-timepoint
ligand-locked fixed points + slow R->L step where receptors are frozen at the previous timepoint
+ a reachability chain).

Heavy steps cache to `data/`; pass `force=True` to rebuild. Node names: `L_{ct}_{gene}` (ligand),
`R_{ct}_{gene}` (receptor). Five cell types are binarised (`CLL_B, Monocytes, T_CD4, T_CD8,
NK`); Monocytes have no M27 timepoint, so `modelled_cell_types()` drops them and the coupled
solve covers four.
"""
from __future__ import annotations
import os, json, pickle
import numpy as np
import pandas as pd
from pathlib import Path

def find_project_root(marker="README.md"):
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / marker).exists():
            return p
    raise FileNotFoundError(f"No {marker} found above {here}")

ROOT = find_project_root()

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # cadotapplication/ (this file lives in scripts/)
DATA_DIR = os.path.join(HERE, 'data'); os.makedirs(DATA_DIR, exist_ok=True)
OUT_DIR = os.path.join(HERE, 'outputs'); os.makedirs(OUT_DIR, exist_ok=True)

CADOT_H5AD = ('/Users/victoriabruning/Library/Mobile Documents/com~apple~CloudDocs/'
              'PhD_Git/0_Data/CITEseq_Cadot/citeseq_cadot.h5ad')
CELL_TYPES = ['CLL_B', 'Monocytes', 'T_CD4', 'T_CD8', 'NK']
TIMEPOINTS = ['M0', 'M3', 'M27']
TP_TO_INT = {'M0': 0, 'M3': 3, 'M27': 27}
N_HVG, MIN_CELLS = 500, 20
DOR_THRESHOLD = 0.8            # scBoolSeq dropout-rate threshold (mc5)
STRATEGIES = ['mode', 'mean', 'median']
OBS_STRATEGY = 'mode'
MAXCLAUSE = 5                                       # BoNesis clause budget (mc5)
ENUM_CAP = int(os.environ.get('CCC_ENUM_CAP', '5'))  # networks to enumerate (mc5 default 5; override via env)
CELL_COLORS = {'CLL_B': '#7BA6DE', 'Monocytes': '#C9A0DC', 'T_CD4': '#E8A0BF',
               'T_CD8': '#8FD19E', 'NK': '#F2C879', 'Treg': '#C5B0D5', 'Stromal': '#C49C94'}

_DATA_CACHE = os.path.join(DATA_DIR, 'binarized_data.pkl')
_INF_CACHE = ROOT/'data/inference.pkl'


# ===========================================================================
# Node-name spelling: one canonical form for every consumer
# ===========================================================================
# BoNesis sanitises '-' to '_' in node ids, so the artifacts inside inference.pkl end up in two
# spellings: 'edges', 'explainable', 'obs' and 'node_meta' keep raw HGNC symbols
# (L_CLL_B_HLA-A) while 'agg_ig', 'example_funcs' and 'all_funcs' are sanitised
# (L_CLL_B_HLA_A). Every consumer that cross-references two of these silently misses on the 39
# hyphenated (HLA) nodes. Load through `load_inference()` and the whole dict speaks one language.
def canon(name: str) -> str:
    """Canonical node id: the MaBoSS/BoNesis-sanitised spelling, '-' -> '_'."""
    return name.replace('-', '_')


def load_inference(path: str = None) -> dict:
    """inference.pkl with every node name canonicalised. Use this instead of pickle.load().

    Raises if canonicalisation would merge two distinct nodes, so a future gene named with both
    spellings cannot collapse into one row unnoticed."""
    inf = pickle.load(open(path or _INF_CACHE, 'rb'))
    raw = ({x for (u, v, *_) in inf['edges'] for x in (u, v)} | set(inf['explainable'])
           | {n for d in inf['obs'].values() for n in d} | set(inf['node_meta']))
    collisions = {}
    for n in raw:
        collisions.setdefault(canon(n), set()).add(n)
    clashes = {c: v for c, v in collisions.items() if len(v) > 1}
    if clashes:
        raise ValueError(f'node names collide once canonicalised: {clashes}')

    out = dict(inf)
    out['edges'] = [(canon(u), canon(v), d) for (u, v, d) in inf['edges']]
    out['explainable'] = sorted(canon(n) for n in inf['explainable'])
    out['obs'] = {tp: {canon(n): v for n, v in d.items()} for tp, d in inf['obs'].items()}
    out['node_meta'] = {canon(n): m for n, m in inf['node_meta'].items()}
    out['agg_ig'] = {(canon(u), canon(v), s): c for (u, v, s), c in inf['agg_ig'].items()}
    out['example_funcs'] = {canon(n): f for n, f in inf['example_funcs'].items()}
    out['all_funcs'] = [{canon(n): f for n, f in d.items()} for d in inf.get('all_funcs', [])]
    return out


# ===========================================================================
# 0. Observations from data: HVG -> scBoolSeq -> LIANA L/R filter -> aggregate
# ===========================================================================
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


def modelled_cell_types(data: dict):
    """Cell types with all three timepoints observed (the coupled model's cells)."""
    sp = data['strategy_profiles']
    return [ct for ct in data['ligands']
            if all(tp in sp[ct][OBS_STRATEGY].index for tp in TIMEPOINTS)]


def node_meta(data: dict):
    meta = {}
    for ct in data['ligands']:
        for g in data['ligands'][ct]:   meta[f'L_{ct}_{g}'] = ('L', ct, g)
        for g in data['receptors'][ct]: meta[f'R_{ct}_{g}'] = ('R', ct, g)
    return meta


def build_observations(data: dict) -> dict:
    """One partial Boolean observation per timepoint (the `mode` aggregation), over the L/R nodes."""
    sp = data['strategy_profiles']
    obs = {tp: {} for tp in TIMEPOINTS}
    for ct in data['ligands']:
        prof = sp[ct][OBS_STRATEGY]
        for tp in TIMEPOINTS:
            if tp not in prof.index:
                continue
            row = prof.loc[tp]
            for g in data['ligands'][ct]:
                v = row.get(g, np.nan)
                if not pd.isna(v): obs[tp][f'L_{ct}_{g}'] = int(v)
            for g in data['receptors'][ct]:
                v = row.get(g, np.nan)
                if not pd.isna(v): obs[tp][f'R_{ct}_{g}'] = int(v)
    obs = {tp: d for tp, d in obs.items() if d}
    json.dump(obs, open(os.path.join(DATA_DIR, 'observations.json'), 'w'), indent=2)
    return obs


def lr_pairs(data: dict) -> set:
    import liana as li
    pairs = set()
    for _, r in li.rs.select_resource('consensus').iterrows():
        for lg in r['ligand'].split('_'):
            for rg in r['receptor'].split('_'):
                pairs.add((lg, rg))
    return pairs


def oscillations(data: dict | None = None) -> pd.DataFrame:
    """Classify each ligand's 3-timepoint binarised trajectory (needs all of M0/M3/M27, so excludes
    Monocytes). transient_ON = 0-1-0, transient_OFF = 1-0-1 -> oscillating. Writes
    `data/oscillations_analysis.csv` (consumed by L2R/ (see L2R/01_L2R_vs_LIANA_pipeline_binarization.ipynb))."""
    if data is None:
        data = prepare_data()
    bd = data['binarized_data']
    def classify(v0, v3, v27):
        if any(pd.isna(x) for x in (v0, v3, v27)): return False, 'incomplete'
        v0, v3, v27 = int(v0), int(v3), int(v27); trip = f'{v0}-{v3}-{v27}'
        if v0 == v27 and v3 != v0:
            return True, ('transient_ON (0-1-0)' if v0 == 0 else 'transient_OFF (1-0-1)')
        if v0 == v3 == v27: return False, f'constant ({trip})'
        return False, f'monotone/other ({trip})'
    rows = []
    for ct, ligs in data['ligands'].items():
        tps = bd.get(ct, {})
        if not all(tp in tps for tp in TIMEPOINTS):
            continue
        for g in ligs:
            v0, v3, v27 = (tps['M0'].get(g, np.nan), tps['M3'].get(g, np.nan), tps['M27'].get(g, np.nan))
            osc, pat = classify(v0, v3, v27)
            rows.append(dict(celltype=ct, ligand=g, node=f'L_{ct}_{g}',
                             value_TP0=v0, value_TP3=v3, value_TP27=v27, oscillates=osc, pattern=pat))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(DATA_DIR, 'oscillations_analysis.csv'), index=False)
    return df


# ===========================================================================
# 1. Inference: coupled influence graph (cross-cell L->R + complete-graph R->L) + solve
# ===========================================================================
def build_influence_graph(data: dict):
    """Signed candidate edges of the coupled model, the single committed method:
    INTERCELLULAR L->R from the LIANA consensus DB (all cell-type pairs) + INTRACELLULAR
    complete-graph R->L (every receptor -> every ligand of the same cell, both signs)."""
    cts = modelled_cell_types(data); ligs, recs = data['ligands'], data['receptors']
    pairs = lr_pairs(data)
    lig_by, rec_by = {}, {}
    for ct in cts:
        for g in ligs[ct]: lig_by.setdefault(g, []).append(ct)
        for g in recs[ct]: rec_by.setdefault(g, []).append(ct)
    edges = []
    for lg, rg in pairs:                                    # cross-cell L->R (the coupling)
        for ctA in lig_by.get(lg, []):
            for ctB in rec_by.get(rg, []):
                edges.append((f'L_{ctA}_{lg}', f'R_{ctB}_{rg}', dict(sign=1)))
    for ct in cts:                                          # complete-graph R->L (both signs)
        L = [f'L_{ct}_{g}' for g in ligs[ct]]
        for r in [f'R_{ct}_{g}' for g in recs[ct]]:
            for l in L: edges += [(r, l, dict(sign=1)), (r, l, dict(sign=-1))]
    return edges


# ---------------------------------------------------------------------------
# NOTE: this is the FIRST inference, not the one that gives the ensemble of 11,520 networks.
#
# `infer()` allows nodes to be skipped and calls `maximize_nodes()`: it explains as many nodes as
# the observations permit (221 of 239) and returns ONE network (131 edges: 117 R->L, 14 L->R). The
# enumeration below then lists solutions of that same optimum, so the "100 solutions" are all the
# same network. It tells us which nodes can be explained, not which edges the data require.
#
# The 11,520 subset-minimal networks come from `minimality.infer_ensemble()`. What changes there:
#   * the R->L candidates are restricted to the 117 R->L edges of the network returned here (the L->R
#     candidates stay open), because a subset-minimal enumeration on the full problem (6,766
#     candidates) returns nothing;
#   * `maximize_nodes()` is run again on that smaller problem (113 of 119 nodes explainable) and the
#     unexplained nodes are removed, so that node skipping can be switched off;
#   * `influence_graphs(solutions="subset-minimal")` then enumerates every graph from which no edge
#     can be removed.
# The ensemble is therefore minimal only within that restricted R->L space; the core / variable
# status of an R->L edge is relative to the 117 edges chosen here.
# ---------------------------------------------------------------------------
def infer(force: bool = False) -> dict:
    """Solve the coupled BoNesis problem (mc5 constraints), enumerate the ensemble, and return
    (and cache) the aggregated signed influence graph, a representative Boolean network, the set of
    explainable nodes and n_solutions. Heavy (grounding + solve ~2-3 min)."""
    if os.path.exists(_INF_CACHE) and not force:
        return pickle.load(open(_INF_CACHE, 'rb'))
    import bonesis
    from collections import Counter
    data = prepare_data()
    obs = build_observations(data)
    cts = modelled_cell_types(data); ligs, recs = data['ligands'], data['receptors']
    meta = node_meta(data)

    edges = build_influence_graph(data)
    obs_global = {tp: {n: v for n, v in obs[tp].items() if meta.get(n, (None, None))[1] in cts} for tp in obs}
    obs_global = {tp: d for tp, d in obs_global.items() if d}
    ALL_L = [f'L_{ct}_{g}' for ct in cts for g in ligs[ct]]
    ALL_R = [f'R_{ct}_{g}' for ct in cts for g in recs[ct]]

    e = sorted(edges, key=lambda t: (t[0], t[1], t[2].get('sign', 0)))
    dom = bonesis.InfluenceGraph(e, maxclause=MAXCLAUSE, exact=False,
                                 allow_skipping_nodes=True, canonic=True)
    bo = bonesis.BoNesis(dom, obs_global)
    domain = set(bo.domain)
    L_d = [n for n in ALL_L if n in domain]; R_d = [n for n in ALL_R if n in domain]
    tps = [tp for tp in TIMEPOINTS if tp in obs_global]
    xs = {tp: ~bo.obs(tp) for tp in tps}
    prev = None
    for tp in tps:                                          # reachability chain
        if prev is not None: prev >= xs[tp]
        prev = xs[tp]
    for tp in tps:                                          # fast L->R: ligand-locked fixed points
        with bo.mutant(xs[tp][L_d]): bo.fixed(xs[tp])
    for i in range(1, len(tps)):                            # slow R->L: receptors frozen at previous tp
        with bo.mutant(xs[tps[i-1]][R_d]): bo.fixed(xs[tps[i]][L_d])

    sat = bool(bo.is_satisfiable())
    bo.maximize_nodes()
    explainable = sorted(next(iter(bonesis.NodesView(bo))))
    funcs, igs = [], []
    for ig, bn in bo.influence_graphs(extra="boolean-network", limit=ENUM_CAP):
        funcs.append({str(k): str(v) for k, v in dict(bn).items()})
        igs.append([(u.replace('-', '_'), v.replace('-', '_'), d) for (u, v, d) in ig.edges(data=True)])
    agg = Counter((u, v, d.get('sign', 0)) for ig in igs for (u, v, d) in ig)

    out = dict(sat=sat, n_solutions=len(igs), example_funcs=(funcs[0] if funcs else {}),
               all_funcs=funcs,  # every enumerated function-realisation (astrologics ensemble input)
               agg_ig=dict(agg), explainable=explainable, edges=e, obs=obs_global,
               cell_types=list(cts), node_meta=meta, domain=len(domain))
    pickle.dump(out, open(_INF_CACHE, 'wb'))
    # also persist the compatibility artifacts the validation notebooks consume
    _write_compat_artifacts(out, data)
    return out


def _write_compat_artifacts(inf: dict, data: dict):
    """Write bonesis_results_all.pkl + influence_graph.pkl in the shape the validation helpers expect."""
    cts = inf['cell_types']; ligs, recs = data['ligands'], data['receptors']
    san = lambda n: n.replace('-', '_')
    ig_nodes = {}
    for ct in cts:
        for g in recs[ct]: ig_nodes[san(f'R_{ct}_{g}')] = dict(cell_type=ct, gene=g, kind='R', raw_id=f'R_{ct}_{g}')
        for g in ligs[ct]: ig_nodes[san(f'L_{ct}_{g}')] = dict(cell_type=ct, gene=g, kind='L', raw_id=f'L_{ct}_{g}')
    influence_graph = dict(n_solutions=inf['n_solutions'], cell_types=list(cts),
                           cell_colors={ct: CELL_COLORS[ct] for ct in cts}, nodes=ig_nodes,
                           agg_edges=[(u, v, s, c) for (u, v, s), c in inf['agg_ig'].items()])
    pickle.dump(influence_graph, open(os.path.join(DATA_DIR, 'influence_graph.pkl'), 'wb'))
    gr = dict(agg_ig=inf['agg_ig'], func_variants={}, example_funcs=inf['example_funcs'],
              explainable=inf['explainable'], n_solutions=inf['n_solutions'], edges=inf['edges'])
    # One committed method only (complete-graph R->L + LIANA L->R); no strategy dimension.
    pickle.dump({'global_results': gr}, open(os.path.join(DATA_DIR, 'bonesis_results_all.pkl'), 'wb'))


def functions_table(inf: dict) -> pd.DataFrame:
    CONST = {'0', '1', 'True', 'False', 'TRUE', 'FALSE'}
    cts = inf['cell_types']
    def split(n):
        rest = n[2:]
        for ct in cts:
            if rest.startswith(ct + '_'): return ct, rest[len(ct) + 1:]
        return '?', rest
    rows = []
    for node, fn in inf['example_funcs'].items():
        cell, gene = split(node)
        rows.append(dict(cell_type=cell, layer='receptor (L->R)' if node.startswith('R_') else 'ligand (R->L)',
                         gene=gene, node=node, function=str(fn), is_constant=str(fn).strip() in CONST))
    return pd.DataFrame(rows).sort_values(['cell_type', 'layer', 'gene']).reset_index(drop=True)


# ===========================================================================
# Cytoscape export of the stacked influence graph (thin wrapper, code in scripts/viz.py)
# ===========================================================================
def export_cytoscape(out_path: str, ens=None, **kw):
    """Signed XGMML of the stacked influence graph of the whole subset-minimal ensemble, in the
    encoding of Figure 5 (`make_figs/make_fig5.py`): same nodes, layout, colours and frequency-scaled
    edges. `ens` defaults to `minimality.infer_ensemble()` (cached). Returns (path, n_nodes, n_edges)."""
    import minimality as M, viz
    c = M.classify(ens or M.infer_ensemble(verbose=False))
    return viz.export_cytoscape(c["agg"], c["N"], out_path, **kw)


# ===========================================================================
# 2. Simulation: MaBoSS
# ===========================================================================
def to_maboss(inf: dict):
    """Convert the representative inferred Boolean network to a MaBoSS simulation (via bioLQM)."""
    import tempfile, biolqm
    ef = inf['example_funcs']
    p = os.path.join(tempfile.mkdtemp(), 'cadot.bnet')
    with open(p, 'w') as f:
        for n, fn in ef.items():
            s = str(fn).strip(); s = {'True': '1', 'False': '0', 'TRUE': '1', 'FALSE': '0'}.get(s, s)
            f.write(f'{n}, {s}\n')
    sim = biolqm.to_maboss(biolqm.load(p))
    sim.update_parameters(max_time=50, time_tick=0.5, sample_count=2000)
    return sim


def steady_state(sim) -> dict:
    return sim.run().get_last_nodes_probtraj().iloc[0].to_dict()


def knockout(sim, gene: str, inf: dict):
    """Force every node of `gene` OFF; return (targets, DataFrame of shifted node probabilities)."""
    targets = [n for n in inf['example_funcs'] if n.endswith('_' + gene.replace('-', '_'))]
    wt = steady_state(sim); m = sim.copy()
    for n in targets: m.mutate(n, 'OFF')
    ko = steady_state(m)
    rows = [dict(node=n, wt=round(wt.get(n, 0), 3), ko=round(ko.get(n, 0), 3), delta=round(ko.get(n, 0) - wt.get(n, 0), 3))
            for n in set(wt) | set(ko) if abs(wt.get(n, 0) - ko.get(n, 0)) > 1e-3]
    df = pd.DataFrame(rows).sort_values('delta', key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    return targets, df
