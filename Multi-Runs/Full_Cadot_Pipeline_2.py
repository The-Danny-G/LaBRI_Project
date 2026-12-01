import json, time, bonesis, liana as li
import pandas as pd
from collections import Counter
from pathlib import Path

def find_project_root(marker="README.md"):
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / marker).exists():
            return p
    raise FileNotFoundError(f"No {marker} found above {here}")

ROOT = find_project_root()

CELL_TYPES = ['CLL_B', 'Monocytes', 'T_CD4', 'T_CD8', 'NK']
TPS = ['M0', 'M3', 'M27']
san = lambda n: n.replace('-', '_') # BoNesis sanitises '-' in node names (HLA-A -> HLA_A)
has = lambda n, ct: n[2:].startswith(ct + '_')

obs = {tp: {san(n): v for n, v in d.items()} for tp, d in json.load(open(ROOT/'data/observations.json')).items()}
nodes = sorted(san(n) for n in json.load(open(ROOT/'data/nodes.json')))                           # all expressed L/R nodes, observed or not
cts = [ct for ct in CELL_TYPES if all(any(has(n, ct) for n in obs[tp]) for tp in TPS)]       # cell types observed at all 3 timepoints, removes Monocytes which have observations only at M0 and M3
nodes = [n for n in nodes if any(has(n, ct) for ct in cts)]
obs = {tp: {n: v for n, v in d.items() if any(has(n, ct) for ct in cts)} for tp, d in obs.items()}
print(cts, len(nodes), 'nodes,', sum(len(d) for d in obs.values()), 'observations')

# L->R source: any table with 'ligand' and 'receptor' columns (complexes joined by '_')
#res = pd.read_csv('data/new_resource.csv')                    # instead of li.rs.select_resource('consensus')

res = pd.read_csv(ROOT/"Results/Consensuses/New_Consensus.csv")

pairs = {(san(l), san(r)) for _, x in res.iterrows() for l in x.ligand.split('_') for r in x.receptor.split('_')}

cell = {n: next(ct for ct in cts if has(n, ct)) for n in nodes}
gene = {n: n[3 + len(cell[n]):] for n in nodes}
L = [n for ct in cts for n in nodes if n[0] == 'L' and cell[n] == ct] # ordered by cell type, then gene
R = [n for ct in cts for n in nodes if n[0] == 'R' and cell[n] == ct]

l2r = [(l, r, dict(sign=1)) for l in L for r in R if (gene[l], gene[r]) in pairs]                      # intercellular, all cell-type pairs
r2l = [(r, l, dict(sign=s)) for r in R for l in L if cell[r] == cell[l] for s in (1, -1)]             # intracellular, complete graph, both signs
edges = sorted(l2r + r2l, key=lambda e: (e[0], e[1], e[2]['sign']))
print(len(l2r), 'L->R +', len(r2l), 'R->L =', len(edges), 'candidate edges')

dom = bonesis.InfluenceGraph(edges, maxclause=5, exact=False, allow_skipping_nodes=True, canonic=True)
bo = bonesis.BoNesis(dom, obs)
Ld = [n for n in L if n in bo.domain]; Rd = [n for n in R if n in bo.domain]                          # keep this order: it decides which optimal solution is returned

xs = {tp: ~bo.obs(tp) for tp in TPS}
for a, b in zip(TPS, TPS[1:]): xs[a] >= xs[b] # reachability chain
for tp in TPS:                                                                                         # fast L->R: ligand-locked fixed points
    with bo.mutant(xs[tp][Ld]): bo.fixed(xs[tp])
for a, b in zip(TPS, TPS[1:]): # slow R->L: receptors frozen at previous tp
    with bo.mutant(xs[a][Rd]): bo.fixed(xs[b][Ld])

assert bo.is_satisfiable()
bo.maximize_nodes()
explainable = sorted(next(iter(bonesis.NodesView(bo))))
ig, bn = next(iter(bo.influence_graphs(extra='boolean-network', limit=1)))
rules = {str(k): str(v) for k, v in dict(bn).items()}
solution = [(u, v, d['sign']) for u, v, d in ig.edges(data=True)]

S = set(explainable)
print(f'{len(explainable)} of {len(bo.domain)} nodes explainable; influence graph: {len(solution)} edges')
print('not explainable:', sorted(set(bo.domain) - S))
pd.Series(rules, name='rule').loc[explainable].to_frame()


ex = dict(nodes=explainable, rules=rules, edges=solution, l2r_candidates=[(u, v) for u, v, _ in l2r])
cts = [ct for ct in CELL_TYPES if any(n[2:].startswith(ct + '_') for n in ex['nodes'])]                 # the modelled cell types
obs = {tp: {n.replace('-', '_'): v for n, v in d.items() if any(n[2:].startswith(ct + '_') for ct in cts)}
       for tp, d in json.load(open(ROOT/'data/observations.json')).items()}
print({tp: len(d) for tp, d in obs.items()}, 'observed nodes')

r2l = [(u, v, dict(sign=s)) for u, v, s in ex['edges'] if u[0] == 'R']                    # intracellular: only the R->L edges of the first solution
l2r = [(u, v, dict(sign=1)) for u, v in ex['l2r_candidates']]                             # intercellular: all L->R candidates stay open
edges = sorted(r2l + l2r, key=lambda e: (e[0], e[1], e[2]['sign']))
print(len(r2l), 'R->L +', len(l2r), 'L->R candidate edges')

def problem(edges, skip):
    bo = bonesis.BoNesis(bonesis.InfluenceGraph(edges, maxclause=5, exact=False, allow_skipping_nodes=skip, canonic=True), obs)
    Ld = [n for n in bo.domain if n[0] == 'L']; Rd = [n for n in bo.domain if n[0] == 'R']
    xs = {tp: ~bo.obs(tp) for tp in TPS}
    for a, b in zip(TPS, TPS[1:]): xs[a] >= xs[b]                                                      # reachability chain
    for tp in TPS:                                                                                     # fast L->R: ligand-locked fixed points
        with bo.mutant(xs[tp][Ld]): bo.fixed(xs[tp])
    for a, b in zip(TPS, TPS[1:]):                                                                     # slow R->L: receptors frozen at previous tp
        with bo.mutant(xs[a][Rd]): bo.fixed(xs[b][Ld])
    return bo

# stage 1: which nodes can still be explained on this restricted graph? the others are removed
t = time.time(); bo = problem(edges, True); assert bo.is_satisfiable(); bo.maximize_nodes()
keep = set(next(iter(bonesis.NodesView(bo)))); domain = sorted(bo.domain)
all_edges = edges
edges = [e for e in edges if e[0] in keep and e[1] in keep]; t_stage1 = time.time() - t
print(len(keep), 'of', len(bo.domain), 'nodes explainable;', len(edges), 'edges left')

# stage 2: the inference with allow_skipping_nodes=False, all subset-minimal influence graphs
t = time.time(); bo = problem(edges, False); assert bo.is_satisfiable()
igs, bns, cfgs = [], [], []
for ig, bn, cfg in bo.influence_graphs(solutions='subset-minimal', extra=('boolean-network', 'configurations')):
    igs.append([(u, v, d['sign']) for u, v, d in ig.edges(data=True)])
    bns.append({str(k): str(v) for k, v in dict(bn).items()})
    cfgs.append({tp: dict(sorted(cfg[tp].items())) for tp in TPS})                                     # the configuration BoNesis chose with this model
t_stage2 = time.time() - t
print(len(igs), 'subset-minimal influence graphs')

N = len(igs)
stacked = Counter(e for ig in igs for e in ig)                                                         # edge -> number of graphs containing it
stacked_df = pd.DataFrame([(u, v, '+' if s > 0 else '-', n / N) for (u, v, s), n in stacked.items()],
                         columns=['source', 'target', 'sign', 'fraction']).sort_values(['fraction', 'source'], ascending=[False, True]).reset_index(drop=True)

print('about to save lol')

import os, pickle
os.makedirs(ROOT/'Results/final_ensembles', exist_ok=True)
pickle.dump(dict(igs=[[(u, v, dict(sign=s, label='+' if s > 0 else '-')) for u, v, s in ig] for ig in igs], funcs=bns, configurations=cfgs,   # all models: influence graph, Boolean rules, chosen configuration, same order
                 edges=edges, all_edges=all_edges, pinned={(u, v, d['sign']) for u, v, d in all_edges if u[0] == 'R'},
                 explainable=sorted(keep), dropped=sorted(set(domain) - keep), domain=domain, complete=True,
                 t_stage1=t_stage1, t_stage2=t_stage2),
            open(ROOT/'Results/final_ensembles/new_ensemble_2.pkl', 'wb'))

pickle.dump(dict(igs=[[(u, v, dict(sign=s, label='+' if s > 0 else '-')) for u, v, s in ig] for ig in igs], funcs=bns, configurations=cfgs,   # all models: influence graph, Boolean rules, chosen configuration, same order
                 edges=edges, all_edges=all_edges, pinned={(u, v, d['sign']) for u, v, d in all_edges if u[0] == 'R'},
                 explainable=sorted(keep), dropped=sorted(set(domain) - keep), domain=domain, complete=True,
                 t_stage1=t_stage1, t_stage2=t_stage2),
            open(ROOT/'data/Networks/new_ensemble_2.pkl', 'wb'))

print('saved!')