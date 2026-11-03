"""Two-stage inference of the subset-minimal ensemble, and the core/variable classification.

`cadot_ccc.infer()` solves the coupled problem with `allow_skipping_nodes=True` +
`maximize_nodes()` and returns ONE network. That regime answers "is there a wiring that
explains as many nodes as possible?"; it cannot answer "which parts of that wiring does the
data force?", because it never enumerates the alternatives, and the 100 solutions it reports
are all the same network.

Switching on `solutions="subset-minimal"` directly does not work, for two independent reasons:

  * minimality and coverage are opposing objectives - with node-skipping enabled the empty
    graph is subset-minimal, so a bare enumeration returns it;
  * the candidate space is too large - restricted to the maximize-selected nodes it still
    holds 5,374 edges, with a median of 36 candidate regulators per ligand, which puts a
    lower bound near 1e231 on the number of minimal graphs. Nothing comes back in ten minutes.

`infer_ensemble()` is the run that works. The intracellular R->L layer is RESTRICTED to the 117
edges of the maximize solution while all 170 LIANA L->R candidates stay open (287 candidates
instead of 6,766). Then:

  stage 1  `maximize_nodes()` on the restricted problem -> which nodes are explainable at all;
           the rest are removed so that `allow_skipping_nodes=False` becomes satisfiable,
           which is what makes minimality meaningful;
  stage 2  `influence_graphs(solutions="subset-minimal")` over what is left -> a COMPLETE
           enumeration, in about a minute and a half.

Nothing is relaxed: the reachability chain, the ligand-locked fast fixed points and the
receptor-frozen slow step are all kept, and the rules of both layers are re-inferred. The
the restriction only bounds where edges may be drawn.

Scope of the result: the L->R core/variable split is unconditional, since all 170 candidates
were open. The R->L split is conditional on the restricted R->L candidate set - "core given that scaffold",
not a claim about the data. The mirror experiment (pin L->R, reopen R->L) is intractable.
"""
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

def find_project_root(marker="README.md"):
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / marker).exists():
            return p
    raise FileNotFoundError(f"No {marker} found above {here}")

ROOT = find_project_root()

#HERE = os.path.dirname(os.path.abspath(__file__))          # cadotapplication/scripts
#MINIM = os.path.dirname(HERE)                              # cadotapplication
#APP = MINIM
#for _p in (APP, HERE):
#    if _p not in sys.path:
#        sys.path.insert(0, _p)

import cadot_ccc as ccc

#DATA = os.path.join(MINIM, "data")
#OUTPUTS = os.path.join(MINIM, "outputs")
CACHE = ROOT/"data/ensemble.pkl"
#os.makedirs(DATA, exist_ok=True)
#os.makedirs(OUTPUTS, exist_ok=True)

TPS = ["M0", "M3", "M27"]


# ---------------------------------------------------------------------------
def committed():
    """The 131-edge maximize_nodes network (cadot_ccc's cached solve)."""
    return ccc.load_inference()


def _problem(edges, skip, obs, meta, cts, tps):
    """The coupled BoNesis problem over `edges`; identical constraints to cadot_ccc.infer()."""
    import bonesis
    dom = bonesis.InfluenceGraph(edges, maxclause=ccc.MAXCLAUSE, exact=False,
                                 allow_skipping_nodes=skip, canonic=True)
    o = {tp: {n: v for n, v in d.items() if meta.get(n, (None, None))[1] in cts}
         for tp, d in obs.items()}
    o = {tp: d for tp, d in o.items() if d}
    bo = bonesis.BoNesis(dom, o)
    dm = set(bo.domain)
    L_d = [n for n in dm if n.startswith("L_")]
    R_d = [n for n in dm if n.startswith("R_")]
    xs = {tp: ~bo.obs(tp) for tp in tps}
    prev = None
    for tp in tps:                                        # reachability chain
        if prev is not None:
            prev >= xs[tp]
        prev = xs[tp]
    for tp in tps:                                        # fast L->R
        with bo.mutant(xs[tp][L_d]):
            bo.fixed(xs[tp])
    for i in range(1, len(tps)):                          # slow R->L
        with bo.mutant(xs[tps[i - 1]][R_d]):
            bo.fixed(xs[tps[i]][L_d])
    return bo, dm


def infer_ensemble(force=False, limit=None, verbose=True, extra_obs=None, cache_name=None):
    """Run the two-stage inference and return the ensemble. Cached to data/ensemble.pkl.

    Returns a dict with
        igs         list of influence graphs, each a list of (u, v, {'sign': s})
        funcs       list of witnessing Boolean networks, one per graph, {node: rule string}
        edges       the phase-2 candidate set
        r2l_candidates  the R->L candidate edges taken from the maximize solution
        explainable the nodes stage 1 keeps, dropped the ones it cannot explain
        complete    True when the enumeration ran to exhaustion (no limit hit)

    `extra_obs` adds hypothetical measurements, as {node: {timepoint: 0/1}}, on top of the real
    observations - the "what would it cost to measure this node?" experiment. It changes the
    answer, so it always writes to its own cache file (`cache_name` or a name derived from the
    nodes involved), never to the canonical one.
    """
    cache = CACHE
    if extra_obs:
        tag = cache_name or "+".join(sorted(extra_obs))
        cache = os.path.join(DATA, f"ensemble_extra_{tag}.pkl")
    if not force and os.path.exists(cache):
        out = pickle.load(open(cache, "rb"))
        if "pinned" in out:                       # caches written before the key was renamed
            out["r2l_candidates"] = out.pop("pinned")
        if verbose:
            print(f"loaded cached ensemble: {len(out['igs'])} subset-minimal graphs "
                  f"({'complete' if out.get('complete') else 'CAPPED'})")
        return out

    import bonesis
    inf = committed()
    data = ccc.prepare_data()
    obs = {tp: {ccc.canon(n): v for n, v in d.items()}
           for tp, d in ccc.build_observations(data).items()}
    for node, per_tp in (extra_obs or {}).items():
        for tp, val in per_tp.items():
            obs.setdefault(tp, {})[ccc.canon(node)] = int(val)
    if extra_obs and verbose:
        print(f"hypothetical observations added: "
              f"{ {n: [per.get(tp) for tp in ccc.TIMEPOINTS] for n, per in extra_obs.items()} }")
    cts = ccc.modelled_cell_types(data)
    meta = {ccc.canon(n): m for n, m in ccc.node_meta(data).items()}
    ligs, recs = data["ligands"], data["receptors"]
    tps = [tp for tp in ccc.TIMEPOINTS if tp in obs]

    # --- the candidate space: R->L restricted to the edges of the maximize solution, L->R fully open ---
    r2l_cand = [(u, v, dict(sign=s)) for (u, v, s) in inf["agg_ig"] if u.startswith("R_")]
    pairs = ccc.lr_pairs(data)
    lig_by, rec_by = defaultdict(list), defaultdict(list)
    for ct in cts:
        for g in ligs[ct]:
            lig_by[g].append(ct)
        for g in recs[ct]:
            rec_by[g].append(ct)
    l2r_open = sorted({(ccc.canon(f"L_{a}_{lg}"), ccc.canon(f"R_{b}_{rg}"), 1)
                       for lg, rg in pairs
                       for a in lig_by.get(lg, []) for b in rec_by.get(rg, [])})
    l2r_open = [(u, v, dict(sign=s)) for u, v, s in l2r_open]
    EDGES = sorted(r2l_cand + l2r_open, key=lambda t: (t[0], t[1], t[2]["sign"]))
    R2L_CANDIDATES = {(u, v, d["sign"]) for u, v, d in r2l_cand}
    if verbose:
        print(f"candidates: {len(r2l_cand)} R->L (from the maximize solution) + {len(l2r_open)} open L->R "
              f"= {len(EDGES)}   (the coupled run used {len(inf['edges'])})")

    # --- stage 1: maximize_nodes on the restricted problem ---
    t = time.time()
    bo1, dm1 = _problem(EDGES, True, obs, meta, cts, tps)
    assert bool(bo1.is_satisfiable())
    bo1.maximize_nodes()
    explainable = set(next(iter(bonesis.NodesView(bo1))))
    t1 = time.time() - t
    dropped = sorted(dm1 - explainable)
    if verbose:
        print(f"stage 1: {len(explainable)}/{len(dm1)} nodes explainable in {t1:.1f}s")
        print(f"         dropped: {dropped}")

    # --- stage 2: complete subset-minimal enumeration over what is left ---
    EDGES2 = [(u, v, d) for u, v, d in EDGES if u in explainable and v in explainable]
    bo, dm = _problem(EDGES2, False, obs, meta, cts, tps)
    assert bool(bo.is_satisfiable())
    t = time.time()
    igs, funcs = [], []
    gen = bo.influence_graphs(solutions="subset-minimal", extra="boolean-network")
    for ig, bn in gen:
        igs.append([(u, v, dict(sign=d.get("sign", 0), label=d.get("label", "")))
                    for u, v, d in ig.edges(data=True)])
        funcs.append({str(k): str(v) for k, v in dict(bn).items()})
        if limit and len(igs) >= limit:
            break
    t2 = time.time() - t
    if verbose:
        print(f"stage 2: {len(igs)} subset-minimal graphs in {t2:.1f}s "
              f"({'complete' if not limit else 'capped at ' + str(limit)})")

    out = dict(igs=igs, funcs=funcs, edges=EDGES2, all_edges=EDGES, r2l_candidates=R2L_CANDIDATES,
               explainable=sorted(explainable), dropped=dropped, domain=sorted(dm1),
               complete=limit is None, t_stage1=t1, t_stage2=t2)
    pickle.dump(out, open(cache, "wb"))
    return out


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------
def classify(ens, inf=None):
    """core / variable / dropped, per edge, against the committed network.

    core     in every minimal graph          - the data force it
    variable in some but not all             - the data are indifferent between alternatives
    dropped  in a committed network but none - not required at all
    """
    inf = inf or committed()
    N = len(ens["igs"])
    agg = Counter()
    for ig in ens["igs"]:
        agg.update((u, v, d.get("sign", 0)) for u, v, d in ig)
    com = {(u, v, s) for (u, v, s) in inf["agg_ig"]}

    def k(e):
        c = agg.get(e, 0)
        return "core" if c == N else ("dropped" if c == 0 else "variable")

    return dict(agg=agg, N=N, committed=com, klass=k,
                universe=sorted(set(agg) | com))


def layer(e):
    return "L->R" if e[0].startswith("L_") else "R->L"


def summary_table(ens, inf=None):
    """The core/variable counts per layer, as a DataFrame."""
    import pandas as pd
    c = classify(ens, inf)
    rows = []
    for lay in ("L->R", "R->L"):
        ens_e = {e for e in c["agg"] if layer(e) == lay}
        core = {e for e in ens_e if c["agg"][e] == c["N"]}
        com_e = {e for e in c["committed"] if layer(e) == lay}
        rows.append(dict(layer=lay, committed=len(com_e), ensemble=len(ens_e),
                         core=len(core), variable=len(ens_e) - len(core),
                         dropped=len(com_e - ens_e)))
    return pd.DataFrame(rows)


def receptor_groups(ens, inf=None):
    """Per receptor, the interchangeable ligands of the L->R layer and WHY they are so.

    Two different mechanisms produce interchangeability, and they are worth keeping apart:

      unobserved receptor  the receptor is never measured, so its rule is unconstrained and
                           ANY candidate ligand satisfies it. The ligand columns need not
                           agree, and for the two widest groups they do not.
      identical ligands    the receptor IS measured, and the candidate ligands carry the
                           same binarised M0/M3/M27 column, so no rule over three time
                           points can tell them apart. This is the observation-twin case.
    """
    import pandas as pd
    inf = inf or committed()
    obs = inf["obs"]
    c = classify(ens, inf)
    col = lambda n: tuple(obs[tp].get(n) for tp in TPS)
    fmt = lambda t: "".join("." if x is None else str(int(x)) for x in t)

    by = defaultdict(list)
    for e in c["agg"]:
        if e[0].startswith("L_"):
            by[e[1]].append(e)
    rows = []
    for r, es in by.items():
        cols = {e[0]: col(e[0]) for e in es}
        rec_unobs = all(x is None for x in col(r))
        identical = len(set(cols.values())) == 1
        rows.append(dict(
            receptor=r, receptor_obs="unobserved" if rec_unobs else fmt(col(r)),
            n_alternatives=len(es),
            freq_each=round(c["agg"][es[0]] / c["N"], 3),
            mechanism=("receptor unobserved" if rec_unobs else
                       ("identical ligand columns" if identical else "mixed")),
            ligands=", ".join(f"{u.removeprefix('L_')}={fmt(cc)}"
                              for u, cc in sorted(cols.items()))))
    return (pd.DataFrame(rows).sort_values("n_alternatives", ascending=False)
            .reset_index(drop=True))
