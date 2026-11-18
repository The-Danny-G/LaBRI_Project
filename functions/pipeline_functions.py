### Functions for the Main Pipeline
import bonesis
import sys
import re
import pandas as pd
import pickle
import anndata as ad
import scipy.sparse as sp
from pathlib import Path

### 1) Importing BNs

def find_project_root(marker="README.md"):
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / marker).exists():
            return p
    raise FileNotFoundError(f"No {marker} found above {here}")

ROOT = find_project_root()

sys.path.append(str(ROOT / "functions"))
from pipeline_functions import *
from basic_functions import *
from GA import *
from optimised_functions import *

def to_boolean_format(regulations_dict):

    lines = []
    for gene, rule in regulations_dict.items():
        lines.append(f"{gene}, {rule}")
    return "\n".join(lines)

def get_nodes(regulations_dict):

    nodes = set(regulations_dict.keys())
    
    for rule in regulations_dict.values():
        gene_names = re.findall(r'[A-Za-z_][A-Za-z0-9_]*', rule)
        nodes.update(gene_names)
    
    return sorted(list(nodes))

def sif_to_dom(sif, exact = False):

    influences = [(parts[2], parts[0], dict(sign=int(parts[1]))) 
              for edge in sif 
              for parts in [edge.split()]]

    dom = bonesis.InfluenceGraph(influences, exact)

    return(dom)

### 2) Simulation

def simulate_model(rules, NODES, RECEPTORS, LIGANDS, INITIAL_LIGANDS, initial_ligands: Optional[Dict[str, int]] = None,
max_steps: int = 30) -> pd.DataFrame:
    """Simulate ANY Boolean model (a node->rule mapping) through the fast/slow PSS dynamics.

    Same alternation as :func:`simulate_pss_trajectory` (fast ``R = rules(L)``, slow
    ``L' = rules(R)``) but evaluating an arbitrary rule set — e.g. one inferred model, so you can check it reproduces the observation table. Accepts a dict or a DataFrame row.
    """
    rules = {n: str(rules[n]) for n in NODES}

    def ev(expr: str, state: Dict[str, int]) -> int:
        e = expr.strip()
        if e in ("1", "True", "true"):
            return 1
        if e in ("0", "False", "false", "None", ""):
            return 0
        py = e.replace("!", " not ").replace("&", " and ").replace("|", " or ")
        env = {n: 0 for n in NODES}
        env.update(state)
        return int(bool(eval(py, {}, env)))

    L = dict(initial_ligands if initial_ligands is not None else INITIAL_LIGANDS)
    rows, seen = [], []
    for _ in range(max_steps):
        R = {n: ev(rules[n], L) for n in RECEPTORS}
        key = tuple(R[n] for n in RECEPTORS) + tuple(L[n] for n in LIGANDS)
        if seen and seen[-1] == key:
            break
        seen.append(key)
        rows.append([R[n] for n in RECEPTORS] + [L[n] for n in LIGANDS])
        L = {n: ev(rules[n], R) for n in LIGANDS}
        index = [f"T{i + 1}" for i in range(len(rows))]
    return pd.DataFrame(rows, index=index, columns=NODES).astype("Int8")

def speedy_setup(BN, nodes0, exact = False):

    ################
    ### Loading Influence Graph
    ################

    # Load true network as a .bnet file
    truenet = bonesis.BooleanNetwork(BN)

    # Order nodes to be consistent
    nodes = np.sort(nodes0)

    # Counting number of networks
    N = len(nodes)

    ###############
    # Encoding true network
    ###############    

    truerule = {node: marktonot(rule) for node, rule in truenet.items()}

    # Reorder truerule dictionary to match the order of nodes
    truerule = {node: truerule[node] for node in nodes}

    rules_only = [rule for node, rule in truerule.items()]

    truerules, truevars = encodedrules(rules_only, nodes)


    return(truerules, truevars)

### 3) scBoolSeq

def extract_gene_name(column_name, cell_types):

    # Try to match each cell type in the column name
    for cell_type in cell_types:
        # Pattern: PREFIX_CELLTYPE_GENE
        # e.g., L_CLL_B_CALM1 where PREFIX=L, CELLTYPE=CLL_B, GENE=CALM1
        pattern = f'^[LR]_{re.escape(cell_type)}_(.+)$'
        match = re.match(pattern, column_name)
        if match:
            return match.group(1)  # Return the captured gene name
    
    # If no cell type matched, raise an error
    raise ValueError(f"Could not extract gene name from '{column_name}' with cell types {cell_types}")
 
 
def map_columns_by_gene(source_df, gene_df, cell_types, column_names=None):

    # Use all columns if not specified
    if column_names is None:
        column_names = source_df.columns.tolist()
    
    # Create new dataframe
    new_df = pd.DataFrame()
    
    # Track which genes were found/not found
    found_genes = []
    missing_genes = []
    
    for col in column_names:
        try:
            # Extract gene name using cell type list
            gene_name = extract_gene_name(col, cell_types)
            
            # Check if gene exists in gene_df
            if gene_name in gene_df.columns:
                # Add the gene column with the original source column name
                new_df[col] = gene_df[gene_name]
                found_genes.append((col, gene_name))
            else:
                # Silently skip genes not found in gene_df
                missing_genes.append((col, gene_name))
        except ValueError as e:
            print(f"Error processing column '{col}': {e}")
    
    # Print summary
    print(f"\nMapping Summary:")
    print(f"  Successful mappings: {len(found_genes)}")
    if missing_genes:
        print(f"  Ignored (not found in gene_df): {len(missing_genes)}")
    
    return new_df

### 4) Modification for CITESeq

def pivot_celltypes_longer2(df, celltypes, id_cols=None, keep_side=True, agg="mean"):

    cts = sorted(celltypes, key=len, reverse=True)  # longest first avoids prefix clashes

    value_cols = [c for c in df.columns if c.startswith(("L_", "R_"))]
    if id_cols is None:
        id_cols = [c for c in df.columns if c not in value_cols]

    def parse(col):
        side, rest = col.split("_", 1)
        for ct in cts:
            if rest.startswith(ct + "_"):
                return side, ct, rest[len(ct) + 1:]
        raise ValueError(f"No celltype matched for column: {col}")

    parsed = {c: parse(c) for c in value_cols}

    # Long format, tracking original row by position
    d = df[value_cols].reset_index(drop=True)
    d.index.name = "_row"
    long = d.reset_index().melt(id_vars="_row", var_name="col", value_name="value")
    long[["side", "celltype", "gene"]] = pd.DataFrame(
        long["col"].map(parsed).tolist(), index=long.index
    )

    # Genes back to columns
    keys = ["_row", "celltype"] + (["side"] if keep_side else [])
    out = (
        long.pivot_table(index=keys, columns="gene", values="value", aggfunc=agg)
            .reset_index()
    )
    out.columns.name = None

    # Reattach id columns
    if id_cols:
        ids = df[id_cols].reset_index(drop=True)
        ids["_row"] = range(len(ids))
        out = ids.merge(out, on="_row")

    return out.drop(columns="_row")

### 5) LIANA

def network_saver(new_edges, filename):

    # Loading
    with open(ROOT/'data/ensemble_0.pkl', 'rb') as f:
        BNlist = pickle.load(f)

    # Modifying edges
    full_edges = BNlist['igs']
    full_edges = new_edges
    BNlist['igs'] = full_edges

    # Saving as something else
    with open(ROOT/f'data/Networks/{filename}.pkl', 'wb') as f:
        pickle.dump(BNlist, f)



### 6) Comparisons

def split_complexes(df, genes, cols=("ligand_complex", "receptor_complex")):
    genes = set(genes)
    out = df.copy()

    for col in cols:
        def split_value(v):
            parts = str(v).split("_")
            if len(parts) > 1 and all(p in genes for p in parts):
                return parts
            return [v]

        out[col] = out[col].map(split_value)
        out = out.explode(col, ignore_index=True)

    return out


def split_node(node, cell_types):
    """'L_CLL_B_HLA_A' -> ('L', 'CLL_B', 'HLA_A'), using the known cell names."""
    kind, rest = node.split("_", 1)
    # Longest cell name first, so 'T_CD8' is matched before any shorter prefix like 'T'
    for cell in sorted(cell_types, key=len, reverse=True):
        if rest.startswith(cell + "_"):
            return kind, cell, rest[len(cell) + 1:]
    raise ValueError(f"No known cell type matches node '{node}'")

def rules_to_edges(rules, cell_types):
    rows = []
    for node, rule in rules.items():
        if not node.startswith("R_"):          # 2) only R_ nodes as targets
            continue
        # 1) pull node names out of the rule; '0', '1', '!', '&', '|', brackets etc. are ignored.
        #    Keep only L_ inputs.
        inputs = [t for t in re.findall(r"[A-Za-z0-9_.\-]+", str(rule)) if t.startswith("L_")]
        if not inputs:
            continue
        _, t_cell, r_gene = split_node(node, cell_types)   # 3) split cell from gene
        for inp in dict.fromkeys(inputs):                   # dedupe, keep order
            _, s_cell, l_gene = split_node(inp, cell_types)
            # 4) target = the R_ node's cell, source = the L_ input's cell
            rows.append({"source": s_cell, "target": t_cell,
                         "ligand_complex": l_gene, "receptor_complex": r_gene})
    return pd.DataFrame(rows, columns=["source", "target", "ligand_complex", "receptor_complex"])

def _flag(df, other, col_name, keys):
    """Copy of df with col_name = 1 if its (keys) row appears in other, else 0."""
    lookup = other[keys].drop_duplicates()   # dedupe so df's rows aren't multiplied
    merged = df.merge(lookup.assign(_hit=1), on=keys, how="left")
    merged[col_name] = merged.pop("_hit").fillna(0).astype(int)
    return merged

def compare_edges(edge_data, bn_edges, keys):
    """Returns (edge_data with 'is_in_BN', bn_edges with 'is_in_LIANA' and 'magnitude_rank')."""
    edge_flagged = _flag(edge_data, bn_edges, "is_in_BN", keys)

    # one magnitude_rank per edge (best = lowest, if an edge appears more than once)
    ranks = edge_data.groupby(keys, as_index=False)["magnitude_rank"].min()
    bn_flagged = bn_edges.merge(ranks, on=keys, how="left")   # NaN if not in LIANA
    bn_flagged["is_in_LIANA"] = bn_flagged["magnitude_rank"].notna().astype(int)
    return edge_flagged, bn_flagged

### 7) Automation

### 8) Final Comparisons

def key_edge_getter(model):

    with open(ROOT/f'data/{model}.pkl', 'rb') as f:
        BNlist = pickle.load(f)

    counts = {}
    fullcount = len(BNlist['funcs'])

    for i, func in enumerate(BNlist['funcs']):

        str_rules = rules_to_edges(BNlist['funcs'][i], ['CLL_B', 'NK', 'T_CD4', 'T_CD8']).iloc[:,:4].astype(str).agg(" & ".join, axis=1).tolist()

        for j, rule in enumerate(str_rules):

            # See if it exists. If so, add it
            if rule in counts:

                counts[rule] += 1

            # If not, add it on
            else:

                counts[rule] = 0

    key_edges = []
    nonkey_edges = []

    for edge in counts:

        if counts[edge] == fullcount-1:

            key_edges.append(edge)

        else:

            nonkey_edges.append(edge)

    return(key_edges, nonkey_edges)