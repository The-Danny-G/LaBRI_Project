import pandas as pd
import pickle
import numpy as np
import re
import sys
import liana as li
from pathlib import Path
import matplotlib.pyplot as plt

def find_project_root(marker="README.md"):
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / marker).exists():
            return p
    raise FileNotFoundError(f"No {marker} found above {here}")

ROOT = find_project_root()

sys.path.append(str(ROOT / "functions"))
from pipeline_functions import *
import minimality as M, viz

####################

# NETWORK PLOTTERS

####################

# Original plotter based off Victoria's
def LRplotter(filename):

    # Saving the thing we want as 'ensemble'
    with open(ROOT/f'data/Networks/{filename}.pkl', 'rb') as f:
        holder = pickle.load(f)

    with open(ROOT/'data/ensemble.pkl', 'wb') as f:
        pickle.dump(holder, f)    

    # Loading plotting data
    ens = M.infer_ensemble(verbose=False)  
    inf = M.committed()    

    # Getting features
    N  = len(ens["igs"])
    c = M.classify(ens, inf)

    # Plotting
    fig, ax = plt.subplots(1, 1, figsize=(11, 9))

    sub = {e: cnt for e, cnt in c["agg"].items() if e[0].startswith("L_")}
    core_n = sum(1 for e, cnt in sub.items() if cnt == N)
    viz.draw_stacked(sub, N, ax=ax, ncol=5, font=6.5, points_per_unit=56, legend=True,
                    title=f"L->R layer only: {len(sub)} edges, {core_n} core")

    plt.show()

# Updated plotter to show true graph vs another
def LRplotter_2(filename, true_filename):

    def load_sub(name):
        with open(ROOT/f'data/Networks/{name}.pkl', 'rb') as f:
            holder = pickle.load(f)
        with open(ROOT/'data/ensemble.pkl', 'wb') as f:
            pickle.dump(holder, f)

        ens = M.infer_ensemble(verbose=False)
        inf = M.committed()
        n = len(ens["igs"])
        c = M.classify(ens, inf)
        sub = {e: cnt for e, cnt in c["agg"].items() if e[0].startswith("L_")}
        return sub, n

    sub, N = load_sub(filename)              # liana ensemble, N = its size
    true_sub, N_true = load_sub(true_filename)

    print(f"liana: {len(sub)} edges, N={N} | true: {len(true_sub)} edges, N={N_true}")

    fig, ax = plt.subplots(1, 1, figsize=(11, 9))
    viz.draw_stacked_vs_true(sub, true_sub, N, ax=ax, ncol=5, font=6.5, points_per_unit=56,
                             title=f"L->R layer: {len(sub)} ensemble edges vs {len(true_sub)} true edges")
    plt.show()


#####################

# Comparison Plotters

#####################

def ranked_plotter2(ax, model, metric, tolerance, title, color, stage1, stage2, key_edges, nonkey_edges, dotsize=3, ticklabels = True, printinfo= False, punishNA = True, ascending=True):

    # Loading in the holder rank stuff first of all
    holder = pd.read_csv(ROOT/f"Results/met{stage1}_met{stage2}_mod_{model}/final_results_{metric}.csv")

    # Only to what we've looked at so far
    holder = holder.dropna(how='all')

    # Only keep columns with a set proportion of non-NA data
    holder = holder.loc[:,[x < tolerance for x in holder.isna().mean()]]

    # Option 1: Set NAs to whatever the worst value is
    if punishNA:

        if ascending:
             worstval = holder.max().max()
        else:
             worstval = holder.min().min()

        holder = holder.fillna(worstval)  
       

    medians = holder.median()  # skips NaN per column
    order = np.argsort(medians.values)
    if not ascending:
        order = order[::-1]
    
    sorted_holder = holder.iloc[:,order]
    numeric = sorted_holder.select_dtypes(include="number")
    cols = numeric.columns

    if not punishNA:

        # Option 2: Remove NAs and treat remaining data as is
        numeric = [pd.to_numeric(numeric[col], errors="coerce").dropna() for col in numeric.columns]

    # Plotting
    bp = ax.boxplot(numeric,  patch_artist=True,  tick_labels=cols, flierprops=dict(markersize=dotsize))
    for flier in bp['fliers']:
        flier.set_alpha(0.2)
    for box in bp['boxes']:
        box.set_facecolor(color)

    # Labelling core edges and other edges
    key_colors = {x: 'red' for x in key_edges}
    key_colors.update({y: 'orange' for y in nonkey_edges})
    for pos, col in enumerate(cols, start=1):
            if col in key_colors:
                    ax.axvspan(
                    pos - 0.4, pos + 0.4,
                    color=key_colors[col],
                    alpha=0.2,   # transparency of the band
                    zorder=0,    # keeps the band behind the boxes
                    )

    ax.set_ylabel(metric)
    ax.set_xlabel("Edge")
    ax.set_xticks([])
    ax.set_title(title)

    if ticklabels:
        ax.set_xticks(range(1, len(cols) + 1))
        ax.set_xticklabels(cols, rotation=90)

    liana_nodes = cols

    all_percent = len([x for x in nonkey_edges + key_edges if x in liana_nodes])/len(nonkey_edges + key_edges)
    key_percent = len([x for x in key_edges if x in liana_nodes])/len(key_edges)
    nonkey_percent = len([x for x in nonkey_edges if x in liana_nodes])/len(nonkey_edges)

    if printinfo:
        print(f'LIANA found {round(all_percent*100, ndigits=1)} percent of true edges at least once')
        print(f'LIANA found {round(key_percent*100, ndigits=1)} percent of core edges at least once')
        print(f'LIANA found {round(nonkey_percent*100, ndigits=1)} percent of other edges at least once')


###########

# Analysis Functions

###########

def edge_getter(model, stage1, stage2, metric, tolerance, punishNA = True, ascending=True, keepMedians = False):

    # Loading in the holder rank stuff first of all
    holder = pd.read_csv(ROOT/f"Results/met{stage1}_met{stage2}_mod_{model}/final_results_{metric}.csv")

    # Only to what we've looked at so far
    holder = holder.dropna(how='all')

    # Only keep columns with a set proportion of non-NA data
    holder = holder.loc[:,[x < tolerance for x in holder.isna().mean()]]

    # Option 1: Set NAs to whatever the worst value is
    if punishNA:

        if ascending:
             worstval = holder.max().max()
        else:
             worstval = holder.min().min()

        holder = holder.fillna(worstval)  
       

    medians = holder.median()  # skips NaN per column
    order = np.argsort(medians.values)
    if not ascending:
        order = order[::-1]
    
    sorted_holder = holder.iloc[:,order]
    numeric = sorted_holder.select_dtypes(include="number")
    cols = numeric.columns

    if keepMedians:

        return(np.sort(medians.values), cols.tolist())

    else:

        return(cols.tolist())


def consensus_getter(model, stage1, stage2, metric, tolerance, ascending, punishNA = False):

    test = edge_getter(model, stage1, stage2, metric, tolerance= tolerance, punishNA= punishNA, ascending= ascending)
    rows = [s.split(" & ") for s in test]
    df = pd.DataFrame(rows, columns=["col1", "col2", "col3", "col4"])
    new_df = df.iloc[:,2:4]
    new_df.columns = ["ligand", "receptor"]
    new_df = new_df.drop_duplicates()
    return(new_df)