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
parser.add_argument('-run', '--run', 
                    type=int)
parser.add_argument('-sg1', '--stage1_method', 
                    type=int)
parser.add_argument('-sg2', '--stage2_method', 
                    type=int)
parser.add_argument('-mod', "--model",
                    type = str)



args = parser.parse_args()
run = args.run
stage2 = args.stage2_method
stage1 = args.stage1_method
model = args.model

def main(run):

    if run == 1:

        # Make empty dataframe with some common columns
        res = pd.read_csv(ROOT/"data/Misc/final_results_old.csv")
        res[:] = np.nan

        out_dir = ROOT / f"Results/met{stage1}_met{stage2}_mod_{model}"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Save per metric
        metrics = ["magnitude_rank", "lr_means", "expr_prod", "expr_prod", "lrscore", "lr_gmeans", "inter_score", "lr_probs", "cellphone_pvals",
                    "scaled_weight", "lr_logfc", "spec_weight", "specificity_rank", "gmean_pvals", "cellchat_pvals"]

        for metric in metrics:
            res.to_csv(out_dir / f"final_results_{metric}.csv", index=False)

if __name__ == "__main__":

    main(run)
        

        