#!/bin/bash
set -euo pipefail

# Find these with: conda run -n colomoto which python
PY_COLOMOTO=/home/rx19808/anaconda3/envs/colomoto/bin/python
PY_MY_ENV=/home/rx19808/anaconda3/envs/my_env/bin/python

# Iterations
START=1001
END=11001
JUMP=20

for ((INDEX = START; INDEX <= END; INDEX += JUMP)); do

	"$PY_COLOMOTO" Auto_Stage1_alt.py -idx $INDEX
	echo "Stage 1 Complete"

	"$PY_MY_ENV" Auto_Stage2.py -idx $INDEX
	echo "Stage 2 Complete"

	"$PY_COLOMOTO" Auto_Stage3_alt.py -idx $INDEX
	echo "Stage 3 Complete"
	
done
