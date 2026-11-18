#!/bin/bash
set -euo pipefail

# Find these with: conda run -n colomoto which python
PY_COLOMOTO=/home/rx19808/anaconda3/envs/colomoto/bin/python
PY_MY_ENV=/home/rx19808/anaconda3/envs/my_env/bin/python


# 1 and 3

# Iterations
START=4
END=104
JUMP=4

STAGE1MET=1
STAGE2MET=4

MODEL="ensemble_edited"

DONINIT=1

"$PY_COLOMOTO" Init.py -run $DONINIT -sg1 $STAGE1MET -sg2 $STAGE2MET -mod $MODEL
echo "Dataframes Initialised"

for ((INDEX = START; INDEX <= END; INDEX += JUMP)); do

	"$PY_COLOMOTO" Auto_Stage1.py -idx $INDEX -met $STAGE1MET -mod $MODEL
	echo "Stage 1 Complete"

	"$PY_MY_ENV" Auto_Stage2.py -idx $INDEX -met $STAGE2MET
	echo "Stage 2 Complete"

	"$PY_COLOMOTO" Auto_Stage3.py -idx $INDEX -sg1 $STAGE1MET -sg2 $STAGE2MET -mod $MODEL
	echo "Stage 3 Complete"
	
	
done

