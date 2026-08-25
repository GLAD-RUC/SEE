#!/bin/bash
# SEE: generate structures and evaluate them with amor_metrics
# Usage: bash scripts/eval_see.sh <dataset> <ckpt_path>
# Example: bash scripts/eval_see.sh AINC_quench /path/to/epoch=229-step=5290.ckpt

set -e

DATASET=${1:?Please specify a dataset name, e.g. AINC_melt or AINC_quench}
CKPT=${2:?Please specify a checkpoint path}

# Configuration
AMORPHOUS_ROOT=${AMORPHOUS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
MODEL_DIR=$(dirname "${CKPT}")
GT_FILE=${AMORPHOUS_ROOT}/data/${DATASET}/test.csv

echo "=============================="
echo "Dataset: ${DATASET}"
echo "Ckpt:    ${CKPT}"
echo "Model:   ${MODEL_DIR}"
echo "GT:      ${GT_FILE}"
echo "=============================="

# Step 1: generate structures
if [ -f "${MODEL_DIR}/eval_gen.pt" ]; then
    echo "eval_gen.pt already exists, skipping generation."
else
    echo ""
    echo "Step 1: Generate structures"
    echo "=============================="

    cd ${AMORPHOUS_ROOT}/src/eval
    export PYTHONPATH=${AMORPHOUS_ROOT}
    export PROJECT_ROOT=${AMORPHOUS_ROOT}
    export HYDRA_JOBS=$(dirname "$(dirname "$(dirname "${MODEL_DIR}")")")

    mamba run -n crys python evaluate.py \
        --model_path ${MODEL_DIR} \
        --ckpt_path ${CKPT} \
        --dataset ${DATASET} \
        --num_evals 1 \
        --step_lr 1e-5

    # evaluate.py saves eval_crys.pt; amor_metrics expects eval_gen.pt.
    if [ -f "${MODEL_DIR}/eval_crys.pt" ] && [ ! -f "${MODEL_DIR}/eval_gen.pt" ]; then
        ln -s eval_crys.pt ${MODEL_DIR}/eval_gen.pt
        echo "Symlinked eval_crys.pt -> eval_gen.pt"
    fi

    echo "Generation complete: ${MODEL_DIR}/eval_gen.pt"
fi

# Step 2: compute amorphous metrics
echo ""
echo "=============================="
echo "Step 2: Compute amorphous metrics"
echo "=============================="

cd ${AMORPHOUS_ROOT}/src/eval
export PYTHONPATH=${AMORPHOUS_ROOT}
export PROJECT_ROOT=${AMORPHOUS_ROOT}

mamba run -n crys python amor_metrics.py \
    --root_path ${MODEL_DIR} \
    --gt_file ${GT_FILE} \
    --n_samples -1

echo ""
echo "Done! Results saved to: ${MODEL_DIR}/amor_metrics.json"
