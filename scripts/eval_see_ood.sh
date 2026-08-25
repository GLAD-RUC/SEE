#!/bin/bash
# VCSPNet OOD evaluation: generate large structures + amor_metrics
# Usage: bash scripts/eval_see_ood.sh <dataset> <ckpt_path> [target_atoms] [batch_size]
# Example: bash scripts/eval_see_ood.sh AINC_quench /path/to/epoch=229.ckpt 3000 1

set -e

DATASET=${1:?Please specify a dataset name, e.g. AINC_melt or AINC_quench}
CKPT=${2:?Please specify a checkpoint path}
TARGET_ATOMS=${3:-3000}
BATCH_SIZE=${4:-1}

# Configuration
AMORPHOUS_ROOT=${AMORPHOUS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
MODEL_DIR=$(dirname "${CKPT}")
GT_FILE=${AMORPHOUS_ROOT}/data/${DATASET}/test.csv
LABEL="ood_${TARGET_ATOMS}"
HYPARAMS_FILE="${MODEL_DIR}/hparams.yaml"

EXTRA_EVAL_ARGS=()
if [ -f "${HYPARAMS_FILE}" ] && grep -Eq "_target_: src.pl_modules.(flow_two_stage|flow_cart_two_stage|flow_two_stage_cart|flow_two_stage_ot|flow_local_ot|flow_species_ot|flow_cart_masked_growth).CSPFlow" "${HYPARAMS_FILE}"; then
    EXTRA_EVAL_ARGS+=(--disable_predict_lattice_scaling)
    echo "Detected self-scaling two-stage checkpoint; disabling extra predict_lattice OOD scaling."
fi

echo "=============================="
echo "OOD Evaluation"
echo "Dataset:      ${DATASET}"
echo "Ckpt:         ${CKPT}"
echo "Model:        ${MODEL_DIR}"
echo "GT:           ${GT_FILE}"
echo "Target atoms: ${TARGET_ATOMS}"
echo "Batch size:   ${BATCH_SIZE}"
echo "Label:        ${LABEL}"
echo "=============================="

# Step 1: generate OOD structures
if [ -f "${MODEL_DIR}/eval_gen_${LABEL}.pt" ]; then
    echo "eval_gen_${LABEL}.pt already exists, skipping generation."
else
    echo ""
    echo "Step 1: Generate OOD structures (target_atoms=${TARGET_ATOMS})"
    echo "=============================="

    cd ${AMORPHOUS_ROOT}/src/eval
    export PYTHONPATH=${AMORPHOUS_ROOT}
    export PROJECT_ROOT=${AMORPHOUS_ROOT}
    export HYDRA_JOBS=$(dirname "$(dirname "$(dirname "${MODEL_DIR}")")")

    mamba run -n crys python evaluate_ood.py \
        --model_path ${MODEL_DIR} \
        --ckpt_path ${CKPT} \
        --dataset ${DATASET} \
        --target_atoms ${TARGET_ATOMS} \
        --num_evals 1 \
        --step_lr 1e-5 \
        --label ${LABEL} \
        --batch_size ${BATCH_SIZE} \
        "${EXTRA_EVAL_ARGS[@]}"

    # evaluate_ood.py saves as eval_crys_${LABEL}.pt, amor_metrics expects eval_gen_${LABEL}.pt
    if [ -f "${MODEL_DIR}/eval_crys_${LABEL}.pt" ] && [ ! -f "${MODEL_DIR}/eval_gen_${LABEL}.pt" ]; then
        ln -s eval_crys_${LABEL}.pt ${MODEL_DIR}/eval_gen_${LABEL}.pt
        echo "Symlinked eval_crys_${LABEL}.pt -> eval_gen_${LABEL}.pt"
    fi

    echo "Generation complete: ${MODEL_DIR}/eval_gen_${LABEL}.pt"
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
    --label ${LABEL} \
    --n_samples -1

echo ""
echo "Done! Results saved to: ${MODEL_DIR}/amor_metrics_${LABEL}.json"
