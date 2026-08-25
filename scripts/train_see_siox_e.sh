#!/bin/bash
set -euo pipefail

SEE_ROOT=${SEE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PYTHONPATH=${SEE_ROOT}
export PROJECT_ROOT=${SEE_ROOT}
export HYDRA_JOBS=${HYDRA_JOBS:-${SEE_ROOT}/outputs}
export WABDB_DIR=${WABDB_DIR:-${SEE_ROOT}/wandb}
export HYDRA_FULL_ERROR=1

mkdir -p "${HYDRA_JOBS}" "${WABDB_DIR}"
cd "${SEE_ROOT}"

conda run -n crys python scripts/run.py \
    data=SiOx \
    expname=SEE_SiOx_local_ot \
    model=flow_local_ot \
    model/decoder=see_net \
    data.train_max_epochs=500
