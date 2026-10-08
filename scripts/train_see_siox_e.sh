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
    data=SiOx_E \
    expname=SEE_SiOx_E_local_ot \
    model=flow_local_ot \
    model/decoder=see_net \
    data.train_max_epochs=500 \
    data.use_rdf=false \
    model.cost_rdf=0.0 \
    model.use_rdf_loss=false \
    model.radius=8.0 \
    model.graph_rebuild_interval=10 \
    model.match_backend=local_hungarian \
    model.match_space=cartesian \
    model.local_ot_rc=6.0 \
    model.local_ot_topk=8 \
    model.local_ot_large_penalty=10000.0
