# SEE

SEE is the Size Extrapolative and Efficient model for amorphous materials
structure prediction.

This directory contains the minimal runnable implementation copied from the
2026-07-04 local-OT model:

- generator: `flow_local_ot`
- neural network decoder: `see_net`
- datasets: `AINC_melt`, `AINC_quench`, `SiOx`
- data files: CSV only; cached `*_ori.pt` files are generated on first run

Example training commands:

```bash
bash scripts/train_see_quench.sh
bash scripts/train_see_melt.sh
bash scripts/train_see_siox_e.sh
```

Example evaluation commands:

```bash
bash scripts/eval_see.sh AINC_quench /path/to/best.ckpt
bash scripts/eval_see_ood.sh AINC_quench /path/to/best.ckpt 2000 1
```

Direct Hydra command:

```bash
cd /path/to/SEE
export PYTHONPATH=$(pwd)
export PROJECT_ROOT=$(pwd)
export HYDRA_JOBS=$(pwd)/outputs
export WABDB_DIR=$(pwd)/wandb

conda run -n crys python scripts/run.py \
  data=AINC_quench \
  expname=SEE_AINC_quench_local_ot \
  model=flow_local_ot \
  model/decoder=see_net
```
