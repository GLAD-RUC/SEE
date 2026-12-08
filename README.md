# SEE: Size-Extrapolative and Efficient Generation of Amorphous Materials

SEE is a flow-matching model for generating periodic amorphous material
structures. Given a chemical composition and a target number of atoms, SEE
predicts the simulation cell and generates atomic coordinates from a uniform
random initialization. The model is designed to extrapolate from the system
sizes observed during training to substantially larger structures at inference
time.

The repository provides training and evaluation configurations for three
datasets:

- `AINC_melt`
- `AINC_quench`
- `SiOx_E`, conditioned on energy per atom

## Overview

SEE combines the following components:

- **Flow matching in periodic coordinates.** Atomic positions are initialized
  uniformly in fractional coordinate space and evolved using a learned
  Cartesian velocity field.
- **Species-aware local optimal transport.** During training, random points are
  matched to target sites of the same element using a cutoff-based local
  Hungarian assignment with nearest-neighbor fallbacks.
- **A size-aware lattice predictor.** The model predicts a normalized lattice
  from composition and scales its linear dimensions as
  `num_atoms^(1/3)`.
- **Local geometric message passing.** Real atoms communicate through a
  periodic radius graph using Cartesian distances, directions, radial basis
  features, and local angular context.
- **A multiscale virtual-node representation.** A lattice-dependent grid of
  virtual nodes provides longer-range communication while atom-to-virtual-node
  connectivity remains sparse.

The input atom types specify the composition, and the target atom count sets
the generated system size.

## Repository layout

```text
SEE/
├── conf/                  # Hydra configurations for data, models, and training
├── data/                  # Exact paper CSV splits (AINC_melt, AINC_quench, SiOx_E)
├── scripts/               # Training and evaluation entry points
├── src/
│   ├── common/            # Geometry, preprocessing, and RDF utilities
│   ├── eval/              # Generation and amorphous-structure metrics
│   ├── pl_data/           # PyTorch Lightning datasets and data modules
│   └── pl_modules/        # Flow model and SEE-Net decoder
├── env.yml                # Conda environment specification
└── README.md
```

## Installation

The provided environment uses Python 3.9, PyTorch 2.1, CUDA 11.8, PyTorch
Geometric, PyTorch Lightning, Hydra, and pymatgen.

```bash
git clone <repository-url>
cd SEE

conda env create -f env.yml
conda activate crys
```

Before running a direct Python command, configure the project paths:

```bash
export PYTHONPATH="$(pwd)"
export PROJECT_ROOT="$(pwd)"
export HYDRA_JOBS="$(pwd)/outputs"
export WABDB_DIR="$(pwd)/wandb"
```

## Data preparation

The repository includes the exact CSV files used for the paper's main runs in
the following locations:

```text
data/
├── AINC_melt/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── AINC_quench/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
└── SiOx_E/
    ├── train.csv
    ├── valid.csv
    └── test.csv
```

Every CSV file must contain a `cif` column with a periodic structure encoded
as a CIF string. It must also contain the property column selected by the
corresponding data configuration:

| Dataset | Required property column | Role |
| --- | --- | --- |
| `AINC_melt` | `dummy_prop` | Placeholder target used by the data pipeline |
| `AINC_quench` | `dummy_prop` | Placeholder target used by the data pipeline |
| `SiOx_E` | `energy_per_atom` | Scalar generation condition |

Preprocessed `*_ori.pt` caches are created automatically on the first run. If
a source CSV is changed, remove its corresponding cache before rerunning so
that the data are preprocessed again.

## Training

Convenience scripts are provided for each dataset:

```bash
bash scripts/train_see_quench.sh
bash scripts/train_see_melt.sh
bash scripts/train_see_siox_e.sh
```

Training artifacts are written below `HYDRA_JOBS`. Each run directory contains
the resolved `hparams.yaml`, property scalers, and model checkpoints, including
the best and latest checkpoints.

Training can also be launched directly with Hydra:

```bash
python scripts/run.py \
    data=AINC_quench \
    expname=SEE_AINC_quench_local_ot \
    model=flow_local_ot \
    model/decoder=see_net
```

Configuration values can be overridden on the command line. For example, the
optional supercell curriculum can be enabled for `AINC_quench` with:

```bash
python scripts/run.py \
    data=AINC_quench \
    expname=SEE_AINC_quench_supercell \
    model=flow_local_ot \
    model/decoder=see_net \
    data.supercell_curriculum.enabled=true
```

## Evaluation

### In-distribution generation

Generate structures for the test set and compute the amorphous-material
metrics with:

```bash
bash scripts/eval_see.sh AINC_quench /path/to/run/best.ckpt
```

The checkpoint must be located in its original run directory alongside
`hparams.yaml` and the saved scalers. The script creates:

- `eval_crys.pt`: generated structures and generation metadata
- `eval_gen.pt`: a link to the generated structure file used by the metric code
- `amor_metrics.json`: summary and per-species evaluation results

### Size-OOD generation

To evaluate extrapolation to larger systems, specify the approximate target
number of atoms and a generation batch size:

```bash
bash scripts/eval_see_ood.sh \
    AINC_quench \
    /path/to/run/best.ckpt \
    3000 \
    1
```

For each test structure, the OOD pipeline repeats its atom-type sequence by an
integer factor, preserving the composition, and generates new coordinates for
the enlarged system. The target atom count is approximate because the original
composition is repeated as a complete unit. A batch size of `1` is recommended
for large systems.

The corresponding outputs are labeled by target size, for example:

- `eval_crys_ood_3000.pt`
- `eval_gen_ood_3000.pt`
- `amor_metrics_ood_3000.json`

The evaluation scripts invoke the `mamba` executable. If the environment is
managed exclusively with Conda, replace `mamba run` with `conda run` in the
scripts.

## Metrics

Generated structures are compared with the test distribution using three
statistics tailored to amorphous materials:

1. Wasserstein distance between averaged radial distribution functions (RDFs)
2. Wasserstein distance between backbone coordination-number distributions
3. Wasserstein distance between cation-anion nearest-neighbor distributions

## Configuration

The main configuration files are:

- `conf/model/flow_local_ot.yaml`: flow-matching and local-OT settings
- `conf/model/decoder/see_net.yaml`: SEE-Net architecture
- `conf/data/*.yaml`: dataset paths, conditioning, and data-loader settings
- `conf/train/default.yaml`: trainer and checkpoint settings
- `conf/optim/default.yaml`: optimizer, scheduler, and EMA settings

Hydra command-line overrides can be used to change any of these values without
editing the YAML files.

The main paper configuration uses a 512-dimensional, 6-layer SEE-Net decoder,
an atom message-passing cutoff of 8 Å, a local-OT matching radius of 6 Å, and
5 Å virtual-node spacing. Generation uses 1,000 Euler integration steps. The
atom cutoff and local-OT radius are separate settings.

The checkpoints used for the paper experiments are available as a [Google Drive archive](https://drive.google.com/file/d/1WknfH1KZ2wf63hiyAjAyr5zJ8UMbUuea/view?usp=sharing).

## Citation

If you find this repository helpful for your research, please consider citing these papers:
```bibtex
@article{li2026see,
  title={{SEE}: Size-Extrapolative Efficient Geometric Model for Structure Prediction of Amorphous Materials},
  author={Li, Anyi and Cen, Jiacheng and Lin, Ning and Wang, Xingyu and Yue, Junyi and Liang, Jianwen and Huang, Wenbing},
  journal={arXiv preprint arXiv:2612.06801},
  year={2026}
}
```
