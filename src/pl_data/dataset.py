import hydra
import omegaconf
import torch
import pandas as pd
from omegaconf import ValueNode
from torch.utils.data import Dataset
import os
from torch_geometric.data import Data
import pickle
import numpy as np
import random

from src.common.utils import PROJECT_ROOT
from src.common.data_utils import (
    preprocess, preprocess_tensors, add_scaled_lattice_prop)
from src.common.rdf import rdf as rdf_func


class CrystDataset(Dataset):
    def __init__(self, name: ValueNode, path: ValueNode,
                 prop: ValueNode, niggli: ValueNode, primitive: ValueNode,
                 graph_method: ValueNode, preprocess_workers: ValueNode,
                 lattice_scale_method: ValueNode, save_path: ValueNode, tolerance: ValueNode, use_space_group: ValueNode, use_pos_index: ValueNode,
                 use_rdf: ValueNode = True,
                 **kwargs):
        super().__init__()
        self.path = path
        self.name = name
        self.df = pd.read_csv(path)
        self.prop = prop
        self.niggli = niggli
        self.primitive = primitive
        self.graph_method = graph_method
        self.lattice_scale_method = lattice_scale_method
        self.use_space_group = use_space_group
        self.use_pos_index = use_pos_index
        self.use_rdf = use_rdf
        self.tolerance = tolerance

        self.preprocess(save_path, preprocess_workers, prop)

        add_scaled_lattice_prop(self.cached_data, lattice_scale_method)
        self.lattice_scaler = None
        self.scaler = None

    def preprocess(self, save_path, preprocess_workers, prop):
        if os.path.exists(save_path):
            self.cached_data = torch.load(save_path)
        else:
            cached_data = preprocess(
            self.path,
            preprocess_workers,
            niggli=self.niggli,
            primitive=self.primitive,
            graph_method=self.graph_method,
            prop_list=[prop],
            use_space_group=self.use_space_group,
            tol=self.tolerance)
            torch.save(cached_data, save_path)
            self.cached_data = cached_data

    def __len__(self) -> int:
        return len(self.cached_data)

    def __getitem__(self, index):
        data_dict = self.cached_data[index]

        # scaler is set in DataModule set stage
        prop = self.scaler.transform(data_dict[self.prop])
        (frac_coords, atom_types, lengths, angles, edge_indices,
         to_jimages, num_atoms) = data_dict['graph_arrays']

        # atom_coords are fractional coordinates
        # edge_index is incremented during batching
        # https://pytorch-geometric.readthedocs.io/en/latest/notes/batching.html
        frac_coords=torch.Tensor(frac_coords)
        atom_types=torch.LongTensor(atom_types)
        lengths=torch.Tensor(lengths).view(1, -1)
        angles=torch.Tensor(angles).view(1, -1)

        data = Data(
            frac_coords=frac_coords,
            atom_types=atom_types,
            lengths=lengths,
            angles=angles,
            edge_index=torch.LongTensor(
                edge_indices.T).contiguous(),  # shape (2, num_edges)
            to_jimages=torch.LongTensor(to_jimages),
            num_atoms=num_atoms,
            num_bonds=edge_indices.shape[0],
            num_nodes=num_atoms,  # special attribute used for batching in pytorch geometric
            y=prop.view(1, -1),
        )

        if self.use_rdf:
            data.rdf = rdf_func(frac_coords, lengths, angles).view(1, -1)  # [1, (r_max-r_min)/dr]

        if self.use_space_group:
            data.spacegroup = torch.LongTensor([data_dict['spacegroup']])
            data.ops = torch.Tensor(data_dict['wyckoff_ops'])
            data.anchor_index = torch.LongTensor(data_dict['anchors'])

        if self.use_pos_index:
            pos_dic = {}
            indexes = []
            for atom in atom_types:
                pos_dic[atom] = pos_dic.get(atom, 0) + 1
                indexes.append(pos_dic[atom] - 1)
            data.index = torch.LongTensor(indexes)
        return data

    def __repr__(self) -> str:
        return f"CrystDataset({self.name=}, {self.path=})"


def _factor_to_reps(factor, lengths=None):
    """Convert an atom-count multiplier into near-isotropic supercell reps."""
    factor = int(factor)
    if factor < 1:
        raise ValueError(f"supercell factor must be >= 1, got {factor}")
    reps = [1, 1, 1]
    if factor == 1:
        return tuple(reps)

    primes = []
    n = factor
    p = 2
    while p * p <= n:
        while n % p == 0:
            primes.append(p)
            n //= p
        p += 1
    if n > 1:
        primes.append(n)

    if lengths is None:
        axis_lengths = [1.0, 1.0, 1.0]
    else:
        if torch.is_tensor(lengths):
            axis_lengths = lengths.detach().cpu().view(-1).tolist()[:3]
        else:
            axis_lengths = np.asarray(lengths).reshape(-1).tolist()[:3]

    for prime in sorted(primes, reverse=True):
        axis = min(range(3), key=lambda i: axis_lengths[i] * reps[i])
        reps[axis] *= prime
    return tuple(reps)


def make_supercell_data(data, factor, recompute_rdf=True):
    """Return a PyG Data object expanded by an integer atom-count multiplier.

    The input fractional coordinates are tiled into a supercell:
        f_super = (f + shift) / reps
    Lattice vector lengths are scaled by reps and angles are preserved.
    """
    factor = int(factor)
    if factor == 1:
        return data

    frac_coords = data.frac_coords
    atom_types = data.atom_types
    lengths = data.lengths.view(1, 3)
    angles = data.angles.view(1, 3)
    reps = _factor_to_reps(factor, lengths)
    reps_tensor = torch.tensor(reps, dtype=frac_coords.dtype, device=frac_coords.device)

    shifts = torch.stack(
        torch.meshgrid(
            *[torch.arange(r, dtype=frac_coords.dtype, device=frac_coords.device) for r in reps],
            indexing="ij",
        ),
        dim=-1,
    ).reshape(-1, 3)

    tiled_frac = ((frac_coords.unsqueeze(0) + shifts.unsqueeze(1))
                  / reps_tensor.view(1, 1, 3)).reshape(-1, 3)
    tiled_atom_types = atom_types.repeat(shifts.shape[0])
    tiled_lengths = lengths * reps_tensor.view(1, 3)
    tiled_angles = angles.clone()
    num_atoms = int(tiled_atom_types.shape[0])

    out = Data(
        frac_coords=tiled_frac,
        atom_types=tiled_atom_types,
        lengths=tiled_lengths,
        angles=tiled_angles,
        edge_index=torch.zeros(2, 0, dtype=torch.long, device=frac_coords.device),
        to_jimages=torch.zeros(0, 3, dtype=torch.long, device=frac_coords.device),
        num_atoms=num_atoms,
        num_bonds=0,
        num_nodes=num_atoms,
        y=data.y.clone() if hasattr(data, "y") and data.y is not None else None,
    )

    if recompute_rdf and hasattr(data, "rdf") and data.rdf is not None:
        out.rdf = rdf_func(tiled_frac, tiled_lengths, tiled_angles).view(1, -1)

    if hasattr(data, "index"):
        out.index = data.index.repeat(shifts.shape[0])
    if hasattr(data, "spacegroup"):
        out.spacegroup = data.spacegroup.clone()
    if hasattr(data, "ops"):
        out.ops = data.ops.clone()
    if hasattr(data, "anchor_index"):
        out.anchor_index = data.anchor_index.clone()

    return out


class SupercellCurriculumDataset(Dataset):
    """Epoch-aware wrapper that mixes online supercells into training data."""

    def __init__(
        self,
        base_dataset,
        start_epoch=300,
        add_every_epochs=100,
        factors=(2, 4, 8, 16),
        keep_base=True,
        enabled=True,
        sampling="equal_active",
        recompute_rdf=True,
        **kwargs,
    ):
        super().__init__()
        self.base_dataset = base_dataset
        self.start_epoch = int(start_epoch)
        self.add_every_epochs = int(add_every_epochs)
        self.factors = [int(f) for f in factors]
        self.keep_base = bool(keep_base)
        self.enabled = bool(enabled)
        self.sampling = str(sampling)
        self.recompute_rdf = bool(recompute_rdf)
        self.current_epoch = 0

        if self.add_every_epochs <= 0:
            raise ValueError(
                f"add_every_epochs must be positive, got {self.add_every_epochs}"
            )
        if self.sampling != "equal_active":
            raise ValueError(f"Unsupported supercell sampling: {self.sampling}")

    @property
    def lattice_scaler(self):
        return getattr(self.base_dataset, "lattice_scaler", None)

    @lattice_scaler.setter
    def lattice_scaler(self, value):
        self.base_dataset.lattice_scaler = value

    @property
    def scaler(self):
        return getattr(self.base_dataset, "scaler", None)

    @scaler.setter
    def scaler(self, value):
        self.base_dataset.scaler = value

    @property
    def cached_data(self):
        return self.base_dataset.cached_data

    @property
    def prop(self):
        return self.base_dataset.prop

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def active_factors(self):
        active = [1] if self.keep_base else []
        if self.enabled and self.current_epoch >= self.start_epoch:
            n_active = 1 + (self.current_epoch - self.start_epoch) // self.add_every_epochs
            active.extend(self.factors[:max(0, min(n_active, len(self.factors)))])
        if not active:
            active = [1]
        return active

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index):
        data = self.base_dataset[index]
        factor = random.choice(self.active_factors())
        return make_supercell_data(data, factor, recompute_rdf=self.recompute_rdf)

    def __repr__(self) -> str:
        return (
            f"SupercellCurriculumDataset(base={self.base_dataset}, "
            f"epoch={self.current_epoch}, active_factors={self.active_factors()})"
        )


class TensorCrystDataset(Dataset):
    def __init__(self, crystal_array_list, niggli, primitive,
                 graph_method, preprocess_workers,
                 lattice_scale_method, **kwargs):
        super().__init__()
        self.niggli = niggli
        self.primitive = primitive
        self.graph_method = graph_method
        self.lattice_scale_method = lattice_scale_method

        self.cached_data = preprocess_tensors(
            crystal_array_list,
            niggli=self.niggli,
            primitive=self.primitive,
            graph_method=self.graph_method)

        add_scaled_lattice_prop(self.cached_data, lattice_scale_method)
        self.lattice_scaler = None
        self.scaler = None

    def __len__(self) -> int:
        return len(self.cached_data)

    def __getitem__(self, index):
        data_dict = self.cached_data[index]

        (frac_coords, atom_types, lengths, angles, edge_indices,
         to_jimages, num_atoms) = data_dict['graph_arrays']

        # atom_coords are fractional coordinates
        # edge_index is incremented during batching
        # https://pytorch-geometric.readthedocs.io/en/latest/notes/batching.html
        data = Data(
            frac_coords=torch.Tensor(frac_coords),
            atom_types=torch.LongTensor(atom_types),
            lengths=torch.Tensor(lengths).view(1, -1),
            angles=torch.Tensor(angles).view(1, -1),
            edge_index=torch.LongTensor(
                edge_indices.T).contiguous(),  # shape (2, num_edges)
            to_jimages=torch.LongTensor(to_jimages),
            num_atoms=num_atoms,
            num_bonds=edge_indices.shape[0],
            num_nodes=num_atoms,  # special attribute used for batching in pytorch geometric
        )
        return data

    def __repr__(self) -> str:
        return f"TensorCrystDataset(len: {len(self.cached_data)})"



@hydra.main(config_path=str(PROJECT_ROOT / "conf"), config_name="default")
def main(cfg: omegaconf.DictConfig):
    from torch_geometric.data import Batch
    from diffcsp.common.data_utils import get_scaler_from_data_list
    dataset: CrystDataset = hydra.utils.instantiate(
        cfg.data.datamodule.datasets.train, _recursive_=False
    )
    lattice_scaler = get_scaler_from_data_list(
        dataset.cached_data,
        key='scaled_lattice')
    scaler = get_scaler_from_data_list(
        dataset.cached_data,
        key=dataset.prop)

    dataset.lattice_scaler = lattice_scaler
    dataset.scaler = scaler
    data_list = [dataset[i] for i in range(len(dataset))]
    batch = Batch.from_data_list(data_list)
    return batch


if __name__ == "__main__":
    main()
