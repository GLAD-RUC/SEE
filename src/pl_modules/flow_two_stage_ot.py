"""Two-stage flow with Cartesian OT coordinate-velocity supervision.

The ODE state remains fractional coordinates for PBC wrapping, while the
decoder output is trained as Cartesian velocity and converted back to
fractional velocity during sampling. Training uses per-graph/per-species
Hungarian matching from random initial points to GT sites before building the
flow target.
"""

import math

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from typing import Any

import hydra
import pytorch_lightning as pl
from scipy.optimize import linear_sum_assignment
from torch_scatter import scatter
from tqdm import tqdm

from src.common.rdf import rdf_batch
from src.common.data_utils import lattice_params_to_matrix_torch


class BaseModule(pl.LightningModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        self.save_hyperparameters()

    def configure_optimizers(self):
        opt = hydra.utils.instantiate(
            self.hparams.optim.optimizer, params=self.parameters(), _convert_="partial"
        )
        if not self.hparams.optim.use_lr_scheduler:
            return [opt]
        scheduler = hydra.utils.instantiate(
            self.hparams.optim.lr_scheduler, optimizer=opt
        )
        return {"optimizer": opt, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


class SinusoidalTimeEmbeddings(nn.Module):
    """Attention is all you need."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


def _minimal_image_frac_diff(a, b):
    """Return minimum-image fractional diff a - b in [-0.5, 0.5]."""
    diff = (a - b) % 1.0
    rev = diff - 1.0
    return torch.where(diff <= torch.abs(rev), diff, rev)


class CSPFlow(BaseModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.decoder = hydra.utils.instantiate(
            self.hparams.decoder, latent_dim=self.hparams.time_dim, _recursive_=False
        )
        self.timesteps = self.hparams.timesteps
        self.time_dim = self.hparams.time_dim
        self.time_embedding = SinusoidalTimeEmbeddings(self.time_dim)
        self.use_rdf_loss = bool(
            self.hparams.get("use_rdf_loss", self.hparams.data.get("use_rdf", True))
        )
        self.graph_rebuild_interval = int(self.hparams.get("graph_rebuild_interval", 1))
        if self.graph_rebuild_interval < 1:
            raise ValueError(
                f"graph_rebuild_interval must be a positive integer, got {self.graph_rebuild_interval}"
            )
        self.match_backend = str(self.hparams.get("match_backend", "hungarian"))
        self.match_space = str(self.hparams.get("match_space", "cartesian"))

    def decoder_condition_kwargs(self, batch):
        if not bool(getattr(self.decoder, "use_condition", False)):
            return {}
        return {"cond": getattr(batch, "y", None)}

    def decoder_lattice_condition_kwargs(self, batch):
        if not bool(getattr(self.decoder, "lattice_use_condition", False)):
            return {}
        return {"cond": getattr(batch, "y", None)}

    def clip_loss(self, loss):
        if torch.isinf(loss) or torch.isnan(loss):
            return torch.zeros_like(loss)
        return loss

    def uniform_sample_t(self, batch_size, device):
        return torch.rand(batch_size, device=device)

    def de_translation(self, coord_shift, batch_idx):
        graph_shift = scatter(coord_shift, batch_idx, reduce='mean', dim=0)
        return coord_shift - graph_shift[batch_idx]

    def frac_vec_to_cart(self, frac_vec, lattices, batch_idx):
        lattice_nodes = lattices[batch_idx]
        return torch.einsum('ni,nij->nj', frac_vec, lattice_nodes)

    def cart_vec_to_frac(self, cart_vec, lattices, batch_idx):
        inv_lattices = torch.linalg.pinv(lattices)
        inv_lattice_nodes = inv_lattices[batch_idx]
        return torch.einsum('ni,nij->nj', cart_vec, inv_lattice_nodes)

    @torch.no_grad()
    def species_match_frac_coords(self, rand_f, frac_coords, atom_types, num_atoms, lattices):
        """Match same-species random points to GT fractional coordinates.

        Returns matched GT fractional coordinates in the same row order as
        ``rand_f`` / ``atom_types``. The matching is discrete and independent
        of model outputs, so it is intentionally outside autograd.
        """
        if self.match_backend == "fixed":
            return frac_coords.detach()
        if self.match_backend != "hungarian":
            raise ValueError(f"Unsupported match_backend: {self.match_backend}")
        if self.match_space not in {"cartesian", "fractional"}:
            raise ValueError(f"Unsupported match_space: {self.match_space}")

        device = rand_f.device
        dtype = rand_f.dtype
        matched = torch.empty_like(frac_coords)
        start = 0

        rand_cpu = rand_f.detach().cpu()
        gt_cpu = frac_coords.detach().cpu()
        types_cpu = atom_types.detach().cpu()
        lattices_cpu = lattices.detach().cpu()

        for graph_idx, n_atom in enumerate(num_atoms.detach().cpu().tolist()):
            end = start + int(n_atom)
            graph_types = types_cpu[start:end]
            graph_lattice = lattices_cpu[graph_idx]
            for z in torch.unique(graph_types).tolist():
                local = torch.nonzero(graph_types == int(z), as_tuple=False).view(-1)
                if local.numel() == 1:
                    matched[start + int(local[0])] = frac_coords[start + int(local[0])]
                    continue

                global_idx = local + start
                r = rand_cpu[global_idx]
                g = gt_cpu[global_idx]
                diff = _minimal_image_frac_diff(r[:, None, :], g[None, :, :])
                if self.match_space == "cartesian":
                    cart = torch.einsum("ijk,kl->ijl", diff, graph_lattice)
                    cost = (cart ** 2).sum(dim=-1)
                else:
                    cost = (diff ** 2).sum(dim=-1)

                row_ind, col_ind = linear_sum_assignment(cost.numpy())
                if not np.array_equal(row_ind, np.arange(len(row_ind))):
                    order = np.argsort(row_ind)
                    row_ind = row_ind[order]
                    col_ind = col_ind[order]
                matched[global_idx.to(device)] = frac_coords[global_idx[col_ind].to(device)]
            start = end

        return matched.to(device=device, dtype=dtype)

    def build_species_matched_flow_target(self, rand_f, frac_coords, atom_types,
                                          num_atoms, batch_idx, lattices):
        matched_frac_coords = self.species_match_frac_coords(
            rand_f, frac_coords, atom_types, num_atoms, lattices
        )
        optimal_delta_f = _minimal_image_frac_diff(rand_f, matched_frac_coords)
        optimal_delta_f = self.de_translation(optimal_delta_f, batch_idx)
        return matched_frac_coords, optimal_delta_f

    def forward(self, batch):
        batch_size = batch.num_graphs
        times = self.uniform_sample_t(batch_size, self.device)
        time_emb = self.time_embedding(times)

        c1 = times

        gt_lattice = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        frac_coords = batch.frac_coords
        rand_f = torch.rand_like(frac_coords)

        pred_lattice = self.decoder.predict_lattice(
            batch.atom_types,
            batch.num_atoms,
            batch.batch,
            **self.decoder_lattice_condition_kwargs(batch),
        )
        loss_lattice_init = F.mse_loss(pred_lattice, gt_lattice)
        loss_lattice_init = self.clip_loss(loss_lattice_init)

        matched_frac_coords, optimal_delta_f = self.build_species_matched_flow_target(
            rand_f=rand_f,
            frac_coords=frac_coords,
            atom_types=batch.atom_types,
            num_atoms=batch.num_atoms,
            batch_idx=batch.batch,
            lattices=gt_lattice,
        )

        c1_per_atom = c1.repeat_interleave(batch.num_atoms)[:, None]
        input_frac_coords = (matched_frac_coords + c1_per_atom * optimal_delta_f) % 1.

        _, pred_cart = self.decoder(
            time_emb,
            batch.atom_types,
            input_frac_coords,
            gt_lattice,
            batch.num_atoms,
            batch.batch,
            ref_lattice=gt_lattice,
            **self.decoder_condition_kwargs(batch),
        )
        pred_cart = self.de_translation(pred_cart, batch.batch)

        tar_frac = -optimal_delta_f
        tar_cart = self.frac_vec_to_cart(tar_frac, gt_lattice, batch.batch)
        loss_coord = F.mse_loss(pred_cart, tar_cart)
        loss_coord = self.clip_loss(loss_coord)

        rdf_weight = self.hparams.cost_rdf if self.use_rdf_loss else 0.0
        if rdf_weight > 0:
            pred_frac = self.cart_vec_to_frac(pred_cart, gt_lattice, batch.batch)
            pred_optimal_delta_f = -pred_frac
            pred_f1 = (rand_f - pred_optimal_delta_f) % 1.
            pred_rdf = rdf_batch(pred_f1, gt_lattice, batch.batch)
            loss_rdf = F.mse_loss(pred_rdf, batch.rdf)
            loss_rdf = self.clip_loss(loss_rdf)
        else:
            loss_rdf = torch.zeros_like(loss_coord)

        cost_total = self.hparams.cost_lattice_init + self.hparams.cost_coord + rdf_weight
        loss = (
            self.hparams.cost_lattice_init / cost_total * loss_lattice_init
            + self.hparams.cost_coord / cost_total * loss_coord
            + rdf_weight / cost_total * loss_rdf
        )

        return {
            'loss': loss,
            'loss_lattice': loss_lattice_init,
            'loss_lattice_init': loss_lattice_init,
            'loss_coord': loss_coord,
            'loss_rdf': loss_rdf,
            'pred_lattice': pred_lattice,
        }

    @torch.no_grad()
    def sample(self, batch, diff_ratio=1.0, step_lr=1e-5, num_steps=None, x_T=None):
        if num_steps is None:
            num_steps = self.timesteps

        batch_size = batch.num_graphs
        pred_lattice = self.decoder.predict_lattice(
            batch.atom_types,
            batch.num_atoms,
            batch.batch,
            **self.decoder_lattice_condition_kwargs(batch),
        )
        if x_T is None:
            x_T = torch.rand([batch.num_nodes, 3], device=self.device)
        else:
            if tuple(x_T.shape) != (batch.num_nodes, 3):
                raise ValueError(
                    f"x_T must have shape ({batch.num_nodes}, 3), got {tuple(x_T.shape)}"
                )
            x_T = x_T.to(device=self.device, dtype=pred_lattice.dtype)

        step_size = 1.0 / num_steps
        t_seq = torch.linspace(1.0 - step_size, step_size, num_steps - 1, device=self.device)

        cur_frac = x_T % 1.
        all_frac_coords = [cur_frac]
        all_lattices = [pred_lattice]
        atom_graph_cache = None
        use_graph_cache = self.graph_rebuild_interval > 1
        if use_graph_cache and not hasattr(self.decoder, 'build_atom_graph_cache'):
            raise ValueError(
                f"graph_rebuild_interval={self.graph_rebuild_interval} requires a decoder "
                "that supports atom graph caching"
            )

        for step_idx, t_val in enumerate(tqdm(t_seq)):
            t = t_val.item()
            times = torch.full((batch_size,), t, device=self.device)
            time_emb = self.time_embedding(times)

            if use_graph_cache:
                rebuild_atom_graph = (
                    atom_graph_cache is None
                    or step_idx % self.graph_rebuild_interval == 0
                )
                decoder_out = self.decoder(
                    time_emb,
                    batch.atom_types,
                    cur_frac,
                    pred_lattice,
                    batch.num_atoms,
                    batch.batch,
                    ref_lattice=pred_lattice,
                    atom_graph_cache=atom_graph_cache,
                    rebuild_atom_graph=rebuild_atom_graph,
                    return_atom_graph_cache=True,
                    **self.decoder_condition_kwargs(batch),
                )
                _, pred_cart, atom_graph_cache = decoder_out
            else:
                _, pred_cart = self.decoder(
                    time_emb,
                    batch.atom_types,
                    cur_frac,
                    pred_lattice,
                    batch.num_atoms,
                    batch.batch,
                    ref_lattice=pred_lattice,
                    **self.decoder_condition_kwargs(batch),
                )

            pred_cart = self.de_translation(pred_cart, batch.batch)
            pred_frac = self.cart_vec_to_frac(pred_cart, pred_lattice, batch.batch)
            cur_frac = (cur_frac + step_size * pred_frac) % 1.

            all_frac_coords.append(cur_frac)
            all_lattices.append(pred_lattice)

        tar = {
            'num_atoms': batch.num_atoms,
            'atom_types': batch.atom_types,
            'frac_coords': cur_frac,
            'lattices': pred_lattice,
        }
        traj_stack = {
            'num_atoms': batch.num_atoms,
            'atom_types': batch.atom_types,
            'x_T': x_T % 1.,
            'all_frac_coords': torch.stack(all_frac_coords),
            'all_lattices': torch.stack(all_lattices),
        }
        return tar, traj_stack

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        output_dict = self(batch)

        loss_lattice_init = output_dict['loss_lattice_init']
        loss_coord = output_dict['loss_coord']
        loss_rdf = output_dict['loss_rdf']
        loss = output_dict['loss']

        self.log_dict(
            {
                'train_loss': loss,
                'lattice_init_loss': loss_lattice_init,
                'coord_loss': loss_coord,
                'rdf_loss': loss_rdf,
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )

        if loss.isnan():
            return None

        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        output_dict = self(batch)
        log_dict, loss = self.compute_stats(output_dict, prefix='val')

        self.log_dict(
            log_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
        )
        return loss

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        output_dict = self(batch)
        log_dict, loss = self.compute_stats(output_dict, prefix='test')

        self.log_dict(log_dict)
        return loss

    def compute_stats(self, output_dict, prefix):
        loss_lattice_init = output_dict['loss_lattice_init']
        loss_coord = output_dict['loss_coord']
        loss_rdf = output_dict['loss_rdf']
        loss = output_dict['loss']

        log_dict = {
            f'{prefix}_loss': loss,
            f'{prefix}_lattice_init_loss': loss_lattice_init,
            f'{prefix}_coord_loss': loss_coord,
            f'{prefix}_rdf_loss': loss_rdf,
        }

        return log_dict, loss
