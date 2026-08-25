"""Two-stage flow with local Cartesian OT coordinate-velocity supervision.

This module reuses the training and sampling logic from ``flow_two_stage_ot``
and only localizes the per-graph/per-species Hungarian matching. Candidate
matching edges are kept when their PBC Cartesian distance is below a fixed
cutoff or when they are among the nearest top-k fallback edges. Non-candidate
edges receive a large finite penalty so the assignment remains feasible.
"""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from src.pl_modules.flow_two_stage_ot import (
    CSPFlow as GlobalOTCSPFlow,
    _minimal_image_frac_diff,
)


class CSPFlow(GlobalOTCSPFlow):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.local_ot_rc = float(self.hparams.get("local_ot_rc", 6.0))
        self.local_ot_topk = int(self.hparams.get("local_ot_topk", 8))
        self.local_ot_large_penalty = float(
            self.hparams.get("local_ot_large_penalty", 1.0e4)
        )

        if self.local_ot_rc <= 0:
            raise ValueError(f"local_ot_rc must be positive, got {self.local_ot_rc}")
        if self.local_ot_topk < 1:
            raise ValueError(f"local_ot_topk must be >= 1, got {self.local_ot_topk}")
        if self.local_ot_large_penalty <= 0:
            raise ValueError(
                "local_ot_large_penalty must be positive, "
                f"got {self.local_ot_large_penalty}"
            )
        if self.match_space != "cartesian":
            raise ValueError(
                "flow_local_ot currently expects match_space='cartesian' because "
                "local_ot_rc is measured in Angstrom."
            )

    def _local_candidate_mask(self, cost):
        """Return cutoff candidates plus row/column top-k fallback candidates."""
        n_rows, n_cols = cost.shape
        cutoff_mask = cost <= self.local_ot_rc ** 2

        k_row = min(self.local_ot_topk, n_cols)
        row_topk = torch.zeros_like(cutoff_mask, dtype=torch.bool)
        row_idx = torch.topk(cost, k=k_row, dim=1, largest=False).indices
        row_topk.scatter_(1, row_idx, True)

        k_col = min(self.local_ot_topk, n_rows)
        col_topk = torch.zeros_like(cutoff_mask, dtype=torch.bool)
        col_idx = torch.topk(cost, k=k_col, dim=0, largest=False).indices
        col_topk.scatter_(0, col_idx, True)

        return cutoff_mask | row_topk | col_topk

    @torch.no_grad()
    def species_match_frac_coords(self, rand_f, frac_coords, atom_types, num_atoms, lattices):
        """Match same-species random points to GT sites with local candidates."""
        if self.match_backend == "fixed":
            return frac_coords.detach()
        if self.match_backend != "local_hungarian":
            raise ValueError(f"Unsupported match_backend for local OT: {self.match_backend}")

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
                cart = torch.einsum("ijk,kl->ijl", diff, graph_lattice)
                cost = (cart ** 2).sum(dim=-1)

                candidate = self._local_candidate_mask(cost)
                local_cost = cost + (~candidate).to(cost.dtype) * self.local_ot_large_penalty

                row_ind, col_ind = linear_sum_assignment(local_cost.numpy())
                if not np.array_equal(row_ind, np.arange(len(row_ind))):
                    order = np.argsort(row_ind)
                    row_ind = row_ind[order]
                    col_ind = col_ind[order]

                matched[global_idx.to(device)] = frac_coords[global_idx[col_ind].to(device)]

            start = end

        return matched.to(device=device, dtype=dtype)
