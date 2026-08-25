"""SEE-Net decoder with a GemNet-inspired local Cartesian GNN layer.

SEE-Net keeps the scalable virtual-node hierarchy from ``vcspnet_cart``:

* real-atom local radius graph,
* atom-to-virtual-node 2x2x2 interpolation links,
* metric-aware virtual-node attention.

Only the local MPNN layer is replaced.  The new layer uses local Cartesian
edge distances, directions, and lightweight angular context.  It is
GemNet-inspired rather than a line-for-line GemNetT port, so it keeps the same
forward interface as VCSPNet and can be used by the existing two-stage flow
modules without changing training or evaluation code.
"""

import torch
import torch.nn as nn
from torch_scatter import scatter

from src.pl_modules.vcspnet_cart import CSPNetVirtual as VCSPNetCartVirtual


class GemNetCartesianLayer(nn.Module):
    """Local Cartesian geometric message passing.

    The layer intentionally uses only local, metric-space features:

    * PBC Cartesian edge length,
    * PBC Cartesian unit direction,
    * radial basis over Angstrom distances,
    * local angular context from neighboring edge directions.

    It preserves VCSPNet's heterogeneous aggregation between real-atom edges
    and atom-vnode interpolation edges.
    """

    def __init__(
        self,
        hidden_dim=128,
        act_fn=nn.SiLU(),
        ln=False,
        dist_rbf=None,
        angular_dim=64,
    ):
        super().__init__()
        if dist_rbf is None:
            raise ValueError("GemNetCartesianLayer requires a Cartesian distance RBF.")

        self.dist_rbf = dist_rbf
        self.ln = bool(ln)
        self.angular_dim = int(angular_dim)
        if self.angular_dim <= 0:
            raise ValueError(f"angular_dim must be positive, got {angular_dim}")

        if self.ln:
            self.layer_norm = nn.LayerNorm(hidden_dim)

        rbf_dim = dist_rbf.n_rbf
        geom_dim = rbf_dim + 3 * rbf_dim + self.angular_dim
        edge_input_dim = 2 * hidden_dim + geom_dim

        self.angular_mlp = nn.Sequential(
            nn.Linear(2 + 6, self.angular_dim),
            act_fn,
            nn.Linear(self.angular_dim, self.angular_dim),
            act_fn,
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
        )
        self.edge_update = nn.Sequential(
            nn.Linear(3 * hidden_dim + rbf_dim + self.angular_dim, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn,
        )

        self.w_real = nn.Parameter(torch.tensor(1.0))
        self.w_vnode = nn.Parameter(torch.tensor(1.0))

    @staticmethod
    def _weighted_mean(values, index, weight, dim_size):
        weighted = values * weight.unsqueeze(-1)
        total = scatter(weighted, index, dim=0, reduce="sum", dim_size=dim_size)
        denom = scatter(weight.unsqueeze(-1), index, dim=0, reduce="sum", dim_size=dim_size)
        return total / (denom + 1e-8)

    def _local_angular_features(self, unit_vec, edge_index, edge_weight, num_nodes):
        src, dst = edge_index
        # Outgoing local orientation around the source and incoming orientation
        # around the destination.  This is an O(E) angular summary, not an
        # explicit O(E * neighbors) triplet enumeration.
        src_moment = self._weighted_mean(unit_vec, src, edge_weight, num_nodes)
        dst_moment = self._weighted_mean(-unit_vec, dst, edge_weight, num_nodes)

        src_ctx = src_moment[src]
        dst_ctx = dst_moment[dst]
        cos_src = (unit_vec * src_ctx).sum(dim=-1, keepdim=True)
        cos_dst = ((-unit_vec) * dst_ctx).sum(dim=-1, keepdim=True)
        angle_raw = torch.cat([cos_src, cos_dst, src_ctx, dst_ctx], dim=-1)
        return self.angular_mlp(angle_raw)

    def edge_model(self, node_features, lattices, edge_index, edge2graph, frac_diff, edge_weight):
        src, dst = edge_index
        hi = node_features[src]
        hj = node_features[dst]

        cart_diff = torch.einsum("ei,eij->ej", frac_diff, lattices[edge2graph])
        dist = cart_diff.norm(dim=-1)
        unit_vec = cart_diff / (dist.unsqueeze(-1) + 1e-8)
        rbf = self.dist_rbf(dist)
        dir_feat = (unit_vec.unsqueeze(-1) * rbf.unsqueeze(1)).reshape(rbf.shape[0], -1)

        angular = self._local_angular_features(
            unit_vec=unit_vec,
            edge_index=edge_index,
            edge_weight=edge_weight,
            num_nodes=node_features.shape[0],
        )
        geom = torch.cat([rbf, dir_feat, angular], dim=-1)

        edge_feat = self.edge_mlp(torch.cat([hi, hj, geom], dim=-1))

        src_ctx = scatter(edge_feat, src, dim=0, reduce="mean", dim_size=node_features.shape[0])
        dst_ctx = scatter(edge_feat, dst, dim=0, reduce="mean", dim_size=node_features.shape[0])
        edge_update = self.edge_update(
            torch.cat([edge_feat, src_ctx[src], dst_ctx[dst], rbf, angular], dim=-1)
        )
        return edge_feat + edge_update

    def node_model(self, node_features, edge_features, edge_index, edge_type, edge_weight):
        num_nodes = node_features.shape[0]
        src = edge_index[0]

        aa_mask = edge_type == 0
        av_mask = edge_type == 1

        agg_real = scatter(
            edge_features[aa_mask],
            src[aa_mask],
            dim=0,
            reduce="mean",
            dim_size=num_nodes,
        )

        if av_mask.any():
            av_weight = edge_weight[av_mask].unsqueeze(-1)
            weighted_feat = edge_features[av_mask] * av_weight
            weight_sum = scatter(
                av_weight,
                src[av_mask],
                dim=0,
                reduce="sum",
                dim_size=num_nodes,
            )
            agg_vnode = scatter(
                weighted_feat,
                src[av_mask],
                dim=0,
                reduce="sum",
                dim_size=num_nodes,
            ) / (weight_sum + 1e-8)
        else:
            agg_vnode = torch.zeros_like(agg_real)

        agg = self.w_real * agg_real + self.w_vnode * agg_vnode
        return self.node_mlp(torch.cat([node_features, agg], dim=-1))

    def forward(
        self,
        node_features,
        frac_coords,
        lattices,
        edge_index,
        edge2graph,
        frac_diff=None,
        num_atoms=None,
        edge_type=None,
        edge_weight=None,
    ):
        del frac_coords, num_atoms
        if frac_diff is None:
            raise ValueError("GemNetCartesianLayer requires precomputed PBC frac_diff.")
        if edge_type is None:
            edge_type = torch.zeros(edge_index.shape[1], dtype=torch.long, device=edge_index.device)
        if edge_weight is None:
            edge_weight = torch.ones(edge_index.shape[1], dtype=node_features.dtype, device=edge_index.device)

        node_input = node_features
        if self.ln:
            node_features = self.layer_norm(node_features)

        edge_features = self.edge_model(
            node_features=node_features,
            lattices=lattices,
            edge_index=edge_index,
            edge2graph=edge2graph,
            frac_diff=frac_diff,
            edge_weight=edge_weight.to(dtype=node_features.dtype),
        )
        node_update = self.node_model(
            node_features=node_features,
            edge_features=edge_features,
            edge_index=edge_index,
            edge_type=edge_type,
            edge_weight=edge_weight.to(dtype=node_features.dtype),
        )
        return node_input + node_update


class CSPNetVirtual(VCSPNetCartVirtual):
    """VCSPNet-Cart with GemNet-inspired local Cartesian layers."""

    def __init__(self, *args, gemnet_angular_dim=64, **kwargs):
        super().__init__(*args, **kwargs)
        self.gemnet_angular_dim = int(gemnet_angular_dim)

        for i in range(self.num_layers):
            self.add_module(
                "csp_layer_%d" % i,
                GemNetCartesianLayer(
                    hidden_dim=self.hidden_dim,
                    act_fn=self.act_fn,
                    ln=self.ln,
                    dist_rbf=self.dist_rbf,
                    angular_dim=self.gemnet_angular_dim,
                ),
            )
