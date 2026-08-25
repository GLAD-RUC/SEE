"""
CSPNet with Virtual Nodes (v4.4).

Key changes vs v3:
  - Vnode-vnode fully-connected edges replaced by per-layer multi-head
    self-attention (VNodeAttention), reducing O(V^2) to O(V) complexity
  - CSPLayer aggregation uses learnable weights (w_real, w_vnode) to
    separately weight messages from real atoms vs virtual nodes
  - Atom-atom and atom-vnode MPNN edges unchanged
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import math
from torch_scatter import scatter

from src.common.data_utils import (
    lattice_params_to_matrix_torch, get_pbc_distances,
    radius_graph_pbc, radius_graph_pbc_minimum_image,
    frac_to_cart_coords, repeat_blocks,
)

MAX_ATOMIC_NUM = 100


# ---------------------------------------------------------------------------
# Reuse SinusoidsEmbedding and CSPLayer from cspnet.py
# ---------------------------------------------------------------------------

class SinusoidsEmbedding(nn.Module):
    def __init__(self, n_frequencies=10, n_space=3):
        super().__init__()
        self.n_frequencies = n_frequencies
        self.n_space = n_space
        self.frequencies = 2 * math.pi * torch.arange(self.n_frequencies)
        self.dim = self.n_frequencies * 2 * self.n_space

    def forward(self, x):
        emb = x.unsqueeze(-1) * self.frequencies[None, None, :].to(x.device)
        emb = emb.reshape(-1, self.n_frequencies * self.n_space)
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class GaussianRBF(nn.Module):
    """Gaussian radial basis functions for scalar Cartesian edge distances.

    Centers are evenly spaced in [0, cutoff], width = spacing between centers.
    Output dim = n_rbf.
    """

    def __init__(self, n_rbf=64, cutoff=6.0):
        super().__init__()
        self.n_rbf = n_rbf
        self.cutoff = cutoff
        centers = torch.linspace(0.0, cutoff, n_rbf)
        self.register_buffer('centers', centers)
        self.width = (cutoff / (n_rbf - 1)) ** 2

    def forward(self, d):
        """d: Tensor [E], scalar distances in Angstroms. Returns [E, n_rbf]."""
        return torch.exp(-((d.unsqueeze(-1) - self.centers) ** 2) / self.width)


class EnergyRBF(nn.Module):
    """Gaussian RBF encoding for standardized scalar energy conditions."""

    def __init__(self, n_rbf=64, rbf_min=-3.0, rbf_max=3.0, clamp=True):
        super().__init__()
        if n_rbf < 1:
            raise ValueError(f"n_rbf must be positive, got {n_rbf}")
        if rbf_max <= rbf_min:
            raise ValueError(f"rbf_max must be greater than rbf_min, got {rbf_max} <= {rbf_min}")
        self.n_rbf = int(n_rbf)
        self.rbf_min = float(rbf_min)
        self.rbf_max = float(rbf_max)
        self.clamp = bool(clamp)
        centers = torch.linspace(self.rbf_min, self.rbf_max, self.n_rbf)
        self.register_buffer('centers', centers)
        spacing = (self.rbf_max - self.rbf_min) / max(self.n_rbf - 1, 1)
        self.width = spacing ** 2

    def forward(self, energy):
        if energy.dim() == 1:
            energy = energy[:, None]
        if energy.size(-1) != 1:
            raise ValueError(
                f"EnergyRBF expects scalar conditions with shape [B, 1], got {tuple(energy.shape)}"
            )
        energy = energy[..., 0]
        if self.clamp:
            energy = energy.clamp(self.rbf_min, self.rbf_max)
        return torch.exp(-((energy.unsqueeze(-1) - self.centers) ** 2) / self.width)


class CSPLayer(nn.Module):
    """Message passing layer for cspnet."""

    def __init__(self, hidden_dim=128, act_fn=nn.SiLU(), dis_emb=None, ln=False, ip=True,
                 represent_num_atoms=False, represent_angle_edge_to_lattice=False,
                 dist_rbf=None):
        super(CSPLayer, self).__init__()
        self.dist_rbf = dist_rbf
        self.represent_angle_edge_to_lattice = represent_angle_edge_to_lattice

        # edge_mlp input: hi + hj + RBF(d)[n_rbf] + unit_vec*RBF(d)[3*n_rbf] + [unit_dots(3)]
        # Removed (not scale-invariant): lattice_ips(9), dis_emb(frac_diff), num_atoms_rep
        edge_input_dim = hidden_dim * 2
        if dist_rbf is not None:
            edge_input_dim += dist_rbf.n_rbf          # scalar distance
            edge_input_dim += 3 * dist_rbf.n_rbf      # directional: unit_vec * RBF
        if represent_angle_edge_to_lattice:
            edge_input_dim += 3

        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_input_dim, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn)
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            act_fn,
            nn.Linear(hidden_dim, hidden_dim),
            act_fn)
        self.ln = ln
        if self.ln:
            self.layer_norm = nn.LayerNorm(hidden_dim)

        # Learnable weights for heterogeneous message aggregation
        self.w_real = nn.Parameter(torch.tensor(1.0))
        self.w_vnode = nn.Parameter(torch.tensor(1.0))

    def edge_model(self, node_features, frac_coords, lattices, edge_index, edge2graph,
                   frac_diff=None, num_atoms=None):
        hi, hj = node_features[edge_index[0]], node_features[edge_index[1]]
        if frac_diff is None:
            xi, xj = frac_coords[edge_index[0]], frac_coords[edge_index[1]]
            frac_diff = (xj - xi) % 1.

        edge_features = []

        # unit_dots: normalized L^T L @ frac_diff (edge direction relative to lattice)
        if self.represent_angle_edge_to_lattice:
            lattice_ips = lattices @ lattices.transpose(-1, -2)  # [B, 3, 3]
            dots = torch.einsum('bij,ej->ei', lattice_ips[edge2graph], frac_diff)  # [E, 3]
            unit_dots = dots / (dots.norm(dim=-1, keepdim=True) + 1e-8)
            edge_features.append(unit_dots)

        # Scale-invariant Cartesian distance features (replaces frac_diff sin-emb and L L^T)
        if self.dist_rbf is not None:
            cart_diff = torch.einsum('ei,eij->ej', frac_diff, lattices[edge2graph])  # [E, 3]
            d = cart_diff.norm(dim=-1)  # [E]
            unit_vec = cart_diff / (d.unsqueeze(-1) + 1e-8)  # [E, 3], scale-invariant direction
            rbf = self.dist_rbf(d)  # [E, n_rbf]
            dir_feat = (unit_vec.unsqueeze(-1) * rbf.unsqueeze(1)).reshape(rbf.shape[0], -1)  # [E, 3*n_rbf]
            edge_features.extend([rbf, dir_feat])

        edge_features.extend([hi, hj])

        return self.edge_mlp(torch.cat(edge_features, dim=1))

    def node_model(self, node_features, edge_features, edge_index, edge_type=None, edge_weight=None):
        N = node_features.shape[0]
        if edge_type is not None:
            # Separate aggregation for real-atom edges (type 0) and vnode edges (type 1)
            aa_mask = (edge_type == 0)
            av_mask = (edge_type == 1)
            agg_real = scatter(edge_features[aa_mask], edge_index[0][aa_mask],
                               dim=0, reduce='mean', dim_size=N)
            # Weighted aggregation for atom-vnode edges using trilinear B-spline weights
            if edge_weight is not None:
                av_weight = edge_weight[av_mask].unsqueeze(-1)  # [E_av, 1]
                weighted_feat = edge_features[av_mask] * av_weight
                weight_sum = scatter(av_weight, edge_index[0][av_mask],
                                     dim=0, reduce='sum', dim_size=N) + 1e-8
                agg_vnode = scatter(weighted_feat, edge_index[0][av_mask],
                                    dim=0, reduce='sum', dim_size=N) / weight_sum
            else:
                agg_vnode = scatter(edge_features[av_mask], edge_index[0][av_mask],
                                    dim=0, reduce='mean', dim_size=N)
            agg = self.w_real * agg_real + self.w_vnode * agg_vnode
        else:
            agg = scatter(edge_features, edge_index[0], dim=0, reduce='mean', dim_size=N)
        agg = torch.cat([node_features, agg], dim=1)
        out = self.node_mlp(agg)
        return out

    def forward(self, node_features, frac_coords, lattices, edge_index, edge2graph,
                frac_diff=None, num_atoms=None, edge_type=None, edge_weight=None):
        node_input = node_features
        if self.ln:
            node_features = self.layer_norm(node_input)
        edge_features = self.edge_model(node_features, frac_coords, lattices, edge_index, edge2graph,
                                        frac_diff, num_atoms)
        node_output = self.node_model(node_features, edge_features, edge_index,
                                      edge_type=edge_type, edge_weight=edge_weight)
        return node_input + node_output


# ---------------------------------------------------------------------------
# Virtual node self-attention (replaces vnode-vnode fully-connected edges)
# ---------------------------------------------------------------------------

class VNodeAttention(nn.Module):
    """Multi-head self-attention among virtual nodes (per graph).

    Uses PyTorch's scaled_dot_product_attention (SDPA) which automatically
    dispatches to Flash Attention / Memory-Efficient kernels for O(V) memory
    and fused computation.  Variable-length sequences are handled via
    padding + causal-free attention mask.

    Falls back to xformers memory_efficient_attention if available.
    """

    def __init__(
        self,
        hidden_dim=128,
        n_heads=4,
        temperature=1.0,
        attn_dropout=0.0,
        proj_dropout=0.0,
        cart_rbf_n=64,
        cart_rbf_cutoff=6.0,
        use_frac_rel_bias=True,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"attention temperature must be positive, got {temperature}")
        if not 0.0 <= attn_dropout < 1.0:
            raise ValueError(f"attn_dropout must be in [0, 1), got {attn_dropout}")
        if not 0.0 <= proj_dropout < 1.0:
            raise ValueError(f"proj_dropout must be in [0, 1), got {proj_dropout}")
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.temperature = float(temperature)
        self.attn_dropout = float(attn_dropout)
        self.use_frac_rel_bias = bool(use_frac_rel_bias)

        self.q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm = nn.LayerNorm(hidden_dim)
        self.proj_dropout = nn.Dropout(proj_dropout)

        # Relative position bias: pairwise frac_diff -> per-head additive logit bias.
        self.rel_pe_dim = 8  # d_per_dim for pairwise PE; total input dim = 3 * 8 = 24
        self.rel_bias_proj = nn.Linear(3 * self.rel_pe_dim, n_heads, bias=False)
        nn.init.zeros_(self.rel_bias_proj.weight)

        # Metric-aware vnode-vnode bias.  This is the only intended difference
        # from vcspnet.py: vnode attention can directly see Angstrom distances.
        self.cart_dist_rbf = GaussianRBF(n_rbf=cart_rbf_n, cutoff=cart_rbf_cutoff)
        self.cart_bias_proj = nn.Linear(cart_rbf_n, n_heads, bias=False)
        nn.init.zeros_(self.cart_bias_proj.weight)

        # Check for xformers availability
        self._use_xformers = False
        try:
            from xformers.ops import memory_efficient_attention
            self._use_xformers = True
            self._xformers_attn = memory_efficient_attention
        except ImportError:
            pass

    def forward(self, vnode_feat, num_vnodes, vnode_frac, lattices):
        """
        Parameters
        ----------
        vnode_feat  : Tensor [total_vnodes, hidden_dim]
        num_vnodes  : Tensor [B], number of vnodes per graph
        vnode_frac  : Tensor [total_vnodes, 3], fractional coords for relative PE
        lattices    : Tensor [B, 3, 3], lattice matrices for Cartesian distances

        Returns
        -------
        out : Tensor [total_vnodes, hidden_dim]
        """
        device = vnode_feat.device
        dtype = vnode_feat.dtype
        B = num_vnodes.shape[0]
        h, dh = self.n_heads, self.head_dim
        max_V = num_vnodes.max().item()

        # Project Q, K, V
        q_flat = self.q(vnode_feat)  # [total_V, hidden_dim]
        k_flat = self.k(vnode_feat)
        v_flat = self.v(vnode_feat)

        # Pad variable-length sequences into dense [B, max_V, hidden_dim]
        q_dense = torch.zeros(B, max_V, self.hidden_dim, device=device, dtype=dtype)
        k_dense = torch.zeros_like(q_dense)
        v_dense = torch.zeros_like(q_dense)

        offsets = torch.zeros(B + 1, dtype=torch.long, device=device)
        offsets[1:] = num_vnodes.cumsum(0)
        frac_dense = torch.zeros(B, max_V, 3, device=device, dtype=dtype)
        for b in range(B):
            n = num_vnodes[b].item()
            start = offsets[b].item()
            q_dense[b, :n] = q_flat[start:start + n]
            k_dense[b, :n] = k_flat[start:start + n]
            v_dense[b, :n] = v_flat[start:start + n]
            frac_dense[b, :n] = vnode_frac[start:start + n].to(dtype)

        # Pairwise relative positions with PBC minimum image [B, max_V, max_V, 3]
        delta = frac_dense[:, None, :, :] - frac_dense[:, :, None, :]
        delta = delta - delta.round()

        # Encode and project to per-head additive bias [B, h, max_V, max_V].
        rel_bias = torch.zeros(B, h, max_V, max_V, device=device, dtype=dtype)
        if self.use_frac_rel_bias:
            rel_pe = periodic_pe_3d(delta.reshape(-1, 3), d_per_dim=self.rel_pe_dim)
            frac_bias = self.rel_bias_proj(rel_pe).reshape(B, max_V, max_V, h)
            rel_bias = rel_bias + frac_bias.permute(0, 3, 1, 2)

        cart_delta = torch.einsum('bijd,bdc->bijc', delta.to(lattices.dtype), lattices)
        cart_dist = cart_delta.norm(dim=-1)
        cart_rbf = self.cart_dist_rbf(cart_dist.reshape(-1)).to(dtype)
        cart_bias = self.cart_bias_proj(cart_rbf).reshape(B, max_V, max_V, h)
        rel_bias = rel_bias + cart_bias.permute(0, 3, 1, 2)

        # Reshape to multi-head: [B, seq_len, n_heads, d_head]
        q_dense = q_dense.view(B, max_V, h, dh)
        k_dense = k_dense.view(B, max_V, h, dh)
        v_dense = v_dense.view(B, max_V, h, dh)

        # Build padding mask: True for valid positions
        seq_idx = torch.arange(max_V, device=device).unsqueeze(0)  # [1, max_V]
        valid_mask = seq_idx < num_vnodes.unsqueeze(1)              # [B, max_V]

        if self._use_xformers:
            # xformers: attn_bias [B, n_heads, max_V, max_V], -inf for padding + rel bias
            attn_bias = torch.zeros(B, 1, max_V, max_V, device=device, dtype=dtype)
            key_mask = valid_mask[:, None, None, :]  # [B, 1, 1, max_V]
            attn_bias = attn_bias.masked_fill(~key_mask, float('-inf'))
            attn_bias = attn_bias.expand(-1, h, -1, -1) + rel_bias

            out_dense = self._xformers_attn(
                query=q_dense / self.temperature, key=k_dense, value=v_dense,
                attn_bias=attn_bias,
                p=self.attn_dropout if self.training else 0.0,
            )  # [B, max_V, n_heads, d_head]
        else:
            # PyTorch SDPA: expects [B, n_heads, seq_len, d_head]
            q_sdpa = q_dense.transpose(1, 2)  # [B, h, max_V, dh]
            k_sdpa = k_dense.transpose(1, 2)
            v_sdpa = v_dense.transpose(1, 2)

            # Float additive mask: -inf for padding positions, plus relative bias
            attn_mask = torch.zeros(B, 1, max_V, max_V, device=device, dtype=dtype)
            attn_mask = attn_mask.masked_fill(~valid_mask[:, None, None, :], float('-inf'))
            attn_mask = attn_mask.expand(-1, h, -1, -1) + rel_bias  # [B, h, max_V, max_V]

            out_sdpa = F.scaled_dot_product_attention(
                q_sdpa, k_sdpa, v_sdpa,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout if self.training else 0.0,
                scale=(self.head_dim ** -0.5) / self.temperature,
            )  # [B, h, max_V, dh]
            out_dense = out_sdpa.transpose(1, 2)  # [B, max_V, h, dh]

        out_dense = out_dense.reshape(B, max_V, self.hidden_dim)

        # Unpad back to flat [total_V, hidden_dim]
        out_flat = torch.zeros_like(vnode_feat)
        for b in range(B):
            n = num_vnodes[b].item()
            start = offsets[b].item()
            out_flat[start:start + n] = out_dense[b, :n]

        out = self.proj_dropout(self.out_proj(out_flat))
        return self.norm(vnode_feat + out)


# ---------------------------------------------------------------------------
# Virtual node grid utilities
# ---------------------------------------------------------------------------

def periodic_pe_3d(frac_coords, d_per_dim=16):
    """Periodic positional encoding for 3D fractional coordinates.

    Uses integer harmonics so that PE(0) == PE(1) (PBC-compatible).

    Parameters
    ----------
    frac_coords : Tensor [N, 3], values in [0, 1)
    d_per_dim   : int, embedding dim per spatial dimension (must be even)

    Returns
    -------
    pe : Tensor [N, 3 * d_per_dim]
    """
    k = torch.arange(1, d_per_dim // 2 + 1, dtype=frac_coords.dtype,
                      device=frac_coords.device)  # [d_per_dim//2]
    pe_list = []
    for dim in range(3):
        # angles: [N, d_per_dim//2]
        angles = 2 * math.pi * k.unsqueeze(0) * frac_coords[:, dim:dim+1]
        pe_list.append(torch.sin(angles))
        pe_list.append(torch.cos(angles))
    return torch.cat(pe_list, dim=-1)  # [N, 3 * d_per_dim]


def make_vnode_grid(lengths, target_spacing=8.0):
    """
    Compute per-sample virtual node grid sizes from lattice lengths.

    Parameters
    ----------
    lengths : Tensor [B, 3]
        Lattice vector lengths (a, b, c) in Angstroms.
    target_spacing : float
        Target spacing between virtual nodes (Angstroms).

    Returns
    -------
    grid_sizes : list[tuple[int,int,int]], length B
    num_vnodes : Tensor [B], number of virtual nodes per sample
    all_frac_coords : Tensor [total_vnodes, 3], fractional coordinates
    """
    B = lengths.shape[0]
    grid_sizes = []
    frac_list = []
    counts = []

    for b in range(B):
        lx, ly, lz = lengths[b].tolist()
        nx = max(1, round(lx / target_spacing))
        ny = max(1, round(ly / target_spacing))
        nz = max(1, round(lz / target_spacing))
        grid_sizes.append((nx, ny, nz))
        nv = nx * ny * nz
        counts.append(nv)

        # fractional coordinates at grid centres
        gx = (torch.arange(nx, dtype=torch.float32) + 0.5) / nx
        gy = (torch.arange(ny, dtype=torch.float32) + 0.5) / ny
        gz = (torch.arange(nz, dtype=torch.float32) + 0.5) / nz
        grid = torch.stack(torch.meshgrid(gx, gy, gz, indexing='ij'), dim=-1)
        frac_list.append(grid.reshape(-1, 3))

    all_frac_coords = torch.cat(frac_list, dim=0).to(lengths.device)
    num_vnodes = torch.tensor(counts, dtype=torch.long, device=lengths.device)
    return grid_sizes, num_vnodes, all_frac_coords


# ---------------------------------------------------------------------------
# Lightweight lattice predictor from composition
# ---------------------------------------------------------------------------

class LatticePredictor(nn.Module):
    """Single-step lattice prediction from composition and optional condition.

    Follows CDVAE's explicit scaling strategy: MLP predicts a normalized
    (per-atom) lattice, then scales by num_atoms^(1/3).  When enabled, a
    scalar condition such as energy_per_atom is appended to composition via
    an RBF embedding so density/lattice can depend on intensive conditions.
    """

    def __init__(
        self,
        max_atoms=100,
        hidden_dim=256,
        use_condition=False,
        cond_emb_dim=64,
        cond_rbf_min=-3.0,
        cond_rbf_max=3.0,
        cond_rbf_clamp=True,
    ):
        super().__init__()
        self.max_atoms = max_atoms
        self.use_condition = bool(use_condition)
        input_dim = max_atoms
        if self.use_condition:
            if cond_emb_dim <= 0:
                raise ValueError(
                    f"cond_emb_dim must be positive when lattice conditioning is enabled, got {cond_emb_dim}"
                )
            self.cond_rbf = EnergyRBF(
                n_rbf=cond_emb_dim,
                rbf_min=cond_rbf_min,
                rbf_max=cond_rbf_max,
                clamp=cond_rbf_clamp,
            )
            input_dim += cond_emb_dim
        else:
            self.cond_rbf = None
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 9),  # 3x3 normalized lattice matrix
        )

    def forward(self, atom_types, num_atoms, node2graph, cond=None):
        """
        Predict lattice matrix from composition and optional scalar condition.

        Parameters
        ----------
        atom_types : Tensor [N]  (1-indexed atomic numbers)
        num_atoms  : Tensor [B]
        node2graph : Tensor [N]
        cond       : Optional Tensor [B] or [B, 1]

        Returns
        -------
        lattice : Tensor [B, 3, 3]
        """
        B = num_atoms.shape[0]
        one_hot = F.one_hot(atom_types - 1, num_classes=self.max_atoms).float()
        comp = scatter(one_hot, node2graph, dim=0, reduce='mean', dim_size=B)
        lattice_inputs = [comp]
        if self.use_condition:
            if cond is None:
                raise ValueError("cond is required when lattice predictor conditioning is enabled")
            if cond.dim() == 1:
                cond = cond[:, None]
            if cond.shape[0] != B:
                raise ValueError(
                    f"lattice cond batch size must match num_atoms: got {cond.shape[0]} and {B}"
                )
            cond = cond.to(device=comp.device, dtype=comp.dtype)
            lattice_inputs.append(self.cond_rbf(cond))
        lattice_input = torch.cat(lattice_inputs, dim=-1)
        # MLP predicts normalized lattice (composition-dependent, size-independent)
        norm_lattice = self.mlp(lattice_input).view(B, 3, 3)
        # Explicit scaling: lattice lengths ~ num_atoms^(1/3)
        scale = num_atoms.float().pow(1.0 / 3.0).view(B, 1, 1)
        return norm_lattice * scale


# ---------------------------------------------------------------------------
# Main model: CSPNet with Virtual Nodes (GNN-based)
# ---------------------------------------------------------------------------

class CSPNetVirtual(nn.Module):
    """
    CSPNet augmented with virtual nodes for scalable global communication.

    Virtual nodes are inserted into the atom graph as additional nodes with
    learnable type embeddings.  Atom-atom and atom-vnode edges use MPNN
    message passing (CSPLayer) with learnable weights (w_real, w_vnode).
    Vnode-vnode communication uses per-layer multi-head self-attention,
    replacing the previous O(V^2) fully-connected edges.

    The number of virtual nodes is determined dynamically from the lattice
    size: grid_per_axis = max(1, round(L_i / target_spacing)).
    """

    def __init__(
        self,
        hidden_dim=128,
        latent_dim=256,
        num_layers=4,
        max_atoms=100,
        act_fn='silu',
        dis_emb='sin',
        num_freqs=10,
        edge_style='fc',
        cutoff=6.0,
        max_neighbors=20,
        atom_graph_mode='pbc27',
        ln=False,
        ip=True,
        smooth=False,
        pred_type=False,
        pred_scalar=False,
        # conditional input parameters
        use_condition=False,
        cond_dim=0,
        cond_emb_dim=64,
        cond_rbf_min=-3.0,
        cond_rbf_max=3.0,
        cond_rbf_clamp=True,
        lattice_use_condition=False,
        lattice_cond_emb_dim=0,
        # virtual-node parameters
        target_spacing=8.0,
        attn_temperature=1.0,
        attn_dropout=0.0,
        proj_dropout=0.0,
        cart_attn_rbf_n=64,
        cart_attn_cutoff=None,
        cart_attn_use_frac_bias=True,
    ):
        super(CSPNetVirtual, self).__init__()

        self.ip = ip
        self.smooth = smooth
        self.hidden_dim = hidden_dim
        self.target_spacing = target_spacing
        self.attn_temperature = attn_temperature
        self.attn_dropout = attn_dropout
        self.proj_dropout = proj_dropout
        self.cart_attn_rbf_n = int(cart_attn_rbf_n)
        self.cart_attn_cutoff = float(cutoff if cart_attn_cutoff is None else cart_attn_cutoff)
        self.cart_attn_use_frac_bias = bool(cart_attn_use_frac_bias)
        self.use_condition = bool(use_condition)
        self.cond_dim = int(cond_dim)
        self.cond_emb_dim = int(cond_emb_dim)
        if self.use_condition:
            if self.cond_dim != 1:
                raise ValueError(
                    f"CSPNetVirtual currently supports scalar energy conditions only; got cond_dim={self.cond_dim}"
                )
            if self.cond_emb_dim <= 0:
                raise ValueError(f"cond_emb_dim must be positive when use_condition=True, got {self.cond_emb_dim}")
        if atom_graph_mode not in {'pbc27', 'mic'}:
            raise ValueError(f"atom_graph_mode must be 'pbc27' or 'mic', got {atom_graph_mode}")
        self.atom_graph_mode = atom_graph_mode

        # ---- atom embedding ----
        if self.smooth:
            self.node_embedding = nn.Linear(max_atoms, hidden_dim)
        else:
            self.node_embedding = nn.Embedding(max_atoms, hidden_dim)
        atom_latent_input_dim = hidden_dim + latent_dim
        if self.use_condition:
            self.energy_rbf = EnergyRBF(
                n_rbf=self.cond_emb_dim,
                rbf_min=cond_rbf_min,
                rbf_max=cond_rbf_max,
                clamp=cond_rbf_clamp,
            )
            atom_latent_input_dim += self.cond_emb_dim
            self.atom_latent_emb = nn.Sequential(
                nn.Linear(atom_latent_input_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
        else:
            self.energy_rbf = None
            self.atom_latent_emb = nn.Linear(atom_latent_input_dim, hidden_dim)

        # ---- lattice predictor ----
        self.lattice_use_condition = bool(lattice_use_condition)
        lattice_cond_emb_dim = int(lattice_cond_emb_dim) if int(lattice_cond_emb_dim) > 0 else self.cond_emb_dim
        self.lattice_pred = LatticePredictor(
            max_atoms,
            hidden_dim=256,
            use_condition=self.lattice_use_condition,
            cond_emb_dim=lattice_cond_emb_dim,
            cond_rbf_min=cond_rbf_min,
            cond_rbf_max=cond_rbf_max,
            cond_rbf_clamp=cond_rbf_clamp,
        )

        # ---- virtual node embedding ----
        self.vnode_type_emb = nn.Parameter(torch.randn(hidden_dim) * 0.02)
        self.vnode_pe_dim = 16  # d_per_dim for periodic PE, total = 3 * 16 = 48
        self.vnode_pe_proj = nn.Linear(3 * self.vnode_pe_dim, hidden_dim)
        self.vnode_latent_emb = nn.Linear(hidden_dim + latent_dim, hidden_dim)

        if act_fn == 'silu':
            self.act_fn = nn.SiLU()
        if dis_emb == 'sin':
            self.dis_emb = SinusoidsEmbedding(n_frequencies=num_freqs)
        elif dis_emb == 'none':
            self.dis_emb = None

        # ---- Gaussian RBF for scalar Cartesian edge distance ----
        self.dist_rbf = GaussianRBF(n_rbf=64, cutoff=cutoff)

        # ---- CSP layers + per-layer vnode attention ----
        for i in range(num_layers):
            self.add_module(
                "csp_layer_%d" % i,
                CSPLayer(hidden_dim, self.act_fn, self.dis_emb, ln=ln, ip=ip,
                         represent_num_atoms=False,
                         represent_angle_edge_to_lattice=True,
                         dist_rbf=self.dist_rbf),
            )
            self.add_module(
                "vnode_attn_%d" % i,
                VNodeAttention(hidden_dim, n_heads=4, temperature=attn_temperature,
                               attn_dropout=attn_dropout, proj_dropout=proj_dropout,
                               cart_rbf_n=self.cart_attn_rbf_n,
                               cart_rbf_cutoff=self.cart_attn_cutoff,
                               use_frac_rel_bias=self.cart_attn_use_frac_bias),
            )
        self.num_layers = num_layers

        # ---- output heads (unchanged) ----
        self.coord_out = nn.Linear(hidden_dim, 3, bias=False)
        self.lattice_out = nn.Linear(hidden_dim, 9, bias=False)
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self.pred_type = pred_type
        self.ln = ln
        self.edge_style = edge_style
        if self.ln:
            self.final_layer_norm = nn.LayerNorm(hidden_dim)
        if self.pred_type:
            self.type_out = nn.Linear(hidden_dim, MAX_ATOMIC_NUM)
        self.pred_scalar = pred_scalar
        if self.pred_scalar:
            self.scalar_out = nn.Linear(hidden_dim, 1)

    def predict_lattice(self, atom_types, num_atoms, node2graph, cond=None):
        return self.lattice_pred(atom_types, num_atoms, node2graph, cond=cond)

    # ------------------------------------------------------------------
    # Edge generation: atom-atom and atom-vnode edges
    # ------------------------------------------------------------------

    def select_symmetric_edges(self, tensor, mask, reorder_idx, inverse_neg):
        tensor_directed = tensor[mask]
        sign = 1 - 2 * inverse_neg
        tensor_cat = torch.cat([tensor_directed, sign * tensor_directed])
        tensor_ordered = tensor_cat[reorder_idx]
        return tensor_ordered

    def reorder_symmetric_edges(self, edge_index, cell_offsets, neighbors, edge_vector):
        mask_sep_atoms = edge_index[0] < edge_index[1]
        cell_earlier = (
            (cell_offsets[:, 0] < 0)
            | ((cell_offsets[:, 0] == 0) & (cell_offsets[:, 1] < 0))
            | (
                (cell_offsets[:, 0] == 0)
                & (cell_offsets[:, 1] == 0)
                & (cell_offsets[:, 2] < 0)
            )
        )
        mask_same_atoms = edge_index[0] == edge_index[1]
        mask_same_atoms &= cell_earlier
        mask = mask_sep_atoms | mask_same_atoms
        edge_index_new = edge_index[mask[None, :].expand(2, -1)].view(2, -1)
        edge_index_cat = torch.cat(
            [edge_index_new, torch.stack([edge_index_new[1], edge_index_new[0]], dim=0)],
            dim=1,
        )
        batch_edge = torch.repeat_interleave(
            torch.arange(neighbors.size(0), device=edge_index.device), neighbors
        )
        batch_edge = batch_edge[mask]
        neighbors_new = 2 * torch.bincount(batch_edge, minlength=neighbors.size(0))
        edge_reorder_idx = repeat_blocks(
            neighbors_new // 2,
            repeats=2,
            continuous_indexing=True,
            repeat_inc=edge_index_new.size(1),
        )
        edge_index_new = edge_index_cat[:, edge_reorder_idx]
        cell_offsets_new = self.select_symmetric_edges(cell_offsets, mask, edge_reorder_idx, True)
        edge_vector_new = self.select_symmetric_edges(edge_vector, mask, edge_reorder_idx, True)
        return edge_index_new, cell_offsets_new, neighbors_new, edge_vector_new

    def gen_atom_edges(self, num_atoms, frac_coords, lattices, node2graph):
        """Atom-atom edges under the configured PBC graph rule."""
        if self.atom_graph_mode == 'mic':
            edge_index, frac_diff, _ = radius_graph_pbc_minimum_image(
                frac_coords, num_atoms, self.cutoff, self.max_neighbors,
                device=num_atoms.device, lattices=lattices,
            )
            return edge_index, frac_diff

        lattice_nodes = lattices[node2graph]
        cart_coords = torch.einsum('bi,bij->bj', frac_coords, lattice_nodes)
        edge_index, to_jimages, num_bonds = radius_graph_pbc(
            cart_coords, None, None, num_atoms, self.cutoff, self.max_neighbors,
            device=num_atoms.device, lattices=lattices,
        )
        j_index, i_index = edge_index
        distance_vectors = frac_coords[j_index] - frac_coords[i_index]
        distance_vectors += to_jimages.float()
        edge_index_new, _, _, edge_vector_new = self.reorder_symmetric_edges(
            edge_index, to_jimages, num_bonds, distance_vectors
        )
        return edge_index_new, -edge_vector_new

    def build_atom_graph_cache(self, num_atoms, frac_coords, lattices, node2graph):
        edge_index, frac_diff = self.gen_atom_edges(num_atoms, frac_coords, lattices, node2graph)
        cache = {
            'edge_index': edge_index,
            'mode': self.atom_graph_mode,
        }
        if self.atom_graph_mode == 'pbc27' and edge_index.numel() > 0:
            raw_diff = frac_coords[edge_index[1]] - frac_coords[edge_index[0]]
            cache['frac_offsets'] = frac_diff - raw_diff
        else:
            cache['frac_offsets'] = None
        return cache

    def atom_edges_from_cache(self, atom_graph_cache, frac_coords):
        edge_index = atom_graph_cache['edge_index'].to(frac_coords.device)
        if edge_index.numel() == 0:
            frac_diff = torch.zeros(0, 3, dtype=frac_coords.dtype, device=frac_coords.device)
            return edge_index, frac_diff

        raw_diff = frac_coords[edge_index[1]] - frac_coords[edge_index[0]]
        if atom_graph_cache.get('mode') == 'pbc27' and atom_graph_cache.get('frac_offsets') is not None:
            frac_offsets = atom_graph_cache['frac_offsets'].to(device=frac_coords.device, dtype=frac_coords.dtype)
            frac_diff = raw_diff + frac_offsets
        else:
            frac_diff = raw_diff - raw_diff.round()
        return edge_index, frac_diff

    def gen_vnode_atom_edges(self, N_real, num_atoms, num_vnodes, grid_sizes,
                             frac_coords, vnode_frac, node2graph, vnode_node2graph):
        """
        Atom-vnode edges via linear B-spline stencil.

        Each atom connects to its 2^3=8 nearest vnodes on the grid (bidirectional).
        Indices are in combined graph space: atoms [0, N_real), vnodes [N_real, ...).
        """
        device = frac_coords.device
        batch_size = num_atoms.shape[0]

        atom_offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=device)
        atom_offsets[1:] = num_atoms.cumsum(0)
        vnode_offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=device)
        vnode_offsets[1:] = num_vnodes.cumsum(0)

        src_list = []
        dst_list = []
        diff_list = []
        weight_list = []

        for b in range(batch_size):
            nx, ny, nz = grid_sizes[b]
            a_start = atom_offsets[b].item()
            a_end = atom_offsets[b + 1].item()
            v_offset = N_real + vnode_offsets[b].item()
            n_atoms_b = a_end - a_start

            if n_atoms_b == 0:
                continue

            fc = frac_coords[a_start:a_end]  # [n_atoms_b, 3]

            # Scaled position: map atom frac coord to grid index space
            # Grid centers are at (i + 0.5) / N, so s = f * N - 0.5 maps center i to i
            grid_n = torch.tensor([nx, ny, nz], dtype=torch.float, device=device)
            s = fc * grid_n.unsqueeze(0) - 0.5  # [n_atoms_b, 3]

            i0 = s.floor().long()  # lower neighbor index
            frac_part = s - s.floor()  # [n_atoms_b, 3], in [0, 1)

            # Trilinear weights per axis: w0 = 1 - frac, w1 = frac
            # Shape: [n_atoms_b, 2, 3] where dim1 = {i0, i1}
            w_per_axis = torch.stack([1.0 - frac_part, frac_part], dim=1)

            i0x, i0y, i0z = i0[:, 0], i0[:, 1], i0[:, 2]
            i1x, i1y, i1z = i0x + 1, i0y + 1, i0z + 1

            # PBC wrap
            i0x_w = i0x % nx
            i0y_w = i0y % ny
            i0z_w = i0z % nz
            i1x_w = i1x % nx
            i1y_w = i1y % ny
            i1z_w = i1z % nz

            # 8 combinations: cartesian product of {i0, i1} in each dim
            xs = torch.stack([i0x_w, i1x_w], dim=1)  # [n_atoms_b, 2]
            ys = torch.stack([i0y_w, i1y_w], dim=1)
            zs = torch.stack([i0z_w, i1z_w], dim=1)

            # Enumerate all 8 neighbors per atom
            atom_idx = torch.arange(n_atoms_b, device=device)
            for dx in range(2):
                for dy in range(2):
                    for dz in range(2):
                        vx = xs[:, dx]  # [n_atoms_b]
                        vy = ys[:, dy]
                        vz = zs[:, dz]
                        # Local vnode index in this sample's grid
                        local_vid = vx * ny * nz + vy * nz + vz
                        # Global indices in combined graph
                        atom_global = atom_idx + a_start
                        vnode_global = local_vid + v_offset

                        # Trilinear weight = wx * wy * wz
                        w = w_per_axis[:, dx, 0] * w_per_axis[:, dy, 1] * w_per_axis[:, dz, 2]

                        # Bidirectional: atom→vnode and vnode→atom
                        src_list.append(atom_global)
                        dst_list.append(vnode_global)
                        weight_list.append(w)
                        src_list.append(vnode_global)
                        dst_list.append(atom_global)
                        weight_list.append(w)

                        # frac_diff: dst_frac - src_frac, PBC wrapped
                        vnode_fc = vnode_frac[local_vid + vnode_offsets[b].item()]
                        diff_av = (vnode_fc - fc) - (vnode_fc - fc).round()  # atom→vnode
                        diff_list.append(diff_av)
                        diff_list.append(-diff_av)  # vnode→atom

        if len(src_list) == 0:
            empty_ei = torch.zeros(2, 0, dtype=torch.long, device=device)
            empty_fd = torch.zeros(0, 3, dtype=frac_coords.dtype, device=device)
            empty_w = torch.zeros(0, dtype=frac_coords.dtype, device=device)
            return empty_ei, empty_fd, empty_w

        src = torch.cat(src_list)
        dst = torch.cat(dst_list)
        edge_index = torch.stack([src, dst], dim=0)
        frac_diff = torch.cat(diff_list, dim=0)
        edge_weight = torch.cat(weight_list, dim=0)
        return edge_index, frac_diff, edge_weight

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self, t, atom_types, frac_coords, lattices, num_atoms, node2graph,
        ref_lattice=None, atom_graph_cache=None, rebuild_atom_graph=True,
        return_atom_graph_cache=False, cond=None,
    ):
        """
        Parameters (identical to CSPNet.forward)
        ----------
        t           : Tensor [B, latent_dim]
        atom_types  : Tensor [N_atoms]
        frac_coords : Tensor [N_atoms, 3]
        lattices    : Tensor [B, 3, 3]
        num_atoms   : Tensor [B]
        node2graph  : Tensor [N_atoms]
        ref_lattice : Optional Tensor [B, 3, 3]
            If provided, use this lattice to construct a fixed virtual-node grid.
        cond        : Optional Tensor [B, 1]
            Standardized scalar condition, currently energy, used only when
            use_condition=True.
        """
        batch_size = lattices.shape[0]
        N_real = frac_coords.shape[0]
        device = frac_coords.device

        # ---- 1. Create virtual node grid ----
        grid_lattice = ref_lattice if ref_lattice is not None else lattices
        lengths = torch.sqrt((grid_lattice ** 2).sum(-1))  # [B, 3]
        grid_sizes, num_vnodes, vnode_frac = make_vnode_grid(lengths, self.target_spacing)

        total_vnodes = num_vnodes.sum().item()

        # ---- 2. Build node2graph for vnodes ----
        vnode_node2graph = torch.repeat_interleave(
            torch.arange(batch_size, device=device), num_vnodes
        )
        combined_node2graph = torch.cat([node2graph, vnode_node2graph], dim=0)

        # ---- 3. Build combined frac_coords ----
        combined_frac_coords = torch.cat([frac_coords, vnode_frac], dim=0)

        # ---- 4. Build two types of MPNN edges (no vnode-vnode fc edges) ----
        # (a) atom-atom: cutoff radius graph
        if atom_graph_cache is not None and not rebuild_atom_graph:
            aa_edges, aa_frac_diff = self.atom_edges_from_cache(atom_graph_cache, frac_coords)
            next_atom_graph_cache = atom_graph_cache
        else:
            next_atom_graph_cache = self.build_atom_graph_cache(
                num_atoms, frac_coords, lattices, node2graph
            )
            aa_edges, aa_frac_diff = self.atom_edges_from_cache(next_atom_graph_cache, frac_coords)

        # (b) atom-vnode: B-spline sparse edges (indices in combined graph space)
        av_edges, av_frac_diff, av_weight = self.gen_vnode_atom_edges(
            N_real, num_atoms, num_vnodes, grid_sizes,
            frac_coords, vnode_frac, node2graph, vnode_node2graph
        )

        # Merge MPNN edges and build edge_type / edge_weight tensors
        edges = torch.cat([aa_edges, av_edges], dim=1)
        frac_diff = torch.cat([aa_frac_diff, av_frac_diff], dim=0)
        edge_type = torch.cat([
            torch.zeros(aa_edges.shape[1], dtype=torch.long, device=device),  # 0 = atom-atom
            torch.ones(av_edges.shape[1], dtype=torch.long, device=device),   # 1 = atom-vnode
        ])
        # Trilinear weights: 1.0 for atom-atom edges, B-spline weights for atom-vnode edges
        edge_weight = torch.cat([
            torch.ones(aa_edges.shape[1], dtype=frac_coords.dtype, device=device),
            av_weight,
        ])
        edge2graph = combined_node2graph[edges[0]]

        # ---- 5. Build node features ----
        # Real atoms
        if self.smooth:
            atom_feat = self.node_embedding(atom_types)
        else:
            atom_feat = self.node_embedding(atom_types - 1)
        t_per_atom = t.repeat_interleave(num_atoms, dim=0)
        atom_inputs = [atom_feat, t_per_atom]
        if self.use_condition:
            if cond is None:
                raise ValueError("cond is required when CSPNetVirtual is initialized with use_condition=True")
            if cond.dim() == 1:
                cond = cond[:, None]
            if cond.shape[0] != batch_size:
                raise ValueError(
                    f"cond batch size must match lattices batch size: got {cond.shape[0]} and {batch_size}"
                )
            cond = cond.to(device=atom_feat.device, dtype=atom_feat.dtype)
            cond_feat = self.energy_rbf(cond).repeat_interleave(num_atoms, dim=0)
            atom_inputs.append(cond_feat)
        atom_feat = torch.cat(atom_inputs, dim=1)
        atom_feat = self.atom_latent_emb(atom_feat)

        # Virtual nodes: shared type embedding + periodic PE + time embedding
        vnode_type_feat = self.vnode_type_emb.unsqueeze(0).expand(total_vnodes, -1)
        vnode_pe = self.vnode_pe_proj(periodic_pe_3d(vnode_frac, self.vnode_pe_dim))
        vnode_type_feat = vnode_type_feat + vnode_pe
        t_per_vnode = t.repeat_interleave(num_vnodes, dim=0)
        vnode_feat = torch.cat([vnode_type_feat, t_per_vnode], dim=1)
        vnode_feat = self.vnode_latent_emb(vnode_feat)

        # Combine: [real_atoms | vnodes]
        node_features = torch.cat([atom_feat, vnode_feat], dim=0)

        # ---- 6. Message passing: MPNN + per-layer vnode attention ----
        for i in range(self.num_layers):
            # Step 1: MPNN on aa + av edges (with trilinear-weighted aggregation)
            node_features = self._modules["csp_layer_%d" % i](
                node_features, combined_frac_coords, lattices,
                edges, edge2graph, frac_diff=frac_diff,
                num_atoms=num_atoms, edge_type=edge_type, edge_weight=edge_weight,
            )
            # Step 2: Self-attention among vnodes (replaces fc vv_edges)
            vnode_feat_updated = self._modules["vnode_attn_%d" % i](
                node_features[N_real:], num_vnodes, vnode_frac, lattices,
            )
            node_features = torch.cat([node_features[:N_real], vnode_feat_updated], dim=0)

        # ---- 7. Output: only use real atom features ----
        real_features = node_features[:N_real]

        if self.ln:
            real_features = self.final_layer_norm(real_features)

        coord_out = self.coord_out(real_features)

        graph_features = scatter(real_features, node2graph, dim=0, reduce='mean')

        if self.pred_scalar:
            return self.scalar_out(graph_features)

        lattice_out = self.lattice_out(graph_features)
        lattice_out = lattice_out.view(-1, 3, 3)
        if self.ip:
            lattice_out = torch.einsum('bij,bjk->bik', lattice_out, lattices)
        outputs = (lattice_out, coord_out)
        if self.pred_type:
            type_out = self.type_out(real_features)
            outputs = (lattice_out, coord_out, type_out)

        if return_atom_graph_cache:
            return (*outputs, next_atom_graph_cache)
        return outputs
