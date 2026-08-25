import math
import torch

from src.common.data_utils import lattice_params_to_matrix

# Offsets for 27 periodic images, including [0, 0, 0].
_IMAGE_OFFSETS = torch.tensor(
    [[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)],
    dtype=torch.float32,
)  # [27, 3]


def _min_image_dist(diff_frac, lattice):
    """Compute the minimum-image distance for fractional-coordinate offsets.

    Args:
        diff_frac: [..., 3] unwrapped fractional-coordinate offsets.
        lattice: [3, 3] lattice matrix with row vectors.

    Returns:
        dist: [...] minimum-image distances.
    """
    offsets = _IMAGE_OFFSETS.to(device=diff_frac.device, dtype=diff_frac.dtype)  # [27, 3]

    # diff_frac[..., 3] + offsets[27, 3] -> [..., 27, 3]
    shifted = diff_frac.unsqueeze(-2) + offsets  # [..., 27, 3]

    # Convert to Cartesian coordinates.
    cart = shifted @ lattice  # [..., 27, 3]

    # Take the shortest distance among the 27 periodic images.
    dists = torch.norm(cart, dim=-1)  # [..., 27]
    return dists.min(dim=-1).values   # [...]


def _rdf_hist_chunked(
        frac_coords: torch.Tensor,   # [n_atoms, 3]
        lattice: torch.Tensor,        # [3, 3]
        r: torch.Tensor,              # [K] bin centers
        sigma: float,
        r_min: float,
        safe_rmax: float,
        chunk_size: int = 512,
) -> torch.Tensor:
    """Compute an unnormalized RDF histogram for one structure in chunks.

    Only upper-triangular atom pairs (i < j) are evaluated, so peak memory is
    O(chunk_size * N * 27) instead of O(N^2). The 27-image minimum distance
    handles non-orthogonal lattices. The Gaussian kernel is normalized.
    """
    n_atoms = frac_coords.size(0)
    K = r.numel()
    device, dtype = frac_coords.device, frac_coords.dtype
    hist = torch.zeros(K, device=device, dtype=dtype)
    gauss_norm = 1.0 / (sigma * math.sqrt(2.0 * math.pi))

    for i_start in range(0, n_atoms - 1, chunk_size):
        i_end = min(i_start + chunk_size, n_atoms - 1)
        chunk_len = i_end - i_start

        frac_i = frac_coords[i_start:i_end]    # [chunk, 3]
        frac_j = frac_coords[i_start + 1:]      # [n_remain, 3]

        # Fractional-coordinate offsets.
        diff = frac_i[:, None, :] - frac_j[None, :, :]  # [chunk, n_remain, 3]

        # Minimum distance over 27 periodic images.
        dist = _min_image_dist(diff, lattice)  # [chunk, n_remain]

        # Upper triangle inside the chunk:
        # frac_i[k] has global index i_start + k,
        # frac_j[m] has global index i_start + 1 + m,
        # and j > i requires m >= k.
        if chunk_len > 1:
            k_idx = torch.arange(chunk_len, device=device)
            m_idx = torch.arange(dist.size(1), device=device)
            valid = m_idx[None, :] >= k_idx[:, None]
        else:
            valid = torch.ones(chunk_len, dist.size(1), dtype=torch.bool, device=device)

        # cutoff
        cutoff = valid & (dist >= r_min) & (dist <= safe_rmax)
        valid_dist = dist[cutoff]
        if valid_dist.numel() == 0:
            continue

        # Apply normalized Gaussian broadening and accumulate.
        diff_bins = valid_dist[:, None] - r[None, :]  # [n_valid, K]
        w = gauss_norm * torch.exp(-0.5 * (diff_bins / sigma) ** 2)
        hist += w.sum(dim=0)

    return hist


def rdf(
        frac_coords: torch.Tensor,  # [n_atoms, 3]
        lengths: torch.Tensor,       # [1, 3]
        angles: torch.Tensor,        # [1, 3]
        r_min: float = 0.5,
        r_max: float = 10.0,
        dr: float = 0.1,
        sigma: float = 0.2,
        normalize: str = "physical",  # None | physical | prob
        EPSILON: float = 1e-9,
        chunk_size: int = 512,
) -> torch.Tensor:
    n_atoms = frac_coords.size(0)
    device, dtype = frac_coords.device, frac_coords.dtype

    a, b, c = lengths.view(-1)
    alpha, beta, gamma = angles.view(-1)
    lattice = torch.tensor(
        lattice_params_to_matrix(a, b, c, alpha, beta, gamma),
        device=device, dtype=dtype,
    )
    volume = torch.abs(torch.det(lattice))

    r = torch.arange(r_min, r_max + 0.5 * dr, dr, device=device, dtype=dtype)

    L_min = lattice.norm(dim=-1).min()
    safe_rmax = min(r_max, (L_min / 2).item())

    hist = _rdf_hist_chunked(frac_coords, lattice, r, sigma, r_min, safe_rmax, chunk_size)

    if normalize == "prob":
        return hist / (hist.sum() + EPSILON)
    elif normalize == "physical":
        rho0 = n_atoms / (volume + EPSILON)
        # The Gaussian is normalized, so hist is in pairs/Angstrom and does not need dr.
        shell_area = 4.0 * torch.pi * (r ** 2)
        return (2.0 * hist) / ((n_atoms * rho0 * shell_area) + EPSILON)

    return hist


def rdf_batch(
        frac_coords: torch.Tensor,   # [n_atoms_total, 3]
        lattices: torch.Tensor,        # [n_graphs, 3, 3]
        node2graph: torch.Tensor,      # [n_atoms_total]
        r_min: float = 0.5,
        r_max: float = 10.0,
        dr: float = 0.1,
        sigma: float = 0.2,
        normalize: str = "physical",   # None | physical | prob
        EPSILON: float = 1e-9,
        chunk_size: int = 512,
) -> torch.Tensor:
    n_graphs = int(node2graph.max().item()) + 1
    device, dtype = frac_coords.device, frac_coords.dtype

    r = torch.arange(r_min, r_max + 0.5 * dr, dr, device=device, dtype=dtype)
    K = r.numel()

    volumes = torch.abs(torch.det(lattices))
    results = torch.zeros(n_graphs, K, device=device, dtype=dtype)

    for g in range(n_graphs):
        atom_mask = node2graph == g
        frac_g = frac_coords[atom_mask]
        lattice_g = lattices[g]
        n_g = frac_g.size(0)

        L_min = lattice_g.norm(dim=-1).min()
        safe_rmax = min(r_max, (L_min / 2).item())

        hist = _rdf_hist_chunked(frac_g, lattice_g, r, sigma, r_min, safe_rmax, chunk_size)

        if normalize == "prob":
            results[g] = hist / (hist.sum() + EPSILON)
        elif normalize == "physical":
            vol_g = volumes[g]
            rho0 = n_g / (vol_g.to(dtype) + EPSILON)
            shell_area = 4.0 * torch.pi * (r ** 2)
            results[g] = (2.0 * hist) / ((n_g * rho0 * shell_area) + EPSILON)
        else:
            results[g] = hist

    return results
