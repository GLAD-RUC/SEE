"""
amor_metrics.py - Amorphous structure generation evaluation metrics.

Three metrics:
  1. Total RDF Wasserstein distance
  2. Backbone coordination number distribution (covalent bond detection via electronegativity)
  3. Cation-anion nearest-neighbor distance distribution

Usage:
    python amor_metrics.py \
        --root_path path/to/eval_output \
        --gt_file   path/to/test.csv \
        --tasks gen \
        --n_samples 200
"""

import argparse
import os
import json
from functools import lru_cache
from collections import defaultdict

import numpy as np
import torch
from pathlib import Path
from tqdm import tqdm
from p_tqdm import p_map
from scipy.stats import wasserstein_distance
import pandas as pd

from pymatgen.core.structure import Structure
from pymatgen.core.lattice import Lattice
from pymatgen.core import Element
from pymatgen.analysis.molecule_structure_comparator import CovalentRadius

import sys
sys.path.append('.')

from src.common.rdf import rdf as compute_rdf_torch
from src.common.data_utils import (
    chemical_symbols, lattice_params_to_matrix,
)
from eval_utils import load_data, get_crystals_list


# ─────────────────────────────────────────────
# Element property cache
# ─────────────────────────────────────────────

@lru_cache(maxsize=128)
def _element_info(Z):
    """Return (symbol, Pauling EN, atomic_radius, is_metal) for atomic number Z."""
    sym = chemical_symbols[int(Z)]
    elem = Element(sym)
    eneg = elem.X if elem.X is not None else 2.0
    radius = CovalentRadius.radius.get(sym, 1.5)
    is_metal = elem.is_metal
    return sym, eneg, radius, is_metal


# ─────────────────────────────────────────────
# Electronegativity-based atom classification
# ─────────────────────────────────────────────

ENEG_ANION_LOWER = 2.5    # chi > 2.5 -> anion   (O, S, F, Cl, Se ...)
# is_metal -> cation  (Li, Na, K, Ca, Fe, Cu, Ti ...)
# else     -> backbone center  (P, Si, Ge, B, As, Sn, Te ...)

COVALENT_ENEG_THRESH = 1.7   # |delta chi| < 1.7 -> covalent (Pauling boundary)
COVALENT_RADIUS_SCALE = 1.3  # bond_cutoff = (r_i + r_j) * scale


def classify_atoms(atom_types):
    """
    Classify each atom index as cation / anion / center.
      - anion:  chi > 2.5  (O, S, F, Cl ...)
      - cation: is_metal   (Li, Na, Fe, Cu, Ti ...)
      - center: everything else  (P, Si, Ge, B, As ...)
    """
    cation, anion, center = [], [], []
    for i, Z in enumerate(atom_types):
        _, eneg, _, is_metal = _element_info(int(Z))
        if eneg > ENEG_ANION_LOWER:
            anion.append(i)
        elif is_metal:
            cation.append(i)
        else:
            center.append(i)
    return {'cation': cation, 'anion': anion, 'center': center}


# ─────────────────────────────────────────────
# PBC distance matrix (numpy)
# ─────────────────────────────────────────────

def pbc_dist_matrix(frac_coords, lengths, angles):
    """Full N x N PBC distance matrix. Returns ndarray [N, N]."""
    a, b, c = lengths
    alpha, beta, gamma = angles
    L = lattice_params_to_matrix(a, b, c, alpha, beta, gamma)  # [3, 3]
    diff = frac_coords[:, None, :] - frac_coords[None, :, :]  # [N, N, 3]
    diff -= np.round(diff)
    cart = np.einsum('ijk,kl->ijl', diff, L)
    return np.linalg.norm(cart, axis=-1)


# ─────────────────────────────────────────────
# Simplified Crystal wrapper
# ─────────────────────────────────────────────

class AmorCrystal:
    """Lightweight crystal container for amorphous evaluation."""

    def __init__(self, crys_array_dict):
        self.frac_coords = crys_array_dict['frac_coords']
        self.atom_types = crys_array_dict['atom_types']
        self.lengths = crys_array_dict['lengths']
        self.angles = crys_array_dict['angles']
        self.dict = crys_array_dict

        if len(self.atom_types.shape) > 1:
            self.atom_types = np.argmax(self.atom_types, axis=-1) + 1
            self.dict['atom_types'] = self.atom_types

        self.constructed = False
        self._build()

    def _build(self):
        if np.any(self.lengths <= 0) or np.any(np.isnan(self.lengths)) \
                or np.any(np.isnan(self.angles)) or np.any(np.isnan(self.frac_coords)):
            return
        try:
            self.structure = Structure(
                lattice=Lattice.from_parameters(
                    *(self.lengths.tolist() + self.angles.tolist())),
                species=self.atom_types,
                coords=self.frac_coords,
                coords_are_cartesian=False)
            if self.structure.volume >= 0.1:
                self.constructed = True
        except Exception:
            pass


# ─────────────────────────────────────────────
# Metric 1 : Total RDF
# ─────────────────────────────────────────────

def _compute_rdf_single(crys, r_min=0.5, r_max=10.0, dr=0.1, sigma=0.2):
    """RDF for one crystal. Returns (rdf_array, safe_rmax) or (None, None).

    safe_rmax = min(r_max, L_min/2) is returned so callers can ensure
    fair comparisons between structures with different cell sizes.
    """
    frac = torch.tensor(crys.frac_coords, dtype=torch.float32)
    lengths = torch.tensor(crys.lengths, dtype=torch.float32).unsqueeze(0)
    angles = torch.tensor(crys.angles, dtype=torch.float32).unsqueeze(0)
    safe_rmax = min(r_max, float(np.min(crys.lengths)) / 2.0)
    try:
        arr = compute_rdf_torch(
            frac, lengths, angles,
            r_min=r_min, r_max=r_max, dr=dr, sigma=sigma,
            normalize='physical').numpy()
        return arr, safe_rmax
    except Exception:
        return None, None


def rdf_metrics(pred_list, gt_list, n_samples=None,
                r_min=0.5, r_max=10.0, dr=0.1, sigma=0.2):
    """Wasserstein distance between average RDFs of pred and GT.

    Uses the minimum safe_rmax across both sets to clip both averaged RDFs
    before comparing, so that small GT cells and large generated cells are
    compared over a consistent distance range.
    """
    pred_list = _subsample(pred_list, n_samples)
    gt_list = _subsample(gt_list, n_samples)

    def _collect(clist, label):
        rdfs = []
        safe_rmaxes = []
        for c in tqdm(clist, desc=f'RDF ({label})'):
            rdf_arr, srmax = _compute_rdf_single(c, r_min, r_max, dr, sigma)
            if rdf_arr is not None:
                rdfs.append(rdf_arr)
                safe_rmaxes.append(srmax)
        return (np.stack(rdfs) if rdfs else None), safe_rmaxes

    pred_rdfs, pred_safe_rmaxes = _collect(pred_list, 'pred')
    gt_rdfs,   gt_safe_rmaxes   = _collect(gt_list,   'gt')
    if pred_rdfs is None or gt_rdfs is None:
        return {'rdf_wdist': None}

    r = np.arange(r_min, r_max + 0.5 * dr, dr)

    # Clip both averaged RDFs to the minimum safe_rmax across all structures,
    # then normalize to probability so the Wasserstein distance is not inflated
    # by one set having a longer tail (due to larger cells).
    all_safe_rmaxes = pred_safe_rmaxes + gt_safe_rmaxes
    effective_rmax = min(all_safe_rmaxes) if all_safe_rmaxes else r_max
    mask = r <= effective_rmax

    pred_mean = pred_rdfs.mean(axis=0)[mask]
    gt_mean   = gt_rdfs.mean(axis=0)[mask]
    r_clipped = r[mask]

    # Probability-normalise so the comparison is scale-invariant
    pred_sum = pred_mean.sum()
    gt_sum   = gt_mean.sum()
    if pred_sum > 0:
        pred_mean = pred_mean / pred_sum
    if gt_sum > 0:
        gt_mean = gt_mean / gt_sum

    wdist = wasserstein_distance(r_clipped, r_clipped,
                                 u_weights=pred_mean, v_weights=gt_mean)
    return {'rdf_wdist': float(wdist)}


# ─────────────────────────────────────────────
# Metric 2 : Backbone coordination
# ─────────────────────────────────────────────

def _coordination_one(crys):
    """
    For each backbone-center atom in *crys*, count its covalent neighbours.
    Returns dict  {element_symbol: [coordination_numbers]}.
    """
    atom_types = crys.atom_types
    cls = classify_atoms(atom_types)
    center_idx = cls['center']
    if not center_idx:
        return {}

    anion_idx = cls['anion']
    if not anion_idx:
        return {}

    dist_mat = pbc_dist_matrix(crys.frac_coords, crys.lengths, crys.angles)
    anion_set = set(anion_idx)

    # pre-fetch radii for anion atoms
    anion_radii = {j: _element_info(int(atom_types[j]))[2] for j in anion_idx}

    coord = defaultdict(list)
    for ci in center_idx:
        sym_ci, _, r_ci, _ = _element_info(int(atom_types[ci]))
        cn = 0
        for aj in anion_idx:
            d = dist_mat[ci, aj]
            bond_cutoff = (r_ci + anion_radii[aj]) * COVALENT_RADIUS_SCALE
            if d < bond_cutoff and d > 0.1:
                cn += 1
        coord[sym_ci].append(cn)
    return dict(coord)


def coordination_metrics(pred_list, gt_list, n_samples=None):
    """Wasserstein distance of coordination-number distributions per element."""
    pred_list = _subsample(pred_list, n_samples)
    gt_list = _subsample(gt_list, n_samples)

    def _aggregate(clist, label):
        agg = defaultdict(list)
        for c in tqdm(clist, desc=f'Coord ({label})'):
            for sym, cns in _coordination_one(c).items():
                agg[sym].extend(cns)
        return dict(agg)

    pred_coord = _aggregate(pred_list, 'pred')
    gt_coord = _aggregate(gt_list, 'gt')

    all_elems = sorted(set(list(pred_coord.keys()) + list(gt_coord.keys())))
    details = {}
    valid_wdists = []
    for elem in all_elems:
        p = pred_coord.get(elem, [])
        g = gt_coord.get(elem, [])
        if p and g:
            wd = float(wasserstein_distance(p, g))
            details[elem] = {
                'wdist': wd,
                'mean_pred': float(np.mean(p)),
                'mean_gt': float(np.mean(g)),
            }
            valid_wdists.append(wd)
        else:
            details[elem] = None

    summary = {
        'coord_wdist_avg': float(np.mean(valid_wdists)) if valid_wdists else None,
    }
    return summary, details


# ─────────────────────────────────────────────
# Metric 3 : Cation-anion distance
# ─────────────────────────────────────────────

def _cation_anion_dists_one(crys):
    """
    For each cation, find its nearest anion.
    Returns list of (cation_sym, anion_sym, distance).
    """
    atom_types = crys.atom_types
    cls = classify_atoms(atom_types)
    cat_idx = cls['cation']
    an_idx = cls['anion']
    if not cat_idx or not an_idx:
        return []

    dist_mat = pbc_dist_matrix(crys.frac_coords, crys.lengths, crys.angles)
    an_idx_arr = np.array(an_idx)

    results = []
    for ci in cat_idx:
        cat_sym = _element_info(int(atom_types[ci]))[0]
        dists_to_anions = dist_mat[ci, an_idx_arr]
        nearest = int(np.argmin(dists_to_anions))
        an_sym = _element_info(int(atom_types[an_idx_arr[nearest]]))[0]
        results.append((cat_sym, an_sym, float(dists_to_anions[nearest])))
    return results


def cation_anion_metrics(pred_list, gt_list, n_samples=None):
    """Wasserstein distance of cation-anion nearest-neighbour distance distributions."""
    pred_list = _subsample(pred_list, n_samples)
    gt_list = _subsample(gt_list, n_samples)

    def _aggregate(clist, label):
        per_pair = defaultdict(list)
        all_dists = []
        for c in tqdm(clist, desc=f'Cat-An ({label})'):
            for cat_sym, an_sym, d in _cation_anion_dists_one(c):
                per_pair[f'{cat_sym}-{an_sym}'].append(d)
                all_dists.append(d)
        return dict(per_pair), all_dists

    pred_pairs, pred_all = _aggregate(pred_list, 'pred')
    gt_pairs, gt_all = _aggregate(gt_list, 'gt')

    summary = {}
    details = {}

    # overall
    if pred_all and gt_all:
        summary['cat_an_wdist'] = float(wasserstein_distance(pred_all, gt_all))
    else:
        summary['cat_an_wdist'] = None

    # per pair
    all_keys = sorted(set(list(pred_pairs.keys()) + list(gt_pairs.keys())))
    for pair in all_keys:
        p = pred_pairs.get(pair, [])
        g = gt_pairs.get(pair, [])
        if p and g:
            details[pair] = {
                'wdist': float(wasserstein_distance(p, g)),
                'mean_pred': float(np.mean(p)),
                'mean_gt': float(np.mean(g)),
            }
        else:
            details[pair] = None

    return summary, details


# ─────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────

def _subsample(clist, n):
    if n is not None and n < len(clist):
        idx = np.random.choice(len(clist), n, replace=False)
        return [clist[i] for i in idx]
    return clist


# ─────────────────────────────────────────────
# Evaluator
# ─────────────────────────────────────────────

class AmorEval:
    """Amorphous structure generation evaluator (3 metrics)."""

    def __init__(self, pred_crys, gt_crys, n_samples=200):
        self.pred_crys = [c for c in pred_crys if c.constructed]
        self.gt_crys = [c for c in gt_crys if c.constructed]
        self.n_samples = n_samples
        print(f"Pred: {len(self.pred_crys)}/{len(pred_crys)} constructed")
        print(f"GT:   {len(self.gt_crys)}/{len(gt_crys)} constructed")

    def get_rdf_metrics(self):
        return rdf_metrics(self.pred_crys, self.gt_crys, self.n_samples)

    def get_coordination_metrics(self):
        return coordination_metrics(self.pred_crys, self.gt_crys, self.n_samples)

    def get_cation_anion_metrics(self):
        return cation_anion_metrics(self.pred_crys, self.gt_crys, self.n_samples)

    def get_metrics(self):
        summary = {}
        details = {}

        print("\n=== Metric 1: Total RDF ===")
        m1 = self.get_rdf_metrics()
        summary.update(m1)
        print(f"  rdf_wdist: {m1.get('rdf_wdist'):.4f}")

        print("\n=== Metric 2: Backbone Coordination ===")
        m2_summary, m2_details = self.get_coordination_metrics()
        summary.update(m2_summary)
        details['coordination'] = m2_details
        print(f"  coord_wdist_avg: {m2_summary.get('coord_wdist_avg')}")
        for elem, v in m2_details.items():
            if v is not None:
                print(f"    {elem}: WD={v['wdist']:.4f}  "
                      f"pred={v['mean_pred']:.2f}  gt={v['mean_gt']:.2f}")

        print("\n=== Metric 3: Cation-Anion Distance ===")
        m3_summary, m3_details = self.get_cation_anion_metrics()
        summary.update(m3_summary)
        details['cation_anion'] = m3_details
        print(f"  cat_an_wdist: {m3_summary.get('cat_an_wdist')}")
        for pair, v in m3_details.items():
            if v is not None:
                print(f"    {pair}: WD={v['wdist']:.4f}  "
                      f"pred={v['mean_pred']:.3f}  gt={v['mean_gt']:.3f}")

        return {'summary': summary, 'details': details}


# ─────────────────────────────────────────────
# Data loading (kept from original compute_metrics.py)
# ─────────────────────────────────────────────

def get_file_paths(root_path, task, label='', suffix='pt'):
    if label == '':
        out_name = f'eval_{task}.{suffix}'
    else:
        out_name = f'eval_{task}_{label}.{suffix}'
    return os.path.join(root_path, out_name)


def get_crystal_array_list(file_path, batch_idx=0):
    data = load_data(file_path)
    if batch_idx == -2:
        crys_array_list = get_crystals_list(
            data['frac_coords'], data['atom_types'],
            data['lengths'], data['angles'], data['num_atoms'])
    else:
        crys_array_list = get_crystals_list(
            data['frac_coords'][batch_idx], data['atom_types'][batch_idx],
            data['lengths'][batch_idx], data['angles'][batch_idx],
            data['num_atoms'][batch_idx])

    if 'input_data_batch' in data:
        batch = data['input_data_batch']
        if isinstance(batch, dict):
            true_crystal_array_list = get_crystals_list(
                batch['frac_coords'], batch['atom_types'], batch['lengths'],
                batch['angles'], batch['num_atoms'])
        else:
            true_crystal_array_list = get_crystals_list(
                batch.frac_coords, batch.atom_types, batch.lengths,
                batch.angles, batch.num_atoms)
    else:
        true_crystal_array_list = None
    return crys_array_list, true_crystal_array_list


def get_gt_crys_ori(cif):
    structure = Structure.from_str(cif, fmt='cif')
    lattice = structure.lattice
    crys_array_dict = {
        'frac_coords': structure.frac_coords,
        'atom_types': np.array([s.Z for s in structure.species]),
        'lengths': np.array(lattice.abc),
        'angles': np.array(lattice.angles),
    }
    return AmorCrystal(crys_array_dict)


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main(args):
    gen_file_path = get_file_paths(args.root_path, 'gen', args.label)
    crys_array_list, _ = get_crystal_array_list(gen_file_path, batch_idx=0)
    print(f"Loading pred: {gen_file_path}  ({len(crys_array_list)} structures)")
    pred_crys = p_map(lambda x: AmorCrystal(x), crys_array_list)

    if args.gt_file == '':
        raise ValueError("--gt_file is required for amorphous evaluation")
    csv = pd.read_csv(args.gt_file)
    print(f"Loading GT:   {args.gt_file}  ({len(csv)} structures)")
    gt_crys = p_map(get_gt_crys_ori, csv['cif'])

    evaluator = AmorEval(pred_crys, gt_crys, n_samples=args.n_samples)
    result = evaluator.get_metrics()

    print("\n========== Summary (for paper) ==========")
    print(json.dumps(result['summary'], indent=2, default=str))

    # save
    suffix = f'_{args.label}' if args.label else ''
    metrics_out_file = os.path.join(args.root_path, f'amor_metrics{suffix}.json')
    with open(metrics_out_file, 'w') as f:
        json.dump(result, f, indent=2, default=str)
    print(f"\nFull results saved to {metrics_out_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Amorphous structure evaluation metrics')
    parser.add_argument('--root_path', required=True,
                        help='Directory containing eval_gen.pt')
    parser.add_argument('--gt_file', default='',
                        help='Ground truth CSV with cif column')
    parser.add_argument('--label', default='')
    parser.add_argument('--n_samples', type=int, default=200,
                        help='Structures to sample per set (-1 = all)')
    parser.add_argument('--tasks', nargs='+', default=['gen'])
    args = parser.parse_args()
    if args.n_samples == -1:
        args.n_samples = None
    main(args)
