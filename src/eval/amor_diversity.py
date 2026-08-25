"""
amor_diversity.py - Diversity evaluation for amorphous structure generation.

Uses CrystalNNFingerprint site descriptors averaged over each structure to
compare generated structures against ground truth in a fixed embedding space.
Outputs:
  - across-condition diversity of generated / GT sets
  - within-condition diversity across repeated samples per input condition
  - coverage / precision under GT-derived thresholds
  - Frechet distance between embedding distributions
  - PCA visualization and per-structure coordinates
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matminer.featurizers.site.fingerprint import CrystalNNFingerprint
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from scipy.linalg import sqrtm
from scipy.spatial.distance import cdist, pdist
from sklearn.decomposition import PCA
from tqdm import tqdm

import sys
sys.path.append('.')

from eval_utils import load_data, get_crystals_list, structure_validity


CrystalNNFP = CrystalNNFingerprint.from_preset("ops")


class FingerprintCrystal:
    def __init__(self, crys_array_dict, source: str):
        self.source = source
        self.frac_coords = crys_array_dict['frac_coords']
        self.atom_types = crys_array_dict['atom_types']
        self.lengths = crys_array_dict['lengths']
        self.angles = crys_array_dict['angles']
        self.dict = crys_array_dict

        if len(self.atom_types.shape) > 1:
            atom_types = np.argmax(self.atom_types, axis=-1) + 1
            self.atom_types = atom_types
            self.dict['atom_types'] = atom_types

        self.constructed = False
        self.structure_valid = False
        self.structure_invalid_reason = None
        self.min_interatomic_dist = None
        self.volume = None
        self.struct_fp = None
        self.invalid_reason = None

        self._build_structure()
        self._build_fingerprint()

    def _build_structure(self):
        if np.any(np.isnan(self.lengths)) or np.any(np.isnan(self.angles)) or np.any(np.isnan(self.frac_coords)):
            self.invalid_reason = 'nan_value'
            return
        if np.min(self.lengths) <= 0:
            self.invalid_reason = 'non_positive_lattice'
            return
        try:
            self.structure = Structure(
                lattice=Lattice.from_parameters(*(self.lengths.tolist() + self.angles.tolist())),
                species=self.atom_types,
                coords=self.frac_coords,
                coords_are_cartesian=False,
            )
        except Exception:
            self.invalid_reason = 'construction_failed'
            return
        self.volume = float(self.structure.volume)
        if self.structure.volume < 0.1:
            self.invalid_reason = 'unrealistically_small_lattice'
            self.structure_invalid_reason = 'unrealistically_small_lattice'
            return
        self.constructed = True
        self._build_structure_validity()

    def _build_structure_validity(self, cutoff=0.5):
        if not self.constructed:
            self.structure_valid = False
            if self.structure_invalid_reason is None:
                self.structure_invalid_reason = self.invalid_reason or 'not_constructed'
            return
        dist_mat = self.structure.distance_matrix
        dist_mat = dist_mat + np.diag(np.ones(dist_mat.shape[0]) * (cutoff + 10.0))
        self.min_interatomic_dist = float(dist_mat.min())
        self.structure_valid = bool(structure_validity(self.structure, cutoff=cutoff))
        if not self.structure_valid and self.structure_invalid_reason is None:
            if self.min_interatomic_dist < cutoff:
                self.structure_invalid_reason = 'atom_too_close'
            elif self.structure.volume < 0.1:
                self.structure_invalid_reason = 'unrealistically_small_lattice'
            else:
                self.structure_invalid_reason = 'structure_validity_failed'

    def _build_fingerprint(self):
        if not self.constructed:
            return
        try:
            site_fps = [CrystalNNFP.featurize(self.structure, i) for i in range(len(self.structure))]
        except Exception:
            self.invalid_reason = 'fingerprint_failed'
            return
        self.struct_fp = np.asarray(site_fps, dtype=float).mean(axis=0)


def get_file_paths(root_path, task, label='', suffix='pt'):
    if label == '':
        out_name = f'eval_{task}.{suffix}'
    else:
        out_name = f'eval_{task}_{label}.{suffix}'
    return os.path.join(root_path, out_name)


def get_crystal_array_list(file_path, batch_idx=0):
    data = load_data(file_path)
    if batch_idx == -1:
        batch_size = data['frac_coords'].shape[0]
        crys_array_list = []
        for i in range(batch_size):
            tmp_crys_array_list = get_crystals_list(
                data['frac_coords'][i],
                data['atom_types'][i],
                data['lengths'][i],
                data['angles'][i],
                data['num_atoms'][i],
            )
            crys_array_list.append(tmp_crys_array_list)
    elif batch_idx == -2:
        crys_array_list = get_crystals_list(
            data['frac_coords'],
            data['atom_types'],
            data['lengths'],
            data['angles'],
            data['num_atoms'],
        )
    else:
        crys_array_list = get_crystals_list(
            data['frac_coords'][batch_idx],
            data['atom_types'][batch_idx],
            data['lengths'][batch_idx],
            data['angles'][batch_idx],
            data['num_atoms'][batch_idx],
        )
    return crys_array_list


def get_gt_crystal(cif):
    structure = Structure.from_str(cif, fmt='cif')
    lattice = structure.lattice
    crys_array_dict = {
        'frac_coords': structure.frac_coords,
        'atom_types': np.array([site.Z for site in structure.species]),
        'lengths': np.array(lattice.abc),
        'angles': np.array(lattice.angles),
    }
    return FingerprintCrystal(crys_array_dict, source='gt')


def pairwise_stats(X):
    if len(X) < 2:
        return {}
    dists = pdist(X, metric='euclidean')
    return {
        'mean': float(dists.mean()),
        'median': float(np.median(dists)),
        'std': float(dists.std()),
        'p90': float(np.quantile(dists, 0.90)),
    }


def nearest_neighbor_dists(X):
    if len(X) < 2:
        return np.array([])
    dmat = cdist(X, X, metric='euclidean')
    np.fill_diagonal(dmat, np.inf)
    return dmat.min(axis=1)


def summarize_scalar_distribution(values):
    if not values:
        return {}
    arr = np.asarray(values, dtype=float)
    return {
        'mean': float(arr.mean()),
        'median': float(np.median(arr)),
        'std': float(arr.std()),
        'min': float(arr.min()),
        'max': float(arr.max()),
        'p10': float(np.quantile(arr, 0.10)),
        'p90': float(np.quantile(arr, 0.90)),
    }


def frechet_distance(X, Y, eps=1e-6):
    if len(X) < 2 or len(Y) < 2:
        return None

    mu_x = X.mean(axis=0)
    mu_y = Y.mean(axis=0)
    cov_x = np.cov(X, rowvar=False)
    cov_y = np.cov(Y, rowvar=False)

    cov_x = cov_x + np.eye(cov_x.shape[0]) * eps
    cov_y = cov_y + np.eye(cov_y.shape[0]) * eps

    covmean = sqrtm(cov_x @ cov_y)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    diff = mu_x - mu_y
    fd = diff @ diff + np.trace(cov_x + cov_y - 2.0 * covmean)
    return float(fd)


def compute_coverage_precision(gen_fp, gt_fp, quantiles=(0.50, 0.75, 0.90)):
    if len(gen_fp) == 0 or len(gt_fp) < 2:
        return {}

    gt_nn = nearest_neighbor_dists(gt_fp)
    if gt_nn.size == 0:
        return {}

    gt_to_gen = cdist(gt_fp, gen_fp, metric='euclidean').min(axis=1)
    gen_to_gt = cdist(gen_fp, gt_fp, metric='euclidean').min(axis=1)

    metrics = {
        'gt_nn_mean': float(gt_nn.mean()),
        'gt_to_gen_mean_min_dist': float(gt_to_gen.mean()),
        'gt_to_gen_median_min_dist': float(np.median(gt_to_gen)),
        'gen_to_gt_mean_min_dist': float(gen_to_gt.mean()),
        'gen_to_gt_median_min_dist': float(np.median(gen_to_gt)),
    }

    for q in quantiles:
        threshold = float(np.quantile(gt_nn, q))
        q_name = int(round(q * 100))
        metrics[f'coverage_recall_q{q_name}'] = float((gt_to_gen <= threshold).mean())
        metrics[f'coverage_precision_q{q_name}'] = float((gen_to_gt <= threshold).mean())
        metrics[f'coverage_threshold_q{q_name}'] = threshold

    return metrics


def write_pca_outputs(gen_fp, gt_fp, out_dir: Path, label: str):
    if len(gen_fp) == 0 or len(gt_fp) == 0:
        return None, None

    combined = np.concatenate([gen_fp, gt_fp], axis=0)
    pca = PCA(n_components=2, random_state=0)
    coords = pca.fit_transform(combined)

    gen_coords = coords[:len(gen_fp)]
    gt_coords = coords[len(gen_fp):]

    csv_path = out_dir / f'diversity_pca{label}.csv'
    png_path = out_dir / f'diversity_pca{label}.png'

    df = pd.DataFrame(
        {
            'source': ['gen'] * len(gen_coords) + ['gt'] * len(gt_coords),
            'x': coords[:, 0],
            'y': coords[:, 1],
        }
    )
    df.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(gt_coords[:, 0], gt_coords[:, 1], s=14, alpha=0.55, label='GT', color='#1f77b4')
    ax.scatter(gen_coords[:, 0], gen_coords[:, 1], s=14, alpha=0.55, label='Generated', color='#2ca02c')
    ax.set_title('CrystalNNFingerprint PCA')
    ax.set_xlabel('PC 1')
    ax.set_ylabel('PC 2')
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    return str(csv_path), str(png_path)


def extract_fps(crystals):
    valid = [c for c in crystals if c.struct_fp is not None]
    fps = np.stack([c.struct_fp for c in valid], axis=0) if valid else np.zeros((0, 0))
    return valid, fps


def summarize_invalid(crystals):
    counts = {}
    for crystal in crystals:
        reason = crystal.invalid_reason
        if reason is None:
            continue
        counts[reason] = counts.get(reason, 0) + 1
    return counts


def summarize_structure_validity(crystals):
    counts = {}
    constructed = 0
    valid = 0
    min_dists = []
    volumes = []

    for crystal in crystals:
        if crystal.constructed:
            constructed += 1
        if crystal.structure_valid:
            valid += 1
        reason = crystal.structure_invalid_reason
        if reason is not None:
            counts[reason] = counts.get(reason, 0) + 1
        if crystal.min_interatomic_dist is not None:
            min_dists.append(crystal.min_interatomic_dist)
        if crystal.volume is not None:
            volumes.append(crystal.volume)

    total = len(crystals)
    return {
        'n_total': total,
        'n_constructed': constructed,
        'constructed_rate': float(constructed / total) if total else None,
        'n_structure_valid': valid,
        'structure_valid_rate': float(valid / total) if total else None,
        'invalid_breakdown': counts,
        'min_interatomic_dist': summarize_scalar_distribution(min_dists),
        'volume': summarize_scalar_distribution(volumes),
    }


def crystal_formula(crystal):
    if getattr(crystal, 'constructed', False):
        return crystal.structure.composition.reduced_formula
    atom_types = np.asarray(crystal.atom_types).astype(int)
    counts = Counter(atom_types.tolist())
    return ' '.join(f'Z{z}:{counts[z]}' for z in sorted(counts))


def build_representative_crystals(pred_batches):
    if not pred_batches:
        return [], []

    n_conditions = len(pred_batches[0])
    rep_crystals = []
    rep_eval_indices = []
    for cond_idx in range(n_conditions):
        representative = None
        representative_eval_idx = None
        for eval_idx, batch in enumerate(pred_batches):
            crystal = batch[cond_idx]
            if crystal.struct_fp is not None:
                representative = crystal
                representative_eval_idx = eval_idx
                break
        if representative is None:
            representative = pred_batches[0][cond_idx]
            representative_eval_idx = 0
        rep_crystals.append(representative)
        rep_eval_indices.append(representative_eval_idx)
    return rep_crystals, rep_eval_indices


def compute_within_condition_metrics(pred_batches, gt_crystals):
    if not pred_batches:
        return {}, []

    n_evals = len(pred_batches)
    n_conditions = len(pred_batches[0])
    rows = []
    pairwise_means = []
    pairwise_medians = []
    pairwise_p90s = []
    valid_sample_counts = []

    gt_valid, gt_fp = extract_fps(gt_crystals)
    gt_nn = nearest_neighbor_dists(gt_fp) if len(gt_valid) > 1 else np.array([])

    for cond_idx in range(n_conditions):
        cond_samples = [pred_batches[eval_idx][cond_idx] for eval_idx in range(n_evals)]
        valid_samples = [c for c in cond_samples if c.struct_fp is not None]
        valid_sample_counts.append(len(valid_samples))

        row = {
            'condition_idx': cond_idx,
            'formula': crystal_formula(gt_crystals[cond_idx]),
            'gt_num_atoms': int(len(gt_crystals[cond_idx].atom_types)),
            'n_total_samples': n_evals,
            'n_valid_samples': len(valid_samples),
        }

        if valid_samples and gt_crystals[cond_idx].struct_fp is not None:
            valid_fps = np.stack([c.struct_fp for c in valid_samples], axis=0)
            gt_dist = cdist(valid_fps, gt_crystals[cond_idx].struct_fp[None, :], metric='euclidean')[:, 0]
            row['mean_sample_to_gt_dist'] = float(gt_dist.mean())
            row['min_sample_to_gt_dist'] = float(gt_dist.min())
        else:
            row['mean_sample_to_gt_dist'] = None
            row['min_sample_to_gt_dist'] = None

        stats = pairwise_stats(np.stack([c.struct_fp for c in valid_samples], axis=0)) if len(valid_samples) >= 2 else {}
        row['within_pairwise_mean'] = stats.get('mean')
        row['within_pairwise_median'] = stats.get('median')
        row['within_pairwise_std'] = stats.get('std')
        row['within_pairwise_p90'] = stats.get('p90')

        if stats:
            pairwise_means.append(stats['mean'])
            pairwise_medians.append(stats['median'])
            pairwise_p90s.append(stats['p90'])

        rows.append(row)

    summary = {
        'n_conditions_total': n_conditions,
        'n_conditions_with_valid_sample': int(sum(count >= 1 for count in valid_sample_counts)),
        'n_conditions_within_evaluable': int(sum(count >= 2 for count in valid_sample_counts)),
        'mean_valid_samples_per_condition': float(np.mean(valid_sample_counts)) if valid_sample_counts else None,
        'valid_samples_per_condition': summarize_scalar_distribution(valid_sample_counts),
        'within_pairwise_mean': summarize_scalar_distribution(pairwise_means),
        'within_pairwise_median': summarize_scalar_distribution(pairwise_medians),
        'within_pairwise_p90': summarize_scalar_distribution(pairwise_p90s),
    }

    if gt_nn.size > 0 and pairwise_means:
        for q in (0.50, 0.75, 0.90):
            threshold = float(np.quantile(gt_nn, q))
            q_name = int(round(q * 100))
            summary[f'collapse_threshold_q{q_name}'] = threshold
            summary[f'collapse_rate_q{q_name}'] = float((np.asarray(pairwise_means) <= threshold).mean())
    else:
        for q in (50, 75, 90):
            summary[f'collapse_threshold_q{q}'] = None
            summary[f'collapse_rate_q{q}'] = None

    return summary, rows


def maybe_subsample_conditions(pred_batches, gt_crystals, n_samples, seed):
    if n_samples is None or n_samples < 0 or n_samples >= len(gt_crystals):
        return pred_batches, gt_crystals
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(gt_crystals), size=n_samples, replace=False))
    gt_subset = [gt_crystals[i] for i in indices]
    pred_subset = [[batch[i] for i in indices] for batch in pred_batches]
    return pred_subset, gt_subset


def main(args):
    label_suffix = f'_{args.label}' if args.label else ''
    gen_file_path = args.gen_file if args.gen_file else get_file_paths(args.root_path, 'gen', args.label)
    pred_batches = get_crystal_array_list(gen_file_path, batch_idx=-1)
    num_evals = len(pred_batches)
    num_conditions = len(pred_batches[0]) if pred_batches else 0
    print(f"Loading pred: {gen_file_path} ({num_evals} samples x {num_conditions} conditions)")
    pred_crystal_batches = [
        [FingerprintCrystal(x, source='gen') for x in tqdm(batch_arrays, desc=f'Fingerprint pred eval={eval_idx}')]
        for eval_idx, batch_arrays in enumerate(pred_batches)
    ]

    csv = pd.read_csv(args.gt_file)
    print(f"Loading GT:   {args.gt_file} ({len(csv)} structures)")
    gt_crystals = [get_gt_crystal(cif) for cif in tqdm(csv['cif'], desc='Fingerprint gt')]

    pred_crystal_batches, gt_crystals = maybe_subsample_conditions(
        pred_crystal_batches, gt_crystals, args.n_samples, args.seed
    )

    representative_crystals, representative_eval_indices = build_representative_crystals(pred_crystal_batches)
    pred_valid, pred_fp = extract_fps(representative_crystals)
    gt_valid, gt_fp = extract_fps(gt_crystals)
    all_pred_crystals = [crystal for batch in pred_crystal_batches for crystal in batch]

    print(f"Representative pred fingerprinted: {len(pred_valid)}/{len(representative_crystals)}")
    print(f"GT fingerprinted:   {len(gt_valid)}/{len(gt_crystals)}")

    summary = {
        'num_evals': num_evals,
        'n_conditions_total': len(representative_crystals),
        'n_gt_total': len(gt_crystals),
        'n_pred_fingerprinted': len(pred_valid),
        'n_gt_fingerprinted': len(gt_valid),
        'pred_invalid_breakdown': summarize_invalid(representative_crystals),
        'all_pred_invalid_breakdown': summarize_invalid(all_pred_crystals),
        'gt_invalid_breakdown': summarize_invalid(gt_crystals),
        'structure_validity': {
            'pred': summarize_structure_validity(representative_crystals),
            'all_pred': summarize_structure_validity(all_pred_crystals),
            'gt': summarize_structure_validity(gt_crystals),
        },
        'representative_eval_indices': {
            str(eval_idx): representative_eval_indices.count(eval_idx)
            for eval_idx in sorted(set(representative_eval_indices))
        },
    }
    summary['pred_structure_valid_rate'] = summary['structure_validity']['pred']['structure_valid_rate']
    summary['gt_structure_valid_rate'] = summary['structure_validity']['gt']['structure_valid_rate']
    summary['all_pred_structure_valid_rate'] = summary['structure_validity']['all_pred']['structure_valid_rate']

    across_condition = {
        'pred_internal_diversity': pairwise_stats(pred_fp) if len(pred_valid) > 0 else {},
        'gt_internal_diversity': pairwise_stats(gt_fp) if len(gt_valid) > 0 else {},
    }
    if across_condition['pred_internal_diversity'].get('mean') and across_condition['gt_internal_diversity'].get('mean'):
        across_condition['relative_internal_diversity_mean'] = (
            across_condition['pred_internal_diversity']['mean'] / across_condition['gt_internal_diversity']['mean']
        )
    else:
        across_condition['relative_internal_diversity_mean'] = None

    across_condition['frechet_distance'] = frechet_distance(pred_fp, gt_fp) if len(pred_valid) and len(gt_valid) else None
    across_condition['coverage'] = compute_coverage_precision(pred_fp, gt_fp) if len(pred_valid) and len(gt_valid) else {}
    summary['across_condition'] = across_condition

    within_condition_summary, within_condition_rows = compute_within_condition_metrics(
        pred_crystal_batches, gt_crystals
    )
    summary['within_condition'] = within_condition_summary

    out_dir = Path(args.root_path)
    pca_csv, pca_png = write_pca_outputs(pred_fp, gt_fp, out_dir, label_suffix)
    if pca_csv is not None:
        summary['across_condition']['pca_csv'] = pca_csv
        summary['across_condition']['pca_png'] = pca_png

    within_csv = out_dir / f'within_condition{label_suffix}.csv'
    pd.DataFrame(within_condition_rows).to_csv(within_csv, index=False)
    summary['within_condition']['details_csv'] = str(within_csv)

    metrics_out_file = out_dir / f'diversity_metrics{label_suffix}.json'
    with open(metrics_out_file, 'w') as f:
        json.dump({'summary': summary}, f, indent=2)

    print("\n========== Diversity Summary ==========")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved metrics to {metrics_out_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Diversity evaluation using CrystalNNFingerprint embeddings.')
    parser.add_argument('--root_path', required=True, help='Directory containing eval_gen.pt')
    parser.add_argument('--gt_file', required=True, help='CSV file with CIF column for GT structures')
    parser.add_argument('--gen_file', default='', help='Optional explicit path to generated structures pt file')
    parser.add_argument('--label', default='')
    parser.add_argument('--n_samples', type=int, default=-1, help='Subsample size; -1 means use all conditions')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    main(args)
