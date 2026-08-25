"""
evaluate_ood_growth.py - OOD evaluation with masked-growth sampling.

Based on evaluate.py. For each structure in the test set, scales up the
atom counts to approximately `--target_atoms` while preserving the
composition ratio.  The model then generates structures with `sample_growth`,
which fills the final fixed lattice in staged spatial blocks.
"""
import time
import argparse
import torch
import math

from tqdm import tqdm
from pathlib import Path
from torch_geometric.data import Batch, Data

from src.common.utils import PROJECT_ROOT

from torch_geometric.loader import DataLoader

from eval_utils import load_model, lattices_to_params_shape, recommand_step_lr


def scale_batch(batch, target_atoms):
    """
    Scale atom counts in a PyG Batch so each graph has ~target_atoms atoms.

    For each graph i with original num_atoms[i], compute
        scale = target_atoms / num_atoms[i]
    then repeat each atom type by that scale (rounded to nearest int, min 1).

    Returns a new Batch with updated num_atoms, atom_types, batch index,
    and num_nodes. Other per-graph attributes (rdf, etc.) are kept as-is.
    """
    device = batch.num_atoms.device
    data_list = batch.to_data_list()
    new_data_list = []

    for data in data_list:
        orig_num = data.num_atoms.item() if data.num_atoms.dim() == 0 else data.num_atoms.sum().item()
        scale = target_atoms / orig_num
        scale = max(scale, 1.0)
        int_scale = max(1, round(scale))

        # Repeat atom types
        new_atom_types = data.atom_types.repeat(int_scale)
        new_num_atoms = new_atom_types.shape[0]

        # Scale lattice lengths by cube root of scale to preserve density
        # (volume ~ N, so lengths ~ N^(1/3))
        length_scale = (new_num_atoms / orig_num) ** (1.0 / 3.0)
        orig_lengths = data.lengths if hasattr(data, 'lengths') and data.lengths is not None else torch.ones(1, 3)
        new_lengths = orig_lengths * length_scale

        # Build new Data with scaled fields
        new_data = Data(
            atom_types=new_atom_types,
            num_atoms=torch.tensor(new_num_atoms, dtype=data.num_atoms.dtype),
            num_nodes=new_num_atoms,
            # Placeholder frac_coords (sample() will init randomly anyway)
            frac_coords=torch.rand(new_num_atoms, 3),
            lengths=new_lengths,
            angles=data.angles if hasattr(data, 'angles') and data.angles is not None else torch.ones(1, 3) * 90.0,
        )

        # Copy rdf if exists (per-graph, shape [1, 96])
        if hasattr(data, 'rdf') and data.rdf is not None:
            new_data.rdf = data.rdf

        # Preserve graph-level conditions for conditional decoders.
        if hasattr(data, 'y') and data.y is not None:
            new_data.y = data.y

        # Copy edge_index placeholder (will be rebuilt by model if needed)
        if hasattr(data, 'edge_index') and data.edge_index is not None:
            new_data.edge_index = data.edge_index

        new_data_list.append(new_data)

    new_batch = Batch.from_data_list(new_data_list)
    return new_batch


def parse_growth_stages(stages):
    if stages is None or stages == '':
        return None
    return [float(x.strip()) for x in stages.split(',') if x.strip()]


def generate(loader, model, num_evals, target_atoms, step_lr=1e-5,
             scale_predict_lattice=True, growth_stages=None,
             growth_num_steps_per_stage=None):

    # For old one-stage flow models, patch predict_lattice to scale the
    # lattice proportionally so density is preserved when atom count increases.
    #
    # Do NOT do this for two-stage models whose predict_lattice already
    # includes explicit num_atoms^(1/3) scaling, otherwise OOD evaluation
    # applies the size scaling twice.
    if (scale_predict_lattice
            and hasattr(model, 'decoder')
            and hasattr(model.decoder, 'predict_lattice')):
        _orig_predict_lattice = model.decoder.predict_lattice

        def _scaled_predict_lattice(atom_types, num_atoms, node2graph):
            # Use original num_atoms to get the base lattice prediction,
            # then scale by cube root of the actual/original atom count ratio.
            # Since we can't easily recover the original num_atoms here,
            # we store it on the batch and retrieve it in the closure.
            lattice = _orig_predict_lattice(atom_types, num_atoms, node2graph)
            # _ood_length_scales is set per batch in the loop below
            if hasattr(generate, '_ood_length_scales'):
                scales = generate._ood_length_scales  # [B, 1, 1]
                lattice = lattice * scales
            return lattice

        model.decoder.predict_lattice = _scaled_predict_lattice

    frac_coords = []
    num_atoms = []
    atom_types = []
    lattices = []
    input_data_list = []
    for idx, batch in enumerate(loader):

        if torch.cuda.is_available():
            batch.cuda()

        # Compute per-graph length scale before scaling the batch
        orig_num_atoms = batch.num_atoms.clone()

        # Scale up atom counts
        batch = scale_batch(batch, target_atoms)
        if torch.cuda.is_available():
            batch = batch.cuda()

        # Compute length scale: (new_N / orig_N)^(1/3) for each graph
        new_num_atoms_per_graph = batch.num_atoms
        device = new_num_atoms_per_graph.device
        orig_num_atoms = orig_num_atoms.to(device)
        length_scales = (new_num_atoms_per_graph.float() / orig_num_atoms.float()).pow(1.0 / 3.0)
        generate._ood_length_scales = length_scales.view(-1, 1, 1)

        batch_frac_coords, batch_num_atoms, batch_atom_types = [], [], []
        batch_lattices = []
        for eval_idx in range(num_evals):

            print(f'batch {idx} / {len(loader)}, sample {eval_idx} / {num_evals}')
            if not hasattr(model, 'sample_growth'):
                raise AttributeError(
                    f'{model.__class__.__module__}.{model.__class__.__name__} '
                    'does not implement sample_growth(); use evaluate_ood.py instead.'
                )
            outputs, traj = model.sample_growth(
                batch,
                step_lr=step_lr,
                growth_stages=growth_stages,
                num_steps_per_stage=growth_num_steps_per_stage,
            )
            batch_frac_coords.append(outputs['frac_coords'].detach().cpu())
            batch_num_atoms.append(outputs['num_atoms'].detach().cpu())
            batch_atom_types.append(outputs['atom_types'].detach().cpu())
            batch_lattices.append(outputs['lattices'].detach().cpu())

        frac_coords.append(torch.stack(batch_frac_coords, dim=0))
        num_atoms.append(torch.stack(batch_num_atoms, dim=0))
        atom_types.append(torch.stack(batch_atom_types, dim=0))
        lattices.append(torch.stack(batch_lattices, dim=0))

        input_data_list = input_data_list + batch.to_data_list()

    frac_coords = torch.cat(frac_coords, dim=1)
    num_atoms = torch.cat(num_atoms, dim=1)
    atom_types = torch.cat(atom_types, dim=1)
    lattices = torch.cat(lattices, dim=1)
    lengths, angles = lattices_to_params_shape(lattices)
    input_data_batch = Batch.from_data_list(input_data_list)

    return (
        frac_coords, atom_types, lattices, lengths, angles, num_atoms, input_data_batch
    )


def main(args) -> None:
    model_path = Path(args.model_path)
    model, test_loader, cfg = load_model(
        model_path, load_data=True, ckpt_path=args.ckpt_path)

    if torch.cuda.is_available():
        model.to('cuda')

    model_module = model.__class__.__module__
    self_scaling_lattice_modules = {
        'src.pl_modules.flow_two_stage',
        'src.pl_modules.flow_cart_two_stage',
        'src.pl_modules.flow_cart_masked_growth',
    }
    has_self_scaling_lattice = model_module in self_scaling_lattice_modules
    scale_predict_lattice = not args.disable_predict_lattice_scaling
    if has_self_scaling_lattice and scale_predict_lattice:
        print(f'Detected {model_module} model; disabling extra predict_lattice '
              'OOD scaling to avoid double scaling.')
        scale_predict_lattice = False
    elif scale_predict_lattice:
        print('Using extra predict_lattice OOD scaling in evaluate_ood.py.')
    else:
        print('Extra predict_lattice OOD scaling disabled by flag.')

    # Rebuild test_loader with small batch_size to avoid OOM
    # (each structure will have ~target_atoms after scaling)
    test_loader = DataLoader(
        test_loader.dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=0,
    )

    growth_stages = parse_growth_stages(args.growth_stages)
    print(f'Growth OOD Evaluation: target_atoms={args.target_atoms}, batch_size={args.batch_size}, '
          f'growth_stages={growth_stages}, growth_num_steps_per_stage={args.growth_num_steps_per_stage}')

    step_lr = args.step_lr if args.step_lr >= 0 else recommand_step_lr['csp' if args.num_evals == 1 else 'csp_multi'][args.dataset]

    start_time = time.time()
    (frac_coords, atom_types, lattices, lengths, angles, num_atoms, input_data_batch) = generate(
        test_loader, model, args.num_evals, args.target_atoms, step_lr,
        scale_predict_lattice=scale_predict_lattice,
        growth_stages=growth_stages,
        growth_num_steps_per_stage=args.growth_num_steps_per_stage)

    label = args.label if args.label else f'ood_{args.target_atoms}'
    diff_out_name = f'eval_crys_{label}.pt'

    torch.save({
        'eval_setting': args,
        'input_data_batch': input_data_batch,
        'frac_coords': frac_coords,
        'num_atoms': num_atoms,
        'atom_types': atom_types,
        'lattices': lattices,
        'lengths': lengths,
        'angles': angles,
        'time': time.time() - start_time,
        'target_atoms': args.target_atoms,
    }, model_path / diff_out_name)
    print(f'Saved to {model_path / diff_out_name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--ckpt_path', default=None,
                        help='Checkpoint file to load; config/scalers are read from model_path')
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--target_atoms', type=int, default=3000,
                        help='Target number of atoms per structure')
    parser.add_argument('--step_lr', default=-1, type=float)
    parser.add_argument('--num_evals', default=1, type=int)
    parser.add_argument('--label', default='')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size for generation (use 1 for large target_atoms)')
    parser.add_argument('--growth_stages', default='0.25,0.5,0.75,1.0',
                        help='Comma-separated cumulative atom fractions for staged growth')
    parser.add_argument('--growth_num_steps_per_stage', type=int, default=None,
                        help='Flow steps per growth stage; defaults to model config')
    parser.add_argument('--disable_predict_lattice_scaling', action='store_true',
                        help='Disable the OOD-time monkey patch that rescales decoder.predict_lattice')
    args = parser.parse_args()
    main(args)
