"""Random-init baseline generation without coordinate updates.

Usage:
  python src/eval/evaluate_random_init.py \
    --model_path /path/to/ckpt_dir \
    --ckpt_path /path/to/best.ckpt \
    --dataset AINC_quench \
    --label random_id
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch, Data

from eval_utils import load_model, lattices_to_params_shape
from src.common.data_utils import lattice_params_to_matrix_torch
from src.common.rdf import rdf_batch


def scale_batch(batch, target_atoms):
    """Scale a PyG Batch to around target_atoms by repeating atom types.

    Keep target fraction coordinates in `gt_frac_coords` (repeated by the same
    factor) so that losses can be evaluated against a scaled target for each
    structure. Coordinates fed to the generator are overwritten by fresh uniform
    noise.
    """
    data_list = batch.to_data_list()
    new_data_list = []
    for data in data_list:
        orig_num = data.num_atoms.item() if data.num_atoms.dim() == 0 else data.num_atoms.sum().item()
        int_scale = max(1, round(target_atoms / orig_num))
        if int_scale <= 1:
            gt_frac = data.gt_frac_coords if hasattr(data, "gt_frac_coords") else data.frac_coords
            new_data = Data(
                atom_types=data.atom_types,
                frac_coords=data.frac_coords,
                gt_frac_coords=gt_frac % 1.0,
                num_atoms=data.num_atoms,
                num_nodes=data.num_nodes,
                lengths=data.lengths,
                angles=data.angles,
                rdf=data.rdf if hasattr(data, "rdf") else None,
            )
            if hasattr(data, "y") and data.y is not None:
                new_data.y = data.y
            if hasattr(data, "edge_index") and data.edge_index is not None:
                new_data.edge_index = data.edge_index
            if hasattr(data, "lattice") and data.lattice is not None:
                new_data.lattice = data.lattice
            new_data_list.append(new_data)
            continue

        gt_frac = data.frac_coords.repeat(int_scale, 1)
        new_atom_types = data.atom_types.repeat(int_scale)
        new_num_atoms = new_atom_types.shape[0]

        length_scale = (new_num_atoms / orig_num) ** (1.0 / 3.0)
        new_lengths = data.lengths * length_scale

        new_data = Data(
            atom_types=new_atom_types,
            frac_coords=torch.rand(new_num_atoms, 3, dtype=data.frac_coords.dtype),
            gt_frac_coords=gt_frac % 1.0,
            num_atoms=torch.tensor(new_num_atoms, dtype=data.num_atoms.dtype),
            num_nodes=new_num_atoms,
            lengths=new_lengths,
            angles=data.angles,
            rdf=data.rdf if hasattr(data, "rdf") else None,
        )
        if hasattr(data, "y") and data.y is not None:
            new_data.y = data.y
        if hasattr(data, "edge_index") and data.edge_index is not None:
            new_data.edge_index = data.edge_index
        if hasattr(data, "lattice") and data.lattice is not None:
            new_data.lattice = data.lattice

        new_data_list.append(new_data)

    return Batch.from_data_list(new_data_list)


def compute_losses_for_init(model, batch, init_frac):
    gt_lattice = lattice_params_to_matrix_torch(batch.lengths, batch.angles).to(init_frac.device)
    gt_frac = batch.gt_frac_coords if hasattr(batch, "gt_frac_coords") else batch.frac_coords

    times = model.uniform_sample_t(batch.num_graphs, init_frac.device)
    time_emb = model.time_embedding(times)
    c1 = times

    pred_lattice = model.decoder.predict_lattice(
        batch.atom_types,
        batch.num_atoms,
        batch.batch,
        **model.decoder_lattice_condition_kwargs(batch),
    )
    loss_lattice_init = F.mse_loss(pred_lattice, gt_lattice)
    loss_lattice_init = model.clip_loss(loss_lattice_init)

    if hasattr(model, "build_species_matched_flow_target"):
        matched_frac_coords, optimal_delta_f = model.build_species_matched_flow_target(
            rand_f=init_frac,
            frac_coords=gt_frac,
            atom_types=batch.atom_types,
            num_atoms=batch.num_atoms,
            batch_idx=batch.batch,
            lattices=gt_lattice,
        )
    else:
        delta_f = (init_frac - gt_frac) % 1.0
        rev_delta_f = delta_f - 1.0
        optimal_delta_f = torch.where(delta_f <= torch.abs(rev_delta_f), delta_f, rev_delta_f)
        optimal_delta_f = model.de_translation(optimal_delta_f, batch.batch)
        matched_frac_coords = gt_frac

    c1_per_atom = c1.repeat_interleave(batch.num_atoms)[:, None]
    input_frac_coords = (matched_frac_coords + c1_per_atom * optimal_delta_f) % 1.0

    decoder_out = model.decoder(
        time_emb,
        batch.atom_types,
        input_frac_coords,
        gt_lattice,
        batch.num_atoms,
        batch.batch,
        ref_lattice=gt_lattice,
        **model.decoder_condition_kwargs(batch),
    )
    pred_field = decoder_out[1] if isinstance(decoder_out, (tuple, list)) else decoder_out
    pred_field = model.de_translation(pred_field, batch.batch)

    if hasattr(model, "frac_vec_to_cart") and hasattr(model, "cart_vec_to_frac"):
        pred_cart = pred_field
        target_cart = model.frac_vec_to_cart(-optimal_delta_f, gt_lattice, batch.batch)
        loss_coord = F.mse_loss(pred_cart, target_cart)
        loss_coord = model.clip_loss(loss_coord)

        if getattr(model, "use_rdf_loss", False) and getattr(model.hparams, "cost_rdf", 0.0) > 0:
            pred_frac = model.cart_vec_to_frac(pred_cart, gt_lattice, batch.batch)
            pred_optimal_delta_f = -pred_frac
            pred_f1 = (init_frac - pred_optimal_delta_f) % 1.0
            pred_rdf = rdf_batch(pred_f1, gt_lattice, batch.batch)
            loss_rdf = F.mse_loss(pred_rdf, batch.rdf)
            loss_rdf = model.clip_loss(loss_rdf)
        else:
            loss_rdf = torch.tensor(0.0, device=init_frac.device)
    else:
        pred_f = pred_field
        loss_coord = F.mse_loss(pred_f, -optimal_delta_f)
        loss_coord = model.clip_loss(loss_coord)
        if getattr(model, "use_rdf_loss", False) and getattr(model.hparams, "cost_rdf", 0.0) > 0:
            pred_f1 = (init_frac + pred_f) % 1.0
            pred_rdf = rdf_batch(pred_f1, gt_lattice, batch.batch)
            loss_rdf = F.mse_loss(pred_rdf, batch.rdf)
            loss_rdf = model.clip_loss(loss_rdf)
        else:
            loss_rdf = torch.tensor(0.0, device=init_frac.device)

    cost_lattice = getattr(model.hparams, "cost_lattice_init", 1.0)
    cost_coord = getattr(model.hparams, "cost_coord", 1.0)
    cost_rdf = getattr(model.hparams, "cost_rdf", 0.0)
    cost_total = cost_lattice + cost_coord + cost_rdf
    if cost_total <= 0:
        cost_total = 1.0
    loss = (
        cost_lattice / cost_total * loss_lattice_init
        + cost_coord / cost_total * loss_coord
        + cost_rdf / cost_total * loss_rdf
    )

    return pred_lattice, loss_lattice_init, loss_coord, loss_rdf, loss


def generate_random_init(model, loader, num_evals, ood_target=None):
    frac_coords = []
    num_atoms = []
    atom_types = []
    lattices = []
    input_data_list = []
    loss_records = {"lattice_init": [], "coord": [], "rdf": [], "total": []}

    for idx, batch in enumerate(loader):
        if torch.cuda.is_available():
            batch = batch.to(model.device)

        if ood_target is not None and ood_target > 0:
            batch = scale_batch(batch, ood_target)
            if torch.cuda.is_available():
                batch = batch.to(model.device)

        batch_lattice = []
        batch_frac = []
        batch_num = []
        batch_atoms = []

        for eval_idx in range(num_evals):
            print(f"batch {idx} / {len(loader)}, sample {eval_idx} / {num_evals}")
            init_frac = torch.rand((batch.num_nodes, 3), device=model.device, dtype=batch.frac_coords.dtype)
            out, _ = model.sample(batch, num_steps=1, x_T=init_frac)

            pred_lattice = out["lattices"]
            pred_lc, loss_lc, loss_c, loss_rdf, loss_total = compute_losses_for_init(
                model, batch, init_frac
            )
            # pred_lattice can be compared directly with lattice target.

            batch_frac.append(out["frac_coords"].detach().cpu())
            batch_num.append(out["num_atoms"].detach().cpu())
            batch_atoms.append(out["atom_types"].detach().cpu())
            batch_lattice.append(pred_lattice.detach().cpu())

            loss_records["lattice_init"].append(float(loss_lc.item()))
            loss_records["coord"].append(float(loss_c.item()))
            loss_records["rdf"].append(float(loss_rdf.item()))
            loss_records["total"].append(float(loss_total.item()))

        frac_coords.append(torch.stack(batch_frac, dim=0))
        num_atoms.append(torch.stack(batch_num, dim=0))
        atom_types.append(torch.stack(batch_atoms, dim=0))
        lattices.append(torch.stack(batch_lattice, dim=0))
        input_data_list.extend(batch.to_data_list())

    frac_coords = torch.cat(frac_coords, dim=1)
    num_atoms = torch.cat(num_atoms, dim=1)
    atom_types = torch.cat(atom_types, dim=1)
    lattices = torch.cat(lattices, dim=1)
    lengths, angles = lattices_to_params_shape(lattices)
    input_data_batch = Batch.from_data_list(input_data_list)

    return frac_coords, num_atoms, atom_types, lattices, lengths, angles, input_data_batch, loss_records


def main(args):
    torch.manual_seed(args.seed)

    model_path = Path(args.model_path)
    model, test_loader, _ = load_model(
        model_path,
        load_data=True,
        ckpt_path=args.ckpt_path,
        eval_dataset=args.dataset,
        eval_batch_size=args.batch_size,
    )
    if torch.cuda.is_available():
        model = model.to("cuda")

    # rebuild loader with exact batch size requested
    test_loader = DataLoader(
        test_loader.dataset,
        shuffle=False,
        batch_size=args.batch_size,
        num_workers=0,
    )

    start_time = time.time()
    frac_coords, num_atoms, atom_types, lattices, lengths, angles, input_data_batch, loss_records = generate_random_init(
        model,
        test_loader,
        num_evals=args.num_evals,
        ood_target=args.target_atoms,
    )
    elapsed = time.time() - start_time

    out_name = f"eval_crys_{args.label}.pt" if args.label else "eval_crys.pt"
    out_path = model_path / out_name
    torch.save(
        {
            "eval_setting": vars(args),
            "input_data_batch": input_data_batch,
            "frac_coords": frac_coords,
            "num_atoms": num_atoms,
            "atom_types": atom_types,
            "lattices": lattices,
            "lengths": lengths,
            "angles": angles,
            "time": elapsed,
            "target_atoms": args.target_atoms,
            "loss_records": loss_records,
        },
        out_path,
    )

    summary = {}
    for k, v in loss_records.items():
        if len(v) == 0:
            continue
        t = torch.tensor(v, dtype=torch.float32)
        summary[k] = {
            "mean": float(t.mean().item()),
            "std": float(t.std(unbiased=False).item()),
        }
    summary_path = model_path / f"random_loss_summary_{args.label}.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # keep the existing amor_metrics naming convention.
    link_path = model_path / f"eval_gen_{args.label}.pt"
    if not link_path.exists():
        os.symlink(out_name, str(link_path))

    print(f"Saved generation: {out_path}")
    print(f"Saved loss summary: {summary_path}")
    print(f"mean losses: {summary}")
    print(f"Elapsed: {elapsed:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True, help="Directory containing hparams.yaml")
    parser.add_argument("--ckpt_path", default=None)
    parser.add_argument("--dataset", required=True, help="Dataset name in conf (e.g., AINC_quench)")
    parser.add_argument("--target_atoms", type=int, default=-1, help="OOD target atom count; <1 means in-domain")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_evals", type=int, default=1)
    parser.add_argument("--label", required=True, help="Output file prefix, e.g. random_id/random_ood_300")
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
