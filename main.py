"""Run the paper's GeoCausal main model with independent validation selection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean, stdev
import torch
from geocausal.data import load_new_network_data, required_data_files
from geocausal.train import train_one
from geocausal.utils import ensure_dir, save_json, set_seed, _write_csv

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=["computers", "photo", "flickr"], required=True
    )
    parser.add_argument("--level", choices=["L", "M", "H"], default="M")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("./"),
        help="Prepared data root (default: ./, relative to the working directory).",
    )
    parser.add_argument("--exp-ids", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:0")
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--threads", type=int, default=4)
    cli = parser.parse_args()
    if cli.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(cli.threads)
    try:
        exp_ids = [int(x.strip()) for x in cli.exp_ids.split(",")]
    except ValueError:
        parser.error("--exp-ids must be comma-separated integers from 0 to 9")
    if (
        not exp_ids
        or len(set(exp_ids)) != len(exp_ids)
        or any(x not in range(10) for x in exp_ids)
    ):
        parser.error("--exp-ids must be distinct integers from 0 to 9")
    config = json.loads((ROOT / "configs/main.json").read_text())
    dataset = config["datasets"][cli.dataset]
    strength = dataset["strengths"][cli.level]
    version = f"{dataset['version_prefix']}_geo_strength_v1_k{strength}"
    args = argparse.Namespace(**config["training"], device=cli.device)
    out = cli.output_dir / cli.dataset / cli.level
    
    for exp_id in exp_ids:
        if (out / f"exp_{exp_id}").exists():
            parser.error(
                f'{out / f"exp_{exp_id}"} already exists. Choose a new --output-dir.'
            )
    
    for exp_id in exp_ids:
        required_data_files(cli.data_root, dataset["name"], exp_id, version)
    ensure_dir(out)
    save_json(
        {
            "dataset": dataset,
            "level": cli.level,
            "data_version": version,
            "data_root": str(cli.data_root),
            "exp_ids": exp_ids,
            "model_seed_base": config["model_seed_base"],
            "training": vars(args),
        },
        out / "config.json",
    )
    rows = []
    for exp_id in exp_ids:
        seed = config["model_seed_base"] + exp_id
        set_seed(seed)
        data = load_new_network_data(cli.data_root, dataset["name"], exp_id, version)
        summary = train_one(
            dataset["lambda_m"], data, args, ensure_dir(out / f"exp_{exp_id}"), seed
        )
        rows.append(
            {
                "exp_id": exp_id,
                "model_seed": seed,
                "best_epoch": summary["best_epoch"],
                **{
                    k: summary[k]
                    for k in [
                        "val_pehe",
                        "val_ate_err",
                        "test_pehe",
                        "test_ate_err",
                        "test_factual_mse",
                    ]
                },
            }
        )
        _write_csv(out / "runs.csv", rows)
    aggregate = {}
    for metric in ["test_pehe", "test_ate_err", "test_factual_mse"]:
        values = [r[metric] for r in rows]
        aggregate[metric] = {
            "mean": mean(values),
            "sample_std": stdev(values) if len(values) > 1 else None,
            "n": len(values),
        }
    save_json(aggregate, out / "aggregate.json")
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()
