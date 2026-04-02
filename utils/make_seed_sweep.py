#!/usr/bin/env python3
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

try:
    import yaml
except ImportError:
    sys.stderr.write("PyYAML is required. Install with: pip install pyyaml\n")
    raise

CONFIG_ORDER = [
    "A_random_sparse.yaml",
    "B1_reward_dense.yaml",
    "B2_reward_sparse_seeded.yaml",
    "C1_scenario_canonical_sparse.yaml",
    "C2_scenario_narrow_sparse.yaml",
    "C3_scenario_medium_sparse.yaml",
    "C4_scenario_final_sparse.yaml",
    "D1_combined_canonical_dense.yaml",
    "D2_combined_narrow_dense.yaml",
    "D3_combined_medium_sparse.yaml",
    "D4_combined_final_sparse.yaml",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate seed-specific experiment configs for the football simulation thesis project. "
            "Run this from the project root."
        )
    )
    parser.add_argument(
        "--config-root",
        default="config/experiments",
        help="Folder containing the base YAML configs.",
    )
    parser.add_argument(
        "--output-root",
        default="config/experiments/generated",
        help="Folder where seed-specific YAMLs will be written.",
    )
    parser.add_argument(
        "--results-root",
        default="results/experiments",
        help="Root folder for generated results dirs inside the YAMLs.",
    )
    parser.add_argument(
        "--entry-subdir",
        default="seed_{seed}",
        help=(
            "Subfolder pattern under output-root and results-root for each seed. "
            "Use {seed} as placeholder."
        ),
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=8,
        help="Number of seeds to generate.",
    )
    parser.add_argument(
        "--start-seed",
        type=int,
        default=0,
        help="First global_seed value.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting existing generated YAML files.",
    )
    return parser.parse_args()


STAGE_DEPENDENCIES = {
    "B2_reward_sparse_seeded.yaml": "B_stage1_reward_dense",
    "C2_scenario_narrow_sparse.yaml": "C_stage1_canonical_sparse",
    "C3_scenario_medium_sparse.yaml": "C_stage2_narrow_sparse",
    "C4_scenario_final_sparse.yaml": "C_stage3_medium_sparse",
    "D2_combined_narrow_dense.yaml": "D_stage1_canonical_dense",
    "D3_combined_medium_sparse.yaml": "D_stage2_narrow_dense",
    "D4_combined_final_sparse.yaml": "D_stage3_medium_sparse",
}


def ensure_base_configs(config_root: Path) -> None:
    missing = [name for name in CONFIG_ORDER if not (config_root / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing base config files in "
            f"{config_root}: {', '.join(missing)}"
        )


def update_results_dir(cfg: dict, seed_dir_name: str) -> None:
    base_results = cfg["results_dir"]
    cfg["results_dir"] = str(Path("results/experiments") / seed_dir_name / Path(base_results).name)


def update_seeded_weights_path(cfg: dict, source_stage_dir_name: str, seed_dir_name: str) -> None:
    cfg["seeding"]["weights_path"] = str(
        Path("results/experiments") / seed_dir_name / source_stage_dir_name / "top_weights.npy"
    )



def main() -> int:
    args = parse_args()
    project_root = Path.cwd()
    config_root = project_root / args.config_root
    output_root = project_root / args.output_root

    ensure_base_configs(config_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for seed in range(args.start_seed, args.start_seed + args.num_seeds):
        seed_dir_name = args.entry_subdir.format(seed=seed)
        seed_output_dir = output_root / seed_dir_name
        seed_output_dir.mkdir(parents=True, exist_ok=True)

        for config_name in CONFIG_ORDER:
            source_path = config_root / config_name
            target_path = seed_output_dir / config_name

            if target_path.exists() and not args.overwrite:
                raise FileExistsError(
                    f"Refusing to overwrite existing file: {target_path}. Use --overwrite if intended."
                )

            with source_path.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)

            cfg = deepcopy(cfg)
            cfg["simulation"]["global_seed"] = seed
            update_results_dir(cfg, seed_dir_name)

            if cfg.get("seeding", {}).get("enabled", False):
                source_stage_dir_name = STAGE_DEPENDENCIES[config_name]
                update_seeded_weights_path(cfg, source_stage_dir_name, seed_dir_name)

            with target_path.open("w", encoding="utf-8") as f:
                yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)

    print(f"Generated seed-specific configs under: {output_root}")
    print("Example run:")
    print(
        "  python main/main.py --config "
        f"{Path(args.output_root) / args.entry_subdir.format(seed=args.start_seed) / 'A_random_sparse.yaml'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
