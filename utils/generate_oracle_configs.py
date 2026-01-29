from pathlib import Path
from typing import Annotated
from itertools import combinations

import typer
import yaml
from torchtune.utils import get_logger

from mashup_learning.script_utils import create_merging_config, save_config_file


app = typer.Typer(
    help="Generate oracle merging configs for all combinations of k checkpoints"
)
logger = get_logger("INFO")


def get_training_dataset_info(checkpoint_path: str) -> str | None:
    """Get the dataset this checkpoint was trained on by reading its config."""
    checkpoint_path_obj = Path(checkpoint_path)
    training_output_dir = checkpoint_path_obj.parent
    config_path = training_output_dir / "config.yaml"

    if not config_path.exists():
        logger.debug(f"Config file not found at {config_path}")
        return None

    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        dataset_config = config.get("dataset", {})
        dataset_repo_id = dataset_config.get("dataset_repo_id")

        return dataset_repo_id
    except Exception as e:
        logger.warning(f"Failed to read config from {config_path}: {e}")
        return None


def get_all_checkpoint_paths(
    checkpoint_dir: str, checkpoint_pattern: str = "adapter_epoch_0.pt"
) -> list[str]:
    """Scan directory recursively for checkpoint files."""
    checkpoint_dir_path = Path(checkpoint_dir)

    if not checkpoint_dir_path.exists():
        raise ValueError(f"Checkpoint directory not found: {checkpoint_dir}")

    # Find all matching checkpoint files recursively
    checkpoints = list(checkpoint_dir_path.rglob(checkpoint_pattern))
    checkpoints = [str(ckpt) for ckpt in checkpoints]

    logger.info(
        f"Found {len(checkpoints)} checkpoints matching '{checkpoint_pattern}' in {checkpoint_dir}"
    )
    return checkpoints


def filter_available_checkpoints(
    all_checkpoints: list[str], exclude_dataset: str
) -> list[str]:
    """Get checkpoints NOT trained on exclude_dataset."""
    available = []

    for ckpt in all_checkpoints:
        training_dataset = get_training_dataset_info(ckpt)

        if training_dataset is None:
            logger.warning(f"Could not determine training dataset for {ckpt}, skipping")
            continue

        if training_dataset != exclude_dataset:
            available.append(ckpt)

    return available


def generate_checkpoint_combinations(
    available_checkpoints: list[str], k: int
) -> list[tuple[str, ...]]:
    """Generate all C(N, k) combinations of checkpoints."""
    return list(combinations(available_checkpoints, k))


def get_checkpoint_short_name(checkpoint_path: str) -> str:
    """Extract a short identifier from checkpoint path for naming."""
    # Get the parent directory name (usually the dataset name)
    return Path(checkpoint_path).parent.name


def generate_config_name(
    base_config_path: Path,
    k: int,
    method: str,
    target_dataset_repo_id: str,
    selected_checkpoints: list[str],
) -> str:
    """Generate descriptive config name with checkpoint identifiers."""
    base_name = base_config_path.stem
    dataset_suffix = target_dataset_repo_id.replace("/", "_")

    # Create short names from checkpoints for filename
    checkpoint_names = [
        get_checkpoint_short_name(ckpt) for ckpt in selected_checkpoints
    ]
    checkpoint_str = "+".join(sorted(checkpoint_names))

    # Truncate if too long
    if len(checkpoint_str) > 100:
        checkpoint_str = checkpoint_str[:100] + "..."

    return f"{base_name}_oracle_k{k}_{method}_{dataset_suffix}_{checkpoint_str}"


# create_merging_config and save_config_file are now imported from script_utils


@app.command()
def main(
    checkpoint_dir: Annotated[
        str, typer.Option(help="Directory containing checkpoints to scan")
    ],
    base_config: Annotated[
        str, typer.Option(help="Base merging config YAML file to use as template")
    ],
    output_dir: Annotated[
        str, typer.Option(help="Directory to save generated config files")
    ],
    k: Annotated[int, typer.Option(help="Number of checkpoints per combination")],
    method: Annotated[
        str,
        typer.Option(
            help="Merging method (Average, DareTies, Average_Full, DareTies_Full, etc.)"
        ),
    ],
    checkpoint_pattern: Annotated[
        str, typer.Option(help="Checkpoint file pattern to search for")
    ] = "adapter_epoch_0.pt",
) -> None:
    """Generate oracle merging configs for all combinations of k checkpoints.

    For each target dataset, this generates configs for all possible combinations
    of k checkpoints from other datasets. This creates an oracle experiment where
    we can evaluate all possible merges.
    """

    logger.info(f"Scanning for checkpoints in {checkpoint_dir}")
    all_checkpoints = get_all_checkpoint_paths(checkpoint_dir, checkpoint_pattern)

    if len(all_checkpoints) == 0:
        logger.error("No checkpoints found in CSV")
        raise typer.Exit(code=1)

    # Define target datasets (hardcoded for now, could be parameterized)
    dataset_configs: list[dict] = [
        {"dataset_repo_id": "allenai/ai2_arc", "dataset_name": "ARC-Easy"},
        {"dataset_repo_id": "piqa", "dataset_name": ""},
        {"dataset_repo_id": "tau/commonsense_qa", "dataset_name": ""},
        {"dataset_repo_id": "allenai/openbookqa", "dataset_name": "main"},
        {"dataset_repo_id": "social_i_qa", "dataset_name": ""},
        {"dataset_repo_id": "winogrande", "dataset_name": "winogrande_xl"},
        {"dataset_repo_id": "Rowan/hellaswag", "dataset_name": ""},
        {"dataset_repo_id": "allenai/math_qa", "dataset_name": ""},
    ]

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    base_config_path = Path(base_config)

    total_configs = 0

    logger.info(f"Generating oracle configs with k={k}, method={method}")
    logger.info("=" * 80)

    # For each target dataset
    for dataset_config in dataset_configs:
        target_repo_id = dataset_config["dataset_repo_id"]
        target_name = dataset_config["dataset_name"]

        logger.info(f"\nProcessing target dataset: {target_repo_id}")

        # Get available checkpoints (exclude those trained on target)
        available = filter_available_checkpoints(all_checkpoints, target_repo_id)

        if len(available) < k:
            logger.warning(
                f"Not enough checkpoints for {target_repo_id}: "
                f"need {k}, have {len(available)}. Skipping."
            )
            continue

        # Generate all combinations
        combos = generate_checkpoint_combinations(available, k)

        logger.info(
            f"  Available checkpoints: {len(available)}\n"
            f"  Combinations C({len(available)},{k}): {len(combos)}"
        )

        # For each combination, create config
        for combo in combos:
            config = create_merging_config(
                base_config_path=base_config_path,
                selected_checkpoints=list(combo),
                merge_method=method,
                dataset_repo_id=target_repo_id,
                dataset_name=target_name,
            )

            config_name = generate_config_name(
                base_config_path=base_config_path,
                k=k,
                method=method,
                target_dataset_repo_id=target_repo_id,
                selected_checkpoints=list(combo),
            )

            output_path = output_dir_path / f"{config_name}.yaml"
            save_config_file(config, output_path)
            total_configs += 1

        logger.info(f"  ✓ Generated {len(combos)} configs")

    logger.info("=" * 80)
    logger.info(f"✓ Total configs generated: {total_configs}")
    logger.info(f"✓ Saved to: {output_dir_path}")


if __name__ == "__main__":
    app()
