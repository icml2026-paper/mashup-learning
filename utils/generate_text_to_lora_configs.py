from pathlib import Path
from typing import Any

import yaml
from torchtune.utils import get_logger

logger = get_logger("INFO")


TEXT2LORA_CONFIGS: list[dict[str, str]] = [
    {
        "dataset_repo_id": "allenai/ai2_arc",
        "dataset_name": "ARC-Easy",
        "adapters_folder": "adapters/text-to-lora/ai2_arc_ARC-Easy",
    },
    {
        "dataset_repo_id": "piqa",
        "dataset_name": "",
        "adapters_folder": "adapters/text-to-lora/piqa_piqa",
    },
    # {
    #     "dataset_repo_id": "commonsense_qa",
    #     "dataset_name": "",
    #     "adapters_folder": "adapters/text-to-lora/ai2_arc_ARC-Easy"
    # },
    {
        "dataset_repo_id": "allenai/openbookqa",
        "dataset_name": "main",
        "adapters_folder": "adapters/text-to-lora/openbookqa_main",
    },
    # {
    #     "dataset_repo_id": "social_i_qa",
    #     "dataset_name": "",
    #     "adapters_folder": "adapters/text-to-lora/ai2_arc_ARC-Easy"
    # },
    {
        "dataset_repo_id": "winogrande",
        "dataset_name": "winogrande_xl",
        "adapters_folder": "adapters/text-to-lora/winogrande_winogrande_xl",
    },
    {
        "dataset_repo_id": "Rowan/hellaswag",
        "dataset_name": "",
        "adapters_folder": "adapters/text-to-lora/hellaswag_hellaswag",
    },
    {
        "dataset_repo_id": "allenai/math_qa",
        "dataset_name": "",
        "adapters_folder": "adapters/text-to-lora/math_qa_math_qa",
    },
]


def find_adapter_files(adapters_folder: Path) -> list[str]:
    adapter_files = []

    if not adapters_folder.exists():
        logger.warning(f"Adapter folder does not exist: {adapters_folder}")
        return adapter_files

    for adapter_file in adapters_folder.glob("*.pt"):
        adapter_files.append(str(adapter_file))

    adapter_files.sort()
    return adapter_files


def create_merging_config(
    base_config_path: Path,
    adapter_path: str,
    dataset_repo_id: str,
    dataset_name: str | None,
    output_dir_suffix: str,
) -> dict[str, Any]:
    with open(base_config_path, "r") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    config["adapter_finals"] = [adapter_path]

    config["dataset"] = {
        "dataset_repo_id": dataset_repo_id,
        "dataset_name": dataset_name,
    }

    config["output_dir"] = (Path("results/Text2Lora") / output_dir_suffix).as_posix()
    config["merging_method"] = "Average"

    return config


def main():
    base_config_path = Path("configs/basic_lora_mistral_v2_compare_t2l.yaml")

    output_dir = Path("configs_auto/text2lora_inits")
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Generating Text2Lora merging configs...")
    logger.info(f"Base config: {base_config_path}")
    logger.info(f"Output directory: {output_dir}")

    total_configs = 0

    for config_entry in TEXT2LORA_CONFIGS:
        dataset_repo_id = config_entry["dataset_repo_id"]
        dataset_name = config_entry["dataset_name"]
        adapters_folder = Path(config_entry["adapters_folder"])

        logger.info(
            f"Processing: {dataset_repo_id}:{dataset_name if dataset_name else ''}"
        )
        logger.info(f"Adapter folder: {adapters_folder}")

        adapter_files = find_adapter_files(adapters_folder)

        if not adapter_files:
            logger.warning(f"  No adapter files found in {adapters_folder}")
            continue

        logger.info(f"  Found {len(adapter_files)} adapter(s)")

        for adapter_path in adapter_files:
            adapter_file = Path(adapter_path)
            adapter_name = adapter_file.stem

            output_dir_suffix = f"text2lora_{adapter_name}"

            config = create_merging_config(
                base_config_path=base_config_path,
                adapter_path=adapter_path,
                dataset_repo_id=dataset_repo_id,
                dataset_name=dataset_name,
                output_dir_suffix=output_dir_suffix,
            )

            dataset_suffix = dataset_repo_id.replace("/", "_")
            config_name = f"text2lora_{dataset_suffix}_{adapter_name}"

            config_path = output_dir / f"{config_name}.yaml"
            config_path.parent.mkdir(parents=True, exist_ok=True)

            with open(config_path, "w") as f:
                yaml.dump(
                    config, f, default_flow_style=False, sort_keys=False, indent=2
                )

            logger.info(f"  ✓ Created: {config_path.name}")
            total_configs += 1

    logger.info(f"Generation complete! Created {total_configs} config file(s)")
    logger.info(f"Configs saved to: {output_dir}")


if __name__ == "__main__":
    main()
