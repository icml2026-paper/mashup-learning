from pathlib import Path
from typing import Annotated, Any

import pandas as pd
import typer
import yaml
from torchtune.utils import get_logger

from mashup_learning.script_utils import save_config_file


app = typer.Typer(
    help="Generate Fisher and RegGrams evaluation configs based on top-k performance from cross-evaluation results"
)
logger = get_logger("INFO")


def get_training_dataset_info(adapter_path: str) -> str | None:
    adapter_path_obj = Path(adapter_path)
    training_output_dir = adapter_path_obj.parent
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


def generate_config_name(
    base_config_path: Path,
    metric: str,
    rank: int,
    method: str,
    dataset_repo_id: str,
) -> str:
    base_name = base_config_path.stem
    dataset_suffix = dataset_repo_id.replace("/", "_")
    return f"{base_name}_{metric}_rank{rank}_{method}_{dataset_suffix}"


def create_eval_config(
    base_config_path: Path,
    adapter_path: str,
    method: str,
    dataset_repo_id: str,
    dataset_name: str,
) -> dict[str, Any]:
    with open(base_config_path, "r") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    config["base_adapter"] = adapter_path

    config.pop("adapter_finals", None)
    config.pop("adapter_inits", None)
    config.pop("adapters", None)
    config.pop("datasets", None)
    config.pop("num_batches", None)

    if method.lower() == "fisher":
        config["merging_method"] = "FisherInformation"
    elif method.lower() == "reggrams":
        config["merging_method"] = "RegGram"
    else:
        raise ValueError(f"Unknown method: {method}. Must be 'fisher' or 'reggrams'")

    config["compile"] = False

    config["dataset"] = {
        "dataset_repo_id": dataset_repo_id,
        "dataset_name": dataset_name,
    }

    if "output_dir" in config:
        base_output = Path(config["output_dir"])
    else:
        base_output = Path("results/")

    adapter_name = Path(adapter_path).parent.name
    dataset_suffix = dataset_repo_id.replace("/", "_")
    config["output_dir"] = str(
        base_output / f"{base_output.name}_{method}_{adapter_name}_{dataset_suffix}"
    )

    return config


@app.command()
def main(
    cross_eval_csv: Annotated[
        str,
        typer.Option(
            help="Path to cross evaluation CSV file with columns: adapter_path, accuracy, perplexity, etc."
        ),
    ],
    base_config: Annotated[
        str, typer.Option(help="Base evaluation config YAML file to use as template")
    ],
    output_dir: Annotated[
        str, typer.Option(help="Directory to save generated config files")
    ],
    metric: Annotated[
        str,
        typer.Option(
            help="Metric to use for top-k selection (e.g., 'accuracy' or 'perplexity')"
        ),
    ] = "accuracy",
    k: Annotated[
        int, typer.Option(help="Number of top adapters to select per dataset")
    ] = 3,
    methods: Annotated[
        str,
        typer.Option(
            help="Comma-separated list of methods to generate configs for (fisher,reggrams)"
        ),
    ] = "fisher,reggrams",
) -> None:
    logger.info(f"Loading cross evaluation results from {cross_eval_csv}")
    df = pd.read_csv(cross_eval_csv)

    if df.empty:
        logger.error("Cross evaluation CSV is empty")
        raise typer.Exit(code=1)

    logger.info(f"Loaded {len(df)} evaluation records")

    required_columns = {
        "adapter_path",
        "accuracy",
        "perplexity",
        "dataset_repo_id",
        "dataset_name",
    }
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        raise typer.Exit(code=1)

    method_list = [m.strip().lower() for m in methods.split(",")]
    valid_methods = {"fisher", "reggrams"}
    invalid_methods = set(method_list) - valid_methods
    if invalid_methods:
        logger.error(
            f"Invalid methods: {invalid_methods}. Must be one of: {valid_methods}"
        )
        raise typer.Exit(code=1)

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
    if not base_config_path.exists():
        logger.error(f"Base config file not found: {base_config_path}")
        raise typer.Exit(code=1)

    maximize = metric == "accuracy"

    total_configs = 0

    for dataset_config in dataset_configs:
        dataset_repo_id = dataset_config["dataset_repo_id"]
        dataset_name = dataset_config["dataset_name"]

        logger.info(f"Processing dataset: {dataset_repo_id}")

        performance = df[df["dataset_repo_id"] == dataset_repo_id]

        if performance.empty:
            logger.warning(f"No evaluations found for dataset {dataset_repo_id}")
            continue

        adapters = []
        for _, row in performance.iterrows():
            training_dataset = get_training_dataset_info(row["adapter_path"])
            if training_dataset is None or training_dataset != dataset_repo_id:
                adapters.append(row)

        if len(adapters) == 0:
            logger.warning(f"No cross-dataset evaluations found for {dataset_repo_id}")
            continue

        adapters_df = pd.DataFrame(adapters).sort_values(
            by=metric, ascending=not maximize
        )
        top_k_adapters = adapters_df.head(k)

        logger.info(f"Selected top-{k} adapters for {dataset_repo_id}:")
        for rank, (_, row) in enumerate(top_k_adapters.iterrows(), start=1):
            logger.info(
                f"  Rank {rank}: {row['adapter_path']} ({metric}={row[metric]:.4f})"
            )

        for rank, (_, row) in enumerate(top_k_adapters.iterrows(), start=1):
            adapter_path = row["adapter_path"]

            for method in method_list:
                config = create_eval_config(
                    base_config_path=base_config_path,
                    adapter_path=adapter_path,
                    method=method,
                    dataset_repo_id=dataset_repo_id,
                    dataset_name=dataset_name,
                )

                config_name = generate_config_name(
                    base_config_path=base_config_path,
                    metric=metric,
                    rank=rank,
                    method=method,
                    dataset_repo_id=dataset_repo_id,
                )

                config_path = output_dir_path / f"{config_name}.yaml"
                save_config_file(config=config, output_path=config_path)
                logger.info(f"  ✓ Saved {method} config: {config_path.name}")
                total_configs += 1

    logger.info(f"Successfully generated {total_configs} evaluation configs")
    logger.info(f"Output directory: {output_dir_path}")


if __name__ == "__main__":
    app()
