from pathlib import Path
from typing import Annotated

import pandas as pd
import typer
import yaml
from torchtune.utils import get_logger

from mashup_learning.script_utils import create_merging_config, save_config_file


app = typer.Typer(
    help="Generate merging configs based on top-k performance from cross-evaluation results"
)
logger = get_logger("INFO")


def get_training_dataset_info(adapter_path: str) -> tuple[str, str] | None:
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
    k: int,
    method: str,
    dataset_repo_id: str | None,
) -> str:
    base_name = base_config_path.stem
    dataset_suffix = dataset_repo_id.replace("/", "_")
    return f"{base_name}_{metric}_top{k}_{method}_{dataset_suffix}"


# create_merging_config and save_config_file are now imported from script_utils


@app.command()
def main(
    cross_eval_csv: Annotated[
        str,
        typer.Option(
            help="Path to cross evaluation CSV file with columns: adapter_path, accuracy, perplexity, etc."
        ),
    ],
    base_config: Annotated[
        str, typer.Option(help="Base merging config YAML file to use as template")
    ],
    output_dir: Annotated[
        str, typer.Option(help="Directory to save generated config files")
    ],
    metric: Annotated[str, typer.Option(help="Metric to use for top-k selection")],
    k: Annotated[int, typer.Option(help="K value for top-k selection")],
    method: Annotated[
        str, typer.Option(help="Merging methods to generate configs for")
    ],
) -> None:
    logger.info(f"Loading cross evaluation results from {cross_eval_csv}")
    df = pd.read_csv(cross_eval_csv)

    if df.empty:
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

    maximize = metric == "accuracy"

    base_config_path = Path(base_config)

    for dataset_config in dataset_configs:
        adapters = []
        dataset_repo_id, dataset_name = (
            dataset_config["dataset_repo_id"],
            dataset_config["dataset_name"],
        )
        performance = df[df["dataset_repo_id"] == dataset_repo_id]

        for _, row in performance.iterrows():
            training_info = get_training_dataset_info(row["adapter_path"])
            if training_info is None:
                adapters.append(row)
            elif training_info is not None and training_info[0] != dataset_repo_id:
                adapters.append(row)

        if len(adapters) == 0:
            logger.warning(f"No evaluations found for dataset {dataset_config}")
            continue

        top_adapters_df = (
            pd.DataFrame(adapters)
            .sort_values(by=metric, ascending=not maximize)
            .head(k)
        )
        top_adapters = top_adapters_df["adapter_path"].tolist()

        base_config_dict = create_merging_config(
            base_config_path=base_config_path,
            selected_checkpoints=top_adapters,
            merge_method=method,
            dataset_repo_id=dataset_repo_id,
            dataset_name=dataset_name,
            output_dir_suffix=None,
        )

        config_name = generate_config_name(
            base_config_path=base_config_path,
            metric=metric,
            k=k,
            method=method,
            dataset_repo_id=dataset_repo_id,
        )
        new_config_path = output_dir_path / f"{config_name}.yaml"
        save_config_file(config=base_config_dict, output_path=new_config_path)
        logger.info(f"✓ Saved: {new_config_path}")


if __name__ == "__main__":
    app()
