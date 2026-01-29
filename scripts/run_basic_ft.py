from pathlib import Path
from typing import Optional, List
import typer
from loguru import logger

from mashup_learning.full_finetune_single_device import FullFinetuneRecipeSingleDevice
from mashup_learning.script_utils import (
    load_and_merge_configs,
    resolve_output_dir,
    apply_config_overrides,
    save_config,
    save_eval_results_json,
    save_training_results_to_table,
    BASE_CONFIG_FULL,
)

app = typer.Typer()


@app.command()
def main(
    run_config: str = typer.Option(
        ..., "--config", "-c", help="Run config file path (required)"
    ),
    dataset_repo_id: Optional[str] = typer.Option(
        None, "--dataset-repo-id", "-d", help="Dataset source (overrides config)"
    ),
    dataset_name: Optional[str] = typer.Option(
        None, "--dataset-name", "-n", help="Dataset name/split (overrides config)"
    ),
    output_dir: Optional[str] = typer.Option(
        None, "--output-dir", "-o", help="Output directory (overrides config)"
    ),
    base_config: str = typer.Option(
        BASE_CONFIG_FULL, "--base-config", "-b", help="Base config file"
    ),
    results_table: Optional[str] = typer.Option(
        None, "--results-table", "-t", help="Path to save results table"
    ),
    config_override: Optional[List[str]] = typer.Option(
        None, "--override", help="Config overrides in key=value format"
    ),
):
    """Run BasicLoRA training with configuration."""
    cfg, run_cfg, model_config_path = load_and_merge_configs(run_config, base_config)

    dataset_repo_id_final = dataset_repo_id or cfg.get("dataset", {}).get("source")
    dataset_name_final = dataset_name or cfg.get("dataset", {}).get("name")
    results_table_final = results_table or cfg.get("results_table_path")

    model_name = model_config_path.stem

    output_path = resolve_output_dir(
        output_dir=output_dir,
        config_output_dir=cfg.get("output_dir"),
        default_prefix="results/BasicFull",
        model_name=model_name,
        dataset_repo_id=dataset_repo_id_final,
        dataset_name=dataset_name_final,
    )

    apply_config_overrides(
        cfg,
        dataset_repo_id=dataset_repo_id_final,
        dataset_name=dataset_name_final,
        output_path=output_path,
        config_override=config_override,
    )

    save_config(cfg, output_path)

    logger.info("🚀 Starting BasicLoRA training...")
    recipe = FullFinetuneRecipeSingleDevice(cfg)
    recipe.setup()
    recipe.train()

    logger.info("✅ Training completed successfully!")
    logger.info(f"📊 Results saved to: {output_path}")

    eval_results = getattr(recipe, "eval_results", [])

    if eval_results:
        save_eval_results_json(eval_results, output_path)

        for result in eval_results:
            logger.info(f"Result: {result}")

    if eval_results and results_table_final:
        config_summary = {
            "dataset_repo_id": dataset_repo_id_final,
            "dataset_name": dataset_name_final,
            "model": model_name,
            "model_config": str(model_config_path),
            "run_config": str(Path(run_config)),
            "seed": cfg.get("seed", "None"),
        }
        save_training_results_to_table(
            results_list=eval_results,
            config_dict=config_summary,
            output_dir=output_path,
            table_path=results_table_final,
        )

    recipe.cleanup()
    return eval_results


if __name__ == "__main__":
    app()
