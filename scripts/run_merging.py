from pathlib import Path
from typing import Optional, List
import typer
from loguru import logger
from omegaconf import DictConfig
import importlib

from mashup_learning.script_utils import (
    load_and_merge_configs,
    resolve_output_dir,
    apply_config_overrides,
    save_config,
    save_eval_results_json,
    format_adapter_parameters,
    save_training_results_to_table,
    BASE_CONFIG,
)

app = typer.Typer()

METHOD_MAP = {
    "BasicLoRA": (
        "mashup_learning.lora_finetune_single_device",
        "LoRAFinetuneRecipeSingleDevice",
    ),
    "Average": ("mashup_learning.merging.average", "Average"),
    "RegMean": ("mashup_learning.merging.regmean", "RegMean"),
    "TiesMerging": ("mashup_learning.merging.ties", "TiesMerging"),
    "FisherMerging": ("mashup_learning.merging.fisher_merging", "FisherMerging"),
    "DareTies": ("mashup_learning.merging.dare_ties", "DareTies"),
}


def get_merging_class(method_name: str):
    """Dynamically import and return the merging class."""
    if method_name not in METHOD_MAP:
        raise ValueError(
            f"Unknown method: {method_name}. Available methods: {list(METHOD_MAP.keys())}"
        )

    module_path, class_name = METHOD_MAP[method_name]
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def log_adapter_parameters(method: str, cfg: DictConfig):
    """Log the adapter parameters being used for this merging method."""
    logger.info(f"📦 Adapter Parameters for {method}")

    if cfg.get("adapter_finals"):
        logger.info(f"🎯 Final Adapters ({len(cfg.adapter_finals)}):")
        for i, path in enumerate(cfg.adapter_finals, 1):
            logger.info(f"   {i}. {path}")

    if cfg.get("adapter_inits"):
        logger.info(f"🔰 Initial Adapters ({len(cfg.adapter_inits)}):")
        for i, path in enumerate(cfg.adapter_inits, 1):
            logger.info(f"   {i}. {path}")

    if cfg.get("base_adapter"):
        logger.info(f"🏗️  Base Adapter: {cfg.base_adapter}")

    if cfg.get("gram_paths"):
        logger.info(f"📊 Gram Paths ({len(cfg.gram_paths)}):")
        for i, path in enumerate(cfg.gram_paths, 1):
            logger.info(f"   {i}. {path}")

    if cfg.get("fisher_info_paths"):
        logger.info(f"🎣 Fisher Info Paths ({len(cfg.fisher_info_paths)}):")
        for i, path in enumerate(cfg.fisher_info_paths, 1):
            logger.info(f"   {i}. {path}")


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
        BASE_CONFIG, "--base-config", "-b", help="Base config file"
    ),
    results_table: Optional[str] = typer.Option(
        None, "--results-table", "-t", help="Path to save results table"
    ),
    config_override: Optional[List[str]] = typer.Option(
        None, "--override", help="Config overrides in key=value format"
    ),
):
    """Generic script to run any merging method."""

    cfg, run_cfg, model_config_path = load_and_merge_configs(run_config, base_config)
    method = run_cfg.merging_method
    if method is None:
        method = "BasicLoRA"

    MergingClass = get_merging_class(method)

    dataset_repo_id_final = dataset_repo_id or cfg.get("dataset", {}).get(
        "dataset_repo_id"
    )
    dataset_name_final = dataset_name or cfg.get("dataset", {}).get("dataset_name")
    results_table_final = results_table or cfg.get("results_table_path")

    model_name = model_config_path.stem

    output_path = resolve_output_dir(
        output_dir=output_dir,
        config_output_dir=cfg.get("output_dir"),
        default_prefix=f"results/{method}",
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

    log_adapter_parameters(method, cfg)

    logger.info(f"🚀 Starting {method} merging and evaluation...")
    recipe = MergingClass(cfg)
    recipe.setup()
    recipe.train()

    logger.info("✅ Merging and evaluation completed successfully!")
    logger.info(f"📊 Results saved to: {output_path}")

    eval_results = getattr(recipe, "eval_results", [])

    if eval_results:
        save_eval_results_json(eval_results, output_path)

        for result in eval_results:
            logger.info(f"Result: {result}")

    if eval_results and results_table_final:
        adapters_str, num_adapters = format_adapter_parameters(cfg)

        config_summary = {
            "method": method,
            "dataset_repo_id": dataset_repo_id_final,
            "dataset_name": dataset_name_final,
            "model": model_name,
            "model_config": str(model_config_path),
            "run_config": str(Path(run_config)),
            "adapters": adapters_str,
            "num_adapters": num_adapters,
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
