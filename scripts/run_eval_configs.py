import json
from pathlib import Path
import typer
import time
from loguru import logger
from mashup_learning.script_utils import (
    load_and_merge_configs,
    save_config,
    BASE_CONFIG,
)

app = typer.Typer()


def get_recipe_class(merging_method: str):
    """Get the recipe class based on merging_method field."""
    method_map = {
        "RegGram": "mashup_learning.merging.reggrams.RegGram",
        "FisherInformation": "mashup_learning.merging.fisher_information.FisherInformation",
        "ZeroShotEval": "mashup_learning.merging.zero_shot_eval.ZeroShotEval",
    }

    if merging_method not in method_map:
        raise ValueError(
            f"Unknown merging_method: {merging_method}. Must be one of: {list(method_map.keys())}"
        )

    component = method_map[merging_method]
    module_path, class_name = component.rsplit(".", 1)

    import importlib

    module = importlib.import_module(module_path)
    recipe_class = getattr(module, class_name)

    return recipe_class


@app.command()
def main(
    config: str = typer.Option(
        ..., "--config", "-c", help="Config file path (required)"
    ),
    base_config: str = typer.Option(
        BASE_CONFIG, "--base-config", "-b", help="Base config file"
    ),
):
    """
    Run Fisher or RegGrams evaluation from a single config file.

    This script takes an evaluation config and runs it without writing to CSV tables.
    The results are saved as JSON files in the output directory.

    Example config fields:
    - merging_method: RegGram or FisherInformation
    - base_adapter: path to adapter file
    - dataset.dataset_repo_id: dataset to evaluate on
    - num_batches: number of batches to process
    """

    config_path = Path(config)
    if not config_path.exists():
        logger.error(f"Config file does not exist: {config}")
        raise typer.Exit(code=1)

    logger.info(f"📋 Loading config: {config_path}")

    try:
        cfg, run_cfg, model_config_path = load_and_merge_configs(
            config_path, base_config
        )

        method = cfg.get("merging_method")
        if method is None:
            logger.error("Config must have 'merging_method' field")
            raise typer.Exit(code=1)

        output_path = Path(cfg.get("output_dir", f"results/{config_path.stem}"))
        output_path.mkdir(parents=True, exist_ok=True)

        base_adapter = cfg.get("base_adapter", "Unknown")
        dataset_repo_id = cfg.get("dataset", {}).get("dataset_repo_id", "Unknown")
        dataset_name = cfg.get("dataset", {}).get("dataset_name", "")

        logger.info(f"🔧 Method: {method}")
        logger.info(f"📦 Adapter: {base_adapter}")
        logger.info(f"📊 Dataset: {dataset_repo_id} ({dataset_name})")
        logger.info(f"📁 Output: {output_path}")

        save_config(cfg, output_path)

        logger.info("🔧 Setting up recipe...")
        start_time = time.time()
        recipe_class = get_recipe_class(method)
        recipe = recipe_class(cfg)
        recipe.setup()
        setup_time = time.time() - start_time
        logger.info(f"✅ Recipe setup complete! ({setup_time:.1f}s)")

        logger.info("🚀 Starting evaluation...")
        eval_start_time = time.time()
        result = recipe.evaluate(split="val", step=0)
        eval_time = time.time() - eval_start_time
        logger.info(f"✅ Evaluation completed! ({eval_time:.1f}s)")

        result_json_path = output_path / "result.json"
        if hasattr(result, "_asdict"):
            result_dict = result._asdict()
        elif isinstance(result, dict):
            result_dict = result
        else:
            result_dict = {"result": str(result)}

        with open(result_json_path, "w") as f:
            json.dump(result_dict, f, indent=2)
        logger.info(f"💾 Result saved to: {result_json_path}")

        if method == "RegGram" and hasattr(recipe, "save_grams"):
            logger.info("💾 Saving gram matrices...")
            recipe.save_grams()
            logger.info(f"✅ Gram matrices saved to: {output_path / 'grams.pt'}")
        elif method == "FisherInformation" and hasattr(
            recipe, "save_fisher_accumulator"
        ):
            logger.info("💾 Saving Fisher information...")
            recipe.save_fisher_accumulator()
            logger.info(
                f"✅ Fisher information saved to: {output_path / 'fisher_information.pt'}"
            )

        logger.info("🧹 Cleaning up...")
        recipe.cleanup()

        total_time = time.time() - start_time
        logger.info("✅ Evaluation complete!")
        logger.info(
            f"⏱️  Total time: {total_time:.1f}s (setup: {setup_time:.1f}s, eval: {eval_time:.1f}s)"
        )
        logger.info(f"📁 Results saved to: {output_path}")

    except Exception as e:
        logger.exception(f"❌ Error running config: {e}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
