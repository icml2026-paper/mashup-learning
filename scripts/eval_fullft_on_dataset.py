import json
from pathlib import Path
from typing import Optional, List
import typer
from omegaconf import OmegaConf
import time
from loguru import logger

from mashup_learning.merging.fullft_zero_shot_eval import FullFTZeroShotEval
from mashup_learning.script_utils import (
    load_and_merge_configs,
    apply_config_overrides,
    save_config,
    resolve_last_timestamp,
    save_evaluation_result_to_table,
    BASE_CONFIG_FULL,
)

app = typer.Typer()


@app.command()
def main(
    run_config: str = typer.Option(
        ..., "--config", "-c", help="Run config file path (required)"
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
    checkpoints_override: Optional[List[str]] = typer.Option(
        None,
        "--checkpoints",
        help="Checkpoints to run evaluations on. Overrides checkpoints from the configuration",
    ),
):
    _, run_cfg, model_config_path = load_and_merge_configs(run_config, base_config)

    if "checkpoints" not in run_cfg or not run_cfg.checkpoints:
        raise ValueError("checkpoints list must be specified in run config file")

    if "datasets" not in run_cfg or not run_cfg.datasets:
        raise ValueError("datasets list must be specified in run config file")

    if checkpoints_override is not None:
        checkpoints = checkpoints_override
    else:
        checkpoints = run_cfg.checkpoints
    checkpoints = [
        resolve_last_timestamp(str(checkpoint)) for checkpoint in checkpoints
    ]

    datasets = run_cfg.datasets

    output_dir_base = output_dir or run_cfg.get("output_dir")
    results_table_final = results_table or run_cfg.get(
        "results_table_path", "results/fullft_evaluation_results.csv"
    )
    num_batches = run_cfg.get("num_batches")
    model_name = model_config_path.stem

    logger.info("Full Finetune Checkpoint Evaluation Configuration")
    logger.info(f"Run Config: {run_config}")
    logger.info(f"Model Config: {model_config_path}")
    logger.info(f"Base Config: {base_config}")
    logger.info(f"Model Name: {model_name}")
    logger.info(f"Checkpoints to evaluate: {len(checkpoints)}")
    for checkpoint in checkpoints:
        logger.info(f"  - {checkpoint}")
    logger.info(f"Datasets to evaluate on: {len(datasets)}")
    for dataset in datasets:
        logger.info(f"  - {dataset}")
    logger.info(f"Results table: {results_table_final}")
    if num_batches is not None:
        logger.info(f"Max batches per evaluation: {num_batches}")

    total_runs = len(checkpoints) * len(datasets)
    logger.info(f"🚀 Starting {total_runs} evaluation runs...")

    run_count = 0
    start_time = time.time()
    run_times = []

    for dataset_info in datasets:
        dataset_repo_id = dataset_info["dataset_repo_id"]
        dataset_name = dataset_info["dataset_name"]

        cfg = OmegaConf.load(base_config)
        cfg = OmegaConf.merge(cfg, run_cfg)

        temp_output_path = Path("results/FullFTZeroShotEval") / "temp_setup"
        temp_output_path.mkdir(parents=True, exist_ok=True)

        apply_config_overrides(
            cfg,
            checkpoint_path=checkpoints[0],
            dataset_repo_id=dataset_repo_id,
            dataset_name=dataset_name,
            output_path=temp_output_path,
            config_override=config_override,
        )

        logger.info(f"🔧 Setting up model and dataset: {dataset_repo_id}")
        recipe = FullFTZeroShotEval(cfg)
        recipe.setup()
        logger.info("✅ Model and dataset loaded!")

        for checkpoint_path in checkpoints:
            run_count += 1
            run_start_time = time.time()

            if run_times:
                avg_time_per_run = sum(run_times) / len(run_times)
                remaining_runs = total_runs - run_count + 1
                eta_seconds = avg_time_per_run * remaining_runs
                eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
                elapsed_seconds = time.time() - start_time
                elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed_seconds))
                logger.info(
                    f"⏱️  Run {run_count}/{total_runs} | Elapsed: {elapsed_str} | ETA: {eta_str} | Avg: {avg_time_per_run:.1f}s/run"
                )
            else:
                logger.info(f"⏱️  Run {run_count}/{total_runs} | Starting first run...")

            logger.info(f"Checkpoint: {checkpoint_path}")
            logger.info(f"Dataset: {dataset_repo_id}")

            if output_dir_base is None:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                checkpoint_name = Path(checkpoint_path).parent.name
                ds_name = dataset_repo_id.replace("/", "_")
                output_path = (
                    Path("results/FullFTZeroShotEval")
                    / model_name
                    / checkpoint_name
                    / ds_name
                    / timestamp
                )
            else:
                output_path = (
                    Path(output_dir_base)
                    / f"{Path(checkpoint_path).parent.name}_{dataset_repo_id.replace('/', '_')}"
                )

            output_path.mkdir(parents=True, exist_ok=True)

            run_cfg_copy = OmegaConf.merge(
                cfg,
                OmegaConf.create(
                    {
                        "checkpoint_path": checkpoint_path,
                        "output_dir": str(output_path),
                    }
                ),
            )
            save_config(run_cfg_copy, output_path)

            try:
                logger.info(f"🔄 Loading checkpoint: {checkpoint_path}")
                recipe.load_checkpoint(checkpoint_path)

                logger.info("🚀 Starting evaluation...")
                result = recipe.evaluate("val", 0, max_batches=num_batches)

                logger.info("✅ Evaluation completed!")
                logger.info(f"📊 Result: {result}")

                result_json_path = output_path / "result.json"
                result_dict = result._asdict() if hasattr(result, "_asdict") else result
                with open(result_json_path, "w") as f:
                    json.dump(result_dict, f, indent=2)
                logger.info(f"💾 Result JSON saved to: {result_json_path}")

                save_evaluation_result_to_table(
                    adapter_path=checkpoint_path,
                    dataset_repo_id=dataset_repo_id,
                    dataset_name=dataset_name,
                    result=result,
                    model=model_name,
                    output_dir=output_path,
                    table_path=results_table_final,
                )

                run_elapsed = time.time() - run_start_time
                run_times.append(run_elapsed)
                logger.info(f"⏱️  Run completed in {run_elapsed:.1f}s")

            except Exception as e:
                logger.exception(
                    f"❌ Error evaluating {checkpoint_path} on {dataset_repo_id}: {e}"
                )
                run_elapsed = time.time() - run_start_time
                run_times.append(run_elapsed)
                continue

        logger.info(f"🧹 Cleaning up recipe for dataset: {dataset_repo_id}")
        recipe.cleanup()

    total_elapsed = time.time() - start_time
    total_elapsed_str = time.strftime("%H:%M:%S", time.gmtime(total_elapsed))
    logger.info(f"✅ All evaluations completed! ({run_count}/{total_runs} runs)")
    logger.info(f"⏱️  Total time: {total_elapsed_str}")
    logger.info(f"📊 Results table saved to: {results_table_final}")


if __name__ == "__main__":
    app()
