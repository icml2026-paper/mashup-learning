from datetime import datetime
from pathlib import Path
import asyncio
from typing import Annotated, Optional, List
import typer
from loguru import logger

from mashup_learning.script_utils import check_existing_output, run_experiment_with_gpu


app = typer.Typer(help="Run merging experiments for LoRA Merging configurations")


@app.command()
def main(
    gpu_ids: Annotated[
        Optional[List[int]],
        typer.Option(
            help="GPU IDs to use for experiments (e.g., --gpu-ids 0 --gpu-ids 1 --gpu-ids 2)"
        ),
    ] = None,
    num_gpu: Annotated[
        Optional[int],
        typer.Option(
            help="Number of GPUs to use (alternative to --gpu-ids, will use GPUs 0 to num_gpu-1)"
        ),
    ] = None,
    results_table: Annotated[
        str, typer.Option(help="Path to results CSV table")
    ] = "csv/t2l_mistral_merging.csv",
    config_dir: Annotated[
        str, typer.Option(help="Directory containing config files")
    ] = "configs_auto/compare_t2l",
    job_logs: Annotated[str, typer.Option(help="Directory for job logs")] = "job_logs",
    output_dir_prefix: Annotated[
        str, typer.Option(help="Prefix for output directories")
    ] = "results/CompareT2L",
):
    """
    Run merging experiments for LoRA Text-to-LoRA configurations.

    This script processes all YAML config files in the specified directory and runs
    merging experiments asynchronously using available GPUs.
    """
    asyncio.run(
        async_main(
            gpu_ids=gpu_ids,
            num_gpu=num_gpu,
            results_table=results_table,
            config_dir=config_dir,
            job_logs=job_logs,
            output_dir_prefix=output_dir_prefix,
        )
    )


async def async_main(
    gpu_ids: Optional[List[int]],
    num_gpu: Optional[int],
    results_table: str,
    config_dir: str,
    job_logs: str,
    output_dir_prefix: str,
):
    # Determine GPU IDs to use
    if gpu_ids is not None:
        final_gpu_ids = gpu_ids
    elif num_gpu is not None:
        final_gpu_ids = list(range(num_gpu))
    else:
        # Default to 8 GPUs
        final_gpu_ids = [0, 1, 2, 3, 4, 5, 6, 7]

    logger.info(f"Using GPUs: {final_gpu_ids}")

    gpu_queue = asyncio.Queue()
    for gpu_id in final_gpu_ids:
        await gpu_queue.put(gpu_id)

    results_table_path = Path(results_table)
    configs_dir = Path(config_dir)

    config_pattern = "*.yaml"
    config_files = sorted(configs_dir.glob(config_pattern))

    if not config_files:
        logger.error(
            f"No config files found matching pattern: {config_pattern} in {configs_dir}"
        )
        return

    logger.info(f"Found {len(config_files)} config files")

    job_logs_dir = Path(job_logs)

    tasks = []
    skipped = 0

    for i, config_path in enumerate(config_files, 1):
        logger.info(f"[{i}/{len(config_files)}] Processing {config_path.name}")
        exp_name = config_path.stem

        output_dir_prefix_path = Path(output_dir_prefix)
        output_dir = output_dir_prefix_path / exp_name

        if check_existing_output(output_dir, results_table_path, "adapter_epoch_0.pt"):
            logger.info(
                f"Skipping {exp_name} - adapter_epoch_0.pt found and output_dir exists in CSV"
            )
            skipped += 1
            continue

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_prefix = f"{exp_name}_{timestamp}"

        cmd = [
            "uv",
            "run",
            "scripts/run_merging.py",
            "--results-table",
            results_table_path.as_posix(),
            "--config",
            config_path.as_posix(),
            "--output-dir",
            output_dir.as_posix(),
        ]

        task = run_experiment_with_gpu(
            cmd=cmd,
            log_prefix=log_prefix,
            job_logs_dir=job_logs_dir,
            gpu_queue=gpu_queue,
            experiment_name=config_path.stem,
        )
        tasks.append((exp_name, task))

    if not tasks:
        logger.warning("No tasks to run!")
        return

    results = await asyncio.gather(*[task for _, task in tasks], return_exceptions=True)

    failed_experiments = []
    completed = 0

    for (exp_name, _), result in zip(tasks, results):
        if isinstance(result, Exception):
            logger.error(f"Task failed with exception: {result}")
            failed_experiments.append(
                {
                    "exp_name": exp_name,
                    "code": -1,
                }
            )
        elif result == 0:
            completed += 1
        else:
            failed_experiments.append(
                {
                    "exp_name": exp_name,
                    "code": result,
                }
            )

    logger.info(f"Completed: {completed}/{len(config_files)}")
    logger.info(f"Skipped: {skipped}")
    logger.info(f"Failed: {len(failed_experiments)}")

    if failed_experiments:
        for fail in failed_experiments:
            logger.error(
                f"Failed experiment: {fail['exp_name']} (code: {fail['code']})"
            )
    else:
        logger.info("All experiments completed successfully!")


if __name__ == "__main__":
    app()
