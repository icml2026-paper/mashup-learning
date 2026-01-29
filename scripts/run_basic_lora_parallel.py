from datetime import datetime
from pathlib import Path
import asyncio
from typing import Annotated, Optional, List
import typer
from loguru import logger

from mashup_learning.script_utils import check_existing_output, run_experiment_with_gpu


app = typer.Typer(
    help="Run basic LoRA experiments in parallel across multiple datasets"
)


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
    ] = "csv/mistral.csv",
    config: Annotated[
        str, typer.Option(help="Path to config YAML file")
    ] = "configs/basic_lora_mistral_v2.yaml",
    output_dir_prefix: Annotated[
        str, typer.Option(help="Prefix for output directories")
    ] = "results/BasicLoRA/Basic",
    job_logs: Annotated[str, typer.Option(help="Directory for job logs")] = "job_logs",
):
    asyncio.run(
        async_main(
            gpu_ids=gpu_ids,
            num_gpu=num_gpu,
            results_table=results_table,
            config=config,
            output_dir_prefix=output_dir_prefix,
            job_logs=job_logs,
        )
    )


async def async_main(
    gpu_ids: Optional[List[int]],
    num_gpu: Optional[int],
    results_table: str,
    config: str,
    output_dir_prefix: str,
    job_logs: str,
):
    if gpu_ids is not None:
        final_gpu_ids = gpu_ids
    elif num_gpu is not None:
        final_gpu_ids = list(range(num_gpu))
    else:
        final_gpu_ids = [0, 1, 2, 3, 4, 5, 6, 7]

    logger.info(f"Using GPUs: {final_gpu_ids}")

    gpu_queue = asyncio.Queue()
    for gpu_id in final_gpu_ids:
        await gpu_queue.put(gpu_id)

    output_dir_prefix_path = Path(output_dir_prefix)
    results_table_path = Path(results_table)
    config_path = Path(config)

    dataset_configs = [
        {"dataset_repo_id": "allenai/ai2_arc", "dataset_name": "ARC-Easy"},
        {"dataset_repo_id": "piqa", "dataset_name": ""},
        {"dataset_repo_id": "tau/commonsense_qa", "dataset_name": ""},
        {"dataset_repo_id": "allenai/openbookqa", "dataset_name": "main"},
        {"dataset_repo_id": "social_i_qa", "dataset_name": ""},
        {"dataset_repo_id": "winogrande", "dataset_name": "winogrande_xl"},
        {"dataset_repo_id": "Rowan/hellaswag", "dataset_name": ""},
        {"dataset_repo_id": "allenai/math_qa", "dataset_name": ""},
    ]

    logger.info(f"Starting {len(dataset_configs)} experiments...")
    logger.info(f"Results table: {results_table_path.as_posix()}")
    logger.info(f"Config: {config_path.as_posix()}")
    logger.info(f"Output dir prefix: {output_dir_prefix_path.as_posix()}")

    job_logs_dir = Path(job_logs)

    tasks = []
    skipped = 0

    for i, experiment in enumerate(dataset_configs, 1):
        dataset_repo_id = experiment["dataset_repo_id"]
        dataset_name = experiment["dataset_name"]
        dataset_repo_id_clean = dataset_repo_id.replace("/", "_")

        logger.info(f"[{i}/{len(dataset_configs)}] Processing {dataset_repo_id}")

        output_dir = output_dir_prefix_path / dataset_repo_id_clean

        if check_existing_output(output_dir, results_table_path, "adapter_epoch_0.pt"):
            logger.info(
                f"Skipping {dataset_repo_id} - adapter_epoch_0.pt found and output_dir exists in CSV"
            )
            skipped += 1
            continue

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_suffix = f"_{dataset_name}" if dataset_name else ""
        log_prefix = f"{dataset_repo_id_clean}{dataset_suffix}_{timestamp}"

        cmd = [
            "uv",
            "run",
            "scripts/run_basic_lora.py",
            "--results-table",
            results_table_path.as_posix(),
            "--config",
            config_path.as_posix(),
            "--dataset-repo-id",
            dataset_repo_id,
            "--output-dir",
            output_dir.as_posix(),
        ]

        if dataset_name:
            cmd.extend(["--dataset-name", dataset_name])

        task = run_experiment_with_gpu(
            cmd=cmd,
            log_prefix=log_prefix,
            job_logs_dir=job_logs_dir,
            gpu_queue=gpu_queue,
            experiment_name=dataset_repo_id_clean,
        )

        tasks.append((dataset_repo_id, dataset_name, task))

    if not tasks:
        logger.warning("No tasks to run!")
        return

    results = await asyncio.gather(
        *[task for _, _, task in tasks], return_exceptions=True
    )

    failed_experiments = []
    completed = 0

    for (dataset_repo_id, dataset_name, _), result in zip(tasks, results):
        if isinstance(result, Exception):
            logger.error(f"Task failed with exception: {result}")
            failed_experiments.append(
                {
                    "dataset_repo_id": dataset_repo_id,
                    "dataset_name": dataset_name,
                    "code": -1,
                }
            )
        elif result == 0:
            completed += 1
        else:
            failed_experiments.append(
                {
                    "dataset_repo_id": dataset_repo_id,
                    "dataset_name": dataset_name,
                    "code": result,
                }
            )

    logger.info(f"Completed: {completed}/{len(dataset_configs)}")
    logger.info(f"Skipped: {skipped}")
    logger.info(f"Failed: {len(failed_experiments)}")

    if failed_experiments:
        for fail in failed_experiments:
            logger.error(
                f"Failed experiment: {fail['dataset_repo_id']}{fail['dataset_name']} (code: {fail['code']})"
            )
    else:
        logger.info("All experiments completed successfully!")


if __name__ == "__main__":
    app()
