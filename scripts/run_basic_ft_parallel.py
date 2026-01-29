from datetime import datetime
from pathlib import Path
import asyncio
from loguru import logger

from mashup_learning.script_utils import check_existing_output, run_experiment_with_gpu


async def main():
    gpu_ids = [0, 1, 2, 3, 4, 5, 6, 7]
    gpu_queue = asyncio.Queue()
    for gpu_id in gpu_ids:
        await gpu_queue.put(gpu_id)

    output_dir_prefix = Path("results/BasicLoRA/Basic")

    results_table = Path("csv/mistral.csv")
    config = Path("configs/basic_lora_mistral_v2.yaml")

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
    logger.info(f"Results table: {results_table.as_posix()}")
    logger.info(f"Config: {config.as_posix()}")
    logger.info(f"Output dir prefix: {output_dir_prefix.as_posix()}")

    job_logs_dir = Path("job_logs")

    tasks = []
    skipped = 0

    for i, experiment in enumerate(dataset_configs, 1):
        dataset_repo_id = experiment["dataset_repo_id"]
        dataset_name = experiment["dataset_name"]
        dataset_repo_id_clean = dataset_repo_id.replace("/", "_")

        logger.info(f"[{i}/{len(dataset_configs)}] Processing {dataset_repo_id}")

        output_dir = output_dir_prefix / dataset_repo_id_clean

        if check_existing_output(output_dir, results_table, "model_epoch_0.pt"):
            logger.info(
                f"Skipping {dataset_repo_id} - model_epoch_0.pt found and output_dir exists in CSV"
            )
            skipped += 1
            continue

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_suffix = f"_{dataset_name}" if dataset_name else ""
        log_prefix = f"{dataset_repo_id_clean}{dataset_suffix}_{timestamp}"

        cmd = [
            "uv",
            "run",
            "scripts/run_basic_ft.py",
            "--results-table",
            results_table.as_posix(),
            "--config",
            config.as_posix(),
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
    asyncio.run(main())
