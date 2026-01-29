from datetime import datetime
from pathlib import Path
import asyncio

from loguru import logger

from mashup_learning.script_utils import run_experiment_with_gpu


async def main():
    gpu_ids = [0, 1, 2, 3, 4, 5, 6, 7]
    gpu_queue = asyncio.Queue()
    for gpu_id in gpu_ids:
        await gpu_queue.put(gpu_id)

    results_table = Path("csv/text2lora_results.csv")

    configs_dir = Path("configs_auto/text2lora_inits")

    if not configs_dir.exists():
        logger.error(f"Config directory does not exist: {configs_dir}")
        return

    config_files = sorted(configs_dir.glob("*.yaml"))

    if not config_files:
        logger.error(f"No config files found in {configs_dir}")
        return

    logger.info(f"Found {len(config_files)} config files to process")
    logger.info(f"Using {len(gpu_ids)} GPUs: {gpu_ids}")
    logger.info(f"Results table: {results_table.as_posix()}")

    job_logs_dir = Path("job_logs/text2lora_inits")
    job_logs_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    skipped = 0

    for i, config_path in enumerate(config_files, 1):
        logger.info(f"[{i}/{len(config_files)}] Processing {config_path.name}...")

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_prefix = f"{config_path.stem}_{timestamp}"

        cmd = [
            "uv",
            "run",
            "scripts/run_merging.py",
            "--results-table",
            results_table.as_posix(),
            "--config",
            config_path.as_posix(),
        ]

        task = run_experiment_with_gpu(
            cmd=cmd,
            log_prefix=log_prefix,
            job_logs_dir=job_logs_dir,
            gpu_queue=gpu_queue,
            experiment_name=config_path.name,
        )

        tasks.append((config_path.name, task))

    logger.info(f"Starting {len(tasks)} experiments...")

    results = await asyncio.gather(*[task for _, task in tasks], return_exceptions=True)

    failed_experiments = []
    completed = 0

    for (config_name, _), result in zip(tasks, results):
        if isinstance(result, Exception):
            logger.error(f"Task failed with exception: {result}")
            failed_experiments.append(
                {"config": config_name, "code": -1, "error": str(result)}
            )
        elif result == 0:
            completed += 1
        else:
            failed_experiments.append(
                {
                    "config": config_name,
                    "code": result,
                }
            )

    logger.info(f"Completed: {completed}/{len(config_files)}")
    logger.info(f"Skipped: {skipped}")
    logger.info(f"Failed: {len(failed_experiments)}")

    if failed_experiments:
        for fail in failed_experiments:
            error_msg = f" - {fail.get('error', '')}" if "error" in fail else ""
            logger.error(
                f"Failed experiments:  - {fail['config']} (code: {fail['code']}){error_msg}"
            )
    else:
        logger.info("All Text2Lora experiments completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())
