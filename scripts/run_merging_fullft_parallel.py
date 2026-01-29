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

    output_dir_prefix = Path("results/FullFTMerging")
    results_table = Path("csv/fullft_merging.csv")
    config_dir = Path("configs_auto/fullft_merging")

    if not config_dir.exists():
        logger.error(f"Config directory not found: {config_dir}")
        logger.error(
            "Please generate merging configs first using generate_topk_merging_configs.py"
        )
        return

    config_files = sorted(config_dir.glob("*.yaml"))

    if not config_files:
        logger.error(f"No config files found in {config_dir}")
        return

    logger.info(f"Starting {len(config_files)} full finetune merging experiments...")
    logger.info(f"Results table: {results_table.as_posix()}")
    logger.info(f"Config directory: {config_dir.as_posix()}")
    logger.info(f"Output dir prefix: {output_dir_prefix.as_posix()}")

    job_logs_dir = Path("job_logs")

    tasks = []
    skipped = 0

    for i, config_path in enumerate(config_files, 1):
        logger.info(f"[{i}/{len(config_files)}] Processing {config_path.name}")
        exp_name = config_path.stem

        output_dir_prefix_path = Path(output_dir_prefix)
        output_dir = output_dir_prefix_path / exp_name

        if check_existing_output(output_dir, results_table, "model_epoch_0.pt"):
            logger.info(
                f"Skipping {exp_name} - model_epoch_0.pt found and output_dir exists in CSV"
            )
            skipped += 1
            continue

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_prefix = f"{exp_name}_{timestamp}"

        cmd = [
            "uv",
            "run",
            "scripts/run_merging_fullft.py",
            "--config",
            config_path.as_posix(),
            "--results-table",
            results_table.as_posix(),
            "--output-dir",
            output_dir.as_posix(),
        ]

        task = run_experiment_with_gpu(
            cmd=cmd,
            log_prefix=log_prefix,
            job_logs_dir=job_logs_dir,
            gpu_queue=gpu_queue,
            experiment_name=exp_name,
        )

        tasks.append((exp_name, task))

    results = await asyncio.gather(*[task for _, task in tasks], return_exceptions=True)

    failed_experiments = []
    completed = 0

    for (exp_name, _), result in zip(tasks, results):
        if isinstance(result, Exception):
            logger.error(f"Task failed with exception: {result}")
            failed_experiments.append(
                {
                    "experiment": exp_name,
                    "code": -1,
                }
            )
        elif result == 0:
            completed += 1
        else:
            failed_experiments.append(
                {
                    "experiment": exp_name,
                    "code": result,
                }
            )

    logger.info(f"Completed: {completed}/{len(config_files)}")
    logger.info(f"Skipped: {skipped}")
    logger.info(f"Failed: {len(failed_experiments)}")

    if failed_experiments:
        for fail in failed_experiments:
            logger.error(
                f"Failed experiment: {fail['experiment']} (code: {fail['code']})"
            )
    else:
        logger.info("All experiments completed successfully!")


if __name__ == "__main__":
    asyncio.run(main())
