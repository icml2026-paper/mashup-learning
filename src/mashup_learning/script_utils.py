import os
import json
import time
import fcntl
import asyncio
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from omegaconf import OmegaConf, DictConfig
import pandas as pd
import yaml
from loguru import logger

BASE_CONFIG = "configs/base_config_lora.yaml"
BASE_CONFIG_FULL = "configs/base_config_fullft.yaml"


def check_existing_output(
    output_dir: Path, csv_path: Path, checkpoint_file: str
) -> bool:
    """Check if output directory contains the specified checkpoint file and has corresponding row in CSV.

    Args:
        output_dir: Path to the output directory to check
        csv_path: Path to the CSV results file
        checkpoint_file: Name of the checkpoint file to check for (e.g., 'adapter_epoch_0.pt' or 'model_epoch_0.pt')

    Returns:
        True if run should be skipped, False otherwise
    """
    checkpoint_path = output_dir / checkpoint_file
    if not checkpoint_path.exists():
        return False

    if not csv_path.exists():
        return False

    try:
        df = pd.read_csv(csv_path)
        if "output_dir" not in df.columns:
            return False
        if output_dir.as_posix() in df["output_dir"].values:
            return True
    except (pd.errors.EmptyDataError, pd.errors.ParserError, IOError) as e:
        logger.warning(f"Error reading CSV file {csv_path}: {e}")
        return False

    return False


async def run_experiment_with_gpu(
    cmd: List[str],
    log_prefix: str,
    job_logs_dir: Path,
    gpu_queue: asyncio.Queue,
    experiment_name: str = "",
) -> int:
    gpu_id = await gpu_queue.get()

    try:
        job_logs_dir.mkdir(exist_ok=True)

        stdout_log = job_logs_dir / f"{log_prefix}_stdout.log"
        stderr_log = job_logs_dir / f"{log_prefix}_stderr.log"

        logger.info(f"Running: {' '.join(cmd)}")
        logger.info(f"Logs saved to: {stdout_log=}, {stderr_log=}")
        logger.info(f"Using GPU: {gpu_id}")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        try:
            with (
                stdout_log.open("w") as stdout_file,
                stderr_log.open("w") as stderr_file,
            ):
                process = await asyncio.create_subprocess_exec(
                    *cmd, stdout=stdout_file, stderr=stderr_file, env=env
                )
                returncode = await process.wait()

            if returncode != 0:
                logger.error(f"Process failed with code {returncode}")
            else:
                success_msg = (
                    f"Success: {experiment_name}" if experiment_name else "Success"
                )
                logger.info(success_msg)

            return returncode

        except Exception:
            logger.exception("Fatal error in experiment")
            return 1

    finally:
        await gpu_queue.put(gpu_id)


def load_and_merge_configs(
    run_config: str,
    base_config: str,
) -> Tuple[DictConfig, DictConfig, Path]:
    run_config_path = Path(run_config)
    if not run_config_path.exists():
        raise FileNotFoundError(f"Run config file not found: {run_config}")

    logger.info(f"📁 Loading base config from: {base_config}")
    cfg_base = OmegaConf.load(base_config)

    logger.info(f"📁 Loading run config from: {run_config}")
    run_cfg = OmegaConf.load(run_config)

    if "model_config" not in run_cfg:
        raise ValueError("model_config must be specified in run config file")

    model_config_path = Path(run_cfg.model_config)
    if not model_config_path.exists():
        raise FileNotFoundError(f"Model config file not found: {model_config_path}")

    cfg = OmegaConf.merge(cfg_base, run_cfg)

    return cfg, run_cfg, model_config_path


def resolve_output_dir(
    output_dir: Optional[str],
    config_output_dir: Optional[str],
    default_prefix: str,
    model_name: str,
    dataset_repo_id: str,
    dataset_name: Optional[str] = None,
    extra_suffix: Optional[str] = None,
) -> Path:
    if output_dir is not None:
        output_path = Path(output_dir)
    elif config_output_dir is not None:
        output_path = Path(config_output_dir)
    else:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        ds_name = dataset_repo_id.replace("/", "_")
        if dataset_name:
            ds_name += f"_{dataset_name}"

        parts = [default_prefix, model_name, ds_name]
        if extra_suffix:
            parts.append(extra_suffix)
        parts.append(timestamp)

        output_path = Path("/".join(parts))

    os.makedirs(output_path, exist_ok=True)
    return output_path


def apply_config_overrides(
    cfg: DictConfig,
    adapter_finals: list[str] | None = None,
    dataset_repo_id: Optional[str] = None,
    dataset_name: Optional[str] = None,
    output_path: Optional[Path] = None,
    config_override: Optional[List[str]] = None,
    num_batches: Optional[int] = None,
    results_table_path: Optional[str] = None,
    prerequisites: Optional[List[str]] = None,
    save_init: Optional[bool] = None,
    compile_flag: Optional[bool] = None,
) -> None:
    logger.info("🔧 Applying configuration overrides...")

    if adapter_finals is not None:
        cfg.adapter_finals = adapter_finals

    if dataset_repo_id is not None:
        cfg.dataset.dataset_repo_id = dataset_repo_id

    if dataset_name is not None:
        cfg.dataset.dataset_name = dataset_name

    if output_path is not None:
        cfg.output_dir = str(output_path)
        cfg.checkpointer.output_dir = str(output_path)
        cfg.profiler.output_dir = str(output_path / "profiling_outputs")

    if num_batches is not None:
        cfg.num_batches = num_batches
        logger.info(f"Override: num_batches = {num_batches}")

    if results_table_path is not None:
        cfg.results_table_path = results_table_path
        logger.info(f"Override: results_table_path = {results_table_path}")

    if prerequisites is not None:
        cfg.prerequisites = prerequisites
        logger.info(f"Override: prerequisites = {prerequisites}")

    if save_init is not None:
        cfg.save_init = save_init
        logger.info(f"Override: save_init = {save_init}")

    if compile_flag is not None:
        cfg.compile = compile_flag
        logger.info(f"Override: compile = {compile_flag}")

    if config_override:
        for override in config_override:
            key, value = override.split("=", 1)
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
            OmegaConf.update(cfg, key, value, merge=False)
            logger.info(f"Override: {key} = {value}")


def save_config(cfg: DictConfig, output_path: Path) -> Path:
    config_save_path = output_path / "config.yaml"
    with open(config_save_path, "w") as f:
        OmegaConf.save(cfg, f)

    logger.info(f"✅ Configuration saved to: {config_save_path}")

    return config_save_path


def save_eval_results_json(
    eval_results: List[Any],
    output_path: Path,
) -> Optional[Path]:
    if not eval_results:
        return None

    results_json_path = output_path / "eval_results.json"
    results_list = [r._asdict() if hasattr(r, "_asdict") else r for r in eval_results]

    with open(results_json_path, "w") as f:
        json.dump(results_list, f, indent=2)

    logger.info(f"💾 Evaluation results saved to: {results_json_path}")

    return results_json_path


def resolve_last_timestamp(adapter_path: str) -> str:
    if "{LAST_TIMESTAMP}" not in adapter_path:
        return adapter_path

    path_parts = adapter_path.split("{LAST_TIMESTAMP}")
    if len(path_parts) != 2:
        raise ValueError(f"Invalid LAST_TIMESTAMP usage in path: {adapter_path}")

    parent_dir = Path(path_parts[0].rstrip("/"))
    remaining_path = path_parts[1].lstrip("/")

    if not parent_dir.exists():
        raise FileNotFoundError(f"Parent directory not found: {parent_dir}")

    timestamp_dirs = []
    for item in parent_dir.iterdir():
        if item.is_dir() and len(item.name) == 15 and item.name[8] == "_":
            try:
                time.strptime(item.name, "%Y%m%d_%H%M%S")
                timestamp_dirs.append(item)
            except ValueError:
                continue

    if not timestamp_dirs:
        raise FileNotFoundError(f"No timestamp directories found in: {parent_dir}")

    timestamp_dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    latest_timestamp = timestamp_dirs[0].name

    resolved_path = str(parent_dir / latest_timestamp / remaining_path)

    logger.info(f"🔍 Resolved LAST_TIMESTAMP: {adapter_path} -> {resolved_path}")

    return resolved_path


def save_evaluation_result_to_table(
    adapter_path: str,
    dataset_repo_id: str,
    dataset_name: Optional[str],
    result: Any,
    model: str,
    output_dir: Path,
    table_path: str,
) -> None:
    table_file = Path(table_path)
    table_file.parent.mkdir(parents=True, exist_ok=True)

    result_dict = result._asdict() if hasattr(result, "_asdict") else result

    row = {
        "adapter_path": adapter_path,
        "dataset_repo_id": dataset_repo_id,
        "dataset_name": dataset_name,
        "model": model,
        "output_dir": str(output_dir),
        **result_dict,
    }

    lock_path = table_file.parent / f".{table_file.name}.lock"

    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

        try:
            if table_file.exists():
                df = pd.read_csv(table_file)
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            else:
                df = pd.DataFrame([row])

            temp_path = table_file.parent / f".{table_file.name}.tmp"
            df.to_csv(temp_path, index=False)
            temp_path.replace(table_file)

            logger.info(f"💾 Result saved to table: {table_file}")

        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def save_training_results_to_table(
    results_list: List[Any],
    config_dict: Dict[str, Any],
    output_dir: Path,
    table_path: Optional[str] = None,
) -> None:
    if table_path is None:
        return

    if not results_list:
        return

    table_file = Path(table_path)
    table_file.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "output_dir": str(output_dir),
        **config_dict,
    }

    evals_data = []
    for result in results_list:
        result_dict = result._asdict() if hasattr(result, "_asdict") else result
        evals_data.append(result_dict)

    row["evals"] = json.dumps(evals_data)

    lock_path = table_file.parent / f".{table_file.name}.lock"

    with open(lock_path, "w") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)

        try:
            if table_file.exists():
                df = pd.read_csv(table_file)
                df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
            else:
                df = pd.DataFrame([row])

            temp_path = table_file.parent / f".{table_file.name}.tmp"
            df.to_csv(temp_path, index=False)
            temp_path.replace(table_file)

            logger.info(f"💾 Results saved to table: {table_file}")

        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def format_adapter_parameters(cfg: DictConfig) -> Tuple[str, int]:
    adapters = []

    if cfg.get("adapter_finals"):
        adapters.extend([{"final": adapter} for adapter in cfg.adapter_finals])

    if cfg.get("adapter_inits"):
        adapters.extend([{"init": adapter} for adapter in cfg.adapter_inits])

    if cfg.get("base_adapter"):
        adapters.append({"base": cfg.base_adapter})

    if not adapters:
        return "None", 0

    return json.dumps(adapters), len(adapters)


def create_merging_config(
    base_config_path: Path,
    selected_checkpoints: list[str],
    merge_method: str,
    dataset_repo_id: str,
    dataset_name: str,
    output_dir_suffix: str | None = None,
) -> dict[str, Any]:
    with open(base_config_path, "r") as f:
        config: dict[str, Any] = yaml.safe_load(f)

    if merge_method.lower() == "dareties":
        config["adapter_inits"] = [
            adapter.replace("adapter_epoch_0", "adapter_step_0")
            for adapter in selected_checkpoints
        ]
        config.pop("adapter_finals", None)
        config["merging_method"] = "DareTies"
        config["adapter_finals"] = selected_checkpoints
    elif merge_method.lower() == "ties":
        config["adapter_inits"] = [
            adapter.replace("adapter_epoch_0", "adapter_step_0")
            for adapter in selected_checkpoints
        ]
        config.pop("adapter_finals", None)
        config["merging_method"] = "TiesMerging"
        config["adapter_finals"] = selected_checkpoints
    elif merge_method.lower() == "regmeans":
        config["merging_method"] = "RegMean"
        config["adapter_finals"] = selected_checkpoints

        gram_paths = []
        for adapter_path in selected_checkpoints:
            adapter_name = Path(adapter_path).parent.name
            dataset_suffix = dataset_repo_id.replace("/", "_")
            if "output_dir" in config:
                base_output = Path(config["output_dir"])
                gram_dir = (
                    base_output.parent
                    / f"{base_output.name}_reggrams_{adapter_name}_{dataset_suffix}"
                )
                gram_paths.append(str(gram_dir / "grams.pt"))
        if gram_paths:
            config["gram_paths"] = gram_paths
    elif merge_method.lower() == "fisher":
        config["merging_method"] = "FisherMerging"
        config["adapter_finals"] = selected_checkpoints

        fisher_paths = []
        for adapter_path in selected_checkpoints:
            adapter_name = Path(adapter_path).parent.name
            dataset_suffix = dataset_repo_id.replace("/", "_")
            if "output_dir" in config:
                base_output = Path(config["output_dir"])
                fisher_dir = (
                    base_output.parent
                    / f"{base_output.name}_fisher_{adapter_name}_{dataset_suffix}"
                )
                fisher_paths.append(str(fisher_dir / "fisher_information.pt"))
        if fisher_paths:
            config["fisher_info_paths"] = fisher_paths
    elif merge_method.lower() == "average":
        config["merging_method"] = "Average"
        config["adapter_finals"] = selected_checkpoints
    elif merge_method.lower() == "average_full":
        config["merging_method"] = "FullFTAverage"
        config["checkpoint_paths"] = selected_checkpoints
        config.pop("adapter_finals", None)
        config.pop("adapter_inits", None)
    elif merge_method.lower() == "dareties_full":
        config["init_checkpoint_paths"] = [
            ckpt.replace("model_epoch_0", "model_step_0")
            for ckpt in selected_checkpoints
        ]
        config["checkpoint_paths"] = selected_checkpoints
        config["merging_method"] = "FullFTDareTies"
        config.pop("adapter_finals", None)
        config.pop("adapter_inits", None)
    else:
        raise NotImplementedError(f"Method {merge_method} not implemented")

    if output_dir_suffix and "output_dir" in config:
        base_output = Path(config["output_dir"])
        config["output_dir"] = str(
            base_output.parent / f"{base_output.name}_{output_dir_suffix}"
        )

    config["dataset"] = {
        "dataset_repo_id": dataset_repo_id,
        "dataset_name": dataset_name,
    }

    return config


def save_config_file(config: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False, indent=2)
