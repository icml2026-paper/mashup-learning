import time
import os
from pathlib import Path
from omegaconf import DictConfig, OmegaConf


class Configurator:
    def configure(self, cfg: DictConfig, class_name: str) -> DictConfig:
        model_config_path = Path(cfg.model_config)
        if not model_config_path.exists():
            raise FileNotFoundError(f"Model config file not found: {model_config_path}")
        model_cfg = OmegaConf.load(model_config_path)
        cfg = OmegaConf.merge(cfg, model_cfg)

        model_name = model_config_path.stem
        task_name = cfg.dataset.dataset_repo_id.replace("/", "_")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        run_name = f"{class_name}_{model_name}_{task_name}"
        output_dir = os.path.join(
            "results", class_name, model_name, task_name, timestamp
        )
        group_name = f"{class_name}_{model_name}"

        cfg.task_name = task_name
        if cfg.metric_logger is not None:
            cfg.metric_logger.name = run_name
            cfg.metric_logger.group = group_name
        cfg.checkpointer.output_dir = output_dir
        cfg.model_name = model_name
        if cfg.output_dir is None:
            cfg.output_dir = output_dir

        return cfg
