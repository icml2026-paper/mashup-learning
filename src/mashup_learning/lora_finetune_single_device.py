from typing import Any

import torch
import torchtune.modules.common_utils as common_utils
from omegaconf import DictConfig

from torch import nn
from torch.optim import Optimizer
from torchtune import config, modules, training
from torchtune.modules.peft import (
    get_adapter_params,
    get_lora_module_names,
    set_trainable_params,
    validate_missing_and_unexpected_for_lora,
)
from loguru import logger

from mashup_learning.base_finetune_single_device import BaseFinetuneRecipeSingleDevice


class LoRAFinetuneRecipeSingleDevice(BaseFinetuneRecipeSingleDevice):
    def _init_subclass_specific(self, cfg: DictConfig) -> None:
        self.adapter_finals = cfg.get("adapter_finals", None)
        self.adapter_inits = cfg.get("adapter_inits", None)
        self.base_adapter = cfg.get("base_adapter", None)
        self._save_adapter_weights_only = cfg.get("save_adapter_weights_only", False)
        self.eval_results = []

    def _get_logger(self, cfg: DictConfig):
        return logger

    def _setup_subclass_specific(self, checkpoint_dict: dict[str, Any]) -> None:
        common_utils._use_low_cpu_ram = self._cfg.get("low_cpu_ram", False)

        if self._cfg.get("resume_adapter_from_checkpoint", False) and self.base_adapter:
            self._logger.info("👀 Loading adapter from checkpoint", self.base_adapter)
            self._load_adapter(str(self.base_adapter))

        if self._cfg.get("save_init", False):
            self.save_intermediate_checkpoint(0)

    def _setup_model(
        self,
        cfg_model: DictConfig,
        enable_activation_checkpointing: bool,
        enable_activation_offloading: bool,
        compile_model: bool,
        checkpoint_dict: dict[str, Any],
    ) -> nn.Module:
        base_model_state_dict = checkpoint_dict[training.MODEL_KEY]
        lora_weights_state_dict = (
            checkpoint_dict[training.ADAPTER_KEY]
            if training.ADAPTER_KEY in checkpoint_dict
            else None
        )
        with training.set_default_dtype(self._dtype), self._device:
            model = config.instantiate(cfg_model)

        self._lora_rank = cfg_model.lora_rank
        self._lora_alpha = cfg_model.lora_alpha
        self._lora_attn_modules = list(cfg_model.lora_attn_modules)
        self._apply_lora_to_mlp = cfg_model.apply_lora_to_mlp
        self._apply_lora_to_output = getattr(cfg_model, "apply_lora_to_output", False)
        self._adapter_config = {
            "r": self._lora_rank,
            "lora_alpha": self._lora_alpha,
            "target_modules": get_lora_module_names(
                self._lora_attn_modules,
                self._apply_lora_to_mlp,
                self._apply_lora_to_output,
            ),
            "peft_type": "LORA",
        }

        self.adapter_params = get_adapter_params(model)
        self._is_dora = any(["magnitude" in k for k in self.adapter_params.keys()])
        set_trainable_params(model, self.adapter_params)

        if compile_model:
            training.compile_model(model)

        if enable_activation_checkpointing:
            training.set_activation_checkpointing(
                model, auto_wrap_policy={modules.TransformerSelfAttentionLayer}
            )

        base_missing, base_unexpected = model.load_state_dict(
            base_model_state_dict, strict=False
        )
        if self._is_dora:
            raise NotImplementedError()
        if lora_weights_state_dict:
            lora_missing, lora_unexpected = model.load_state_dict(
                lora_weights_state_dict, strict=False
            )
        else:
            lora_missing, lora_unexpected = None, None

        validate_missing_and_unexpected_for_lora(
            lora_attn_modules=self._lora_attn_modules,
            apply_lora_to_mlp=self._apply_lora_to_mlp,
            apply_lora_to_output=self._apply_lora_to_output,
            state_dict_keys=model.state_dict().keys(),
            base_missing=base_missing,
            base_unexpected=base_unexpected,
            lora_missing=lora_missing,
            lora_unexpected=lora_unexpected,
        )

        training.validate_expected_param_dtype(
            self.adapter_params.items(), dtype=self._dtype
        )

        self.activations_handling_ctx = training.get_act_offloading_ctx_manager(
            model, enable_activation_offloading
        )

        self._logger.info(f"Model is initialized with precision {self._dtype}.")

        if self._device.type != "cpu":
            memory_stats = training.get_memory_stats(device=self._device)
            training.log_memory_stats(memory_stats)
        return model

    def _load_adapter(self, adapter_path: str) -> None:
        self._install_adapter(torch.load(adapter_path))

    def _install_adapter(self, adapter: dict[str, torch.Tensor]):
        self._logger.info("Installing adapter")
        sd = self._model.state_dict()
        for k, v in adapter.items():
            sd[k] = v
        self._model.load_state_dict(sd)

    def _setup_optimizer(
        self, cfg_optimizer: DictConfig, opt_state_dict: dict[str, Any] | None = None
    ) -> Optimizer:
        optimizer = config.instantiate(cfg_optimizer, self._model.parameters())
        if opt_state_dict:
            optimizer.load_state_dict(opt_state_dict)

        self._logger.info("Optimizer and loss are initialized.")
        return optimizer

    def save_intermediate_checkpoint(self, idx: int) -> None:
        adapter_state_dict = {}
        with torch.no_grad():
            for name, param in self._model.named_parameters():
                if "lora" in name:
                    clean_name = name.replace("_checkpoint_wrapped_module.", "")
                    adapter_state_dict[clean_name] = param.data.clone().cpu()

        torch.save(adapter_state_dict, self._output_dir + f"/adapter_step_{idx}.pt")

    def save_checkpoint(self, epoch: int, **kwargs) -> None:
        adapter_state_dict = {}
        with torch.no_grad():
            for name, param in self._model.named_parameters():
                if "lora" in name:
                    clean_name = name.replace("_checkpoint_wrapped_module.", "")
                    adapter_state_dict[clean_name] = param.data.clone().cpu()

        torch.save(adapter_state_dict, self._output_dir + f"/adapter_epoch_{epoch}.pt")

    def evaluate(self, split: str, step: int):
        result = super().evaluate(split, step)
        if result is not None:
            self.eval_results.append(result)
        return result

    def _clean_names(self, adapter: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        adapter_ = {}
        for name in adapter.keys():
            name_ = name.replace("_checkpoint_wrapped_module.", "")
            adapter_[name_] = adapter[name]
        return adapter_
