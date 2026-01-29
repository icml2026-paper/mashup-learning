from typing import Any, Optional

import torch
from omegaconf import DictConfig

from torch import nn
from torch.optim import Optimizer
from torchtune import config, modules, training
from torchtune.config._utils import _get_component_from_path
from torchtune.modules.embedding_utils import resize_token_embeddings
from torchtune.modules.optim import OptimizerInBackward
from torchtune.training.checkpointing._checkpoint_client import TrainingProgress

from mashup_learning.base_finetune_single_device import BaseFinetuneRecipeSingleDevice


class FullFinetuneRecipeSingleDevice(BaseFinetuneRecipeSingleDevice):
    def _init_subclass_specific(self, cfg: DictConfig) -> None:
        self.save_every_n_steps = cfg.get("save_every_n_steps")
        self.optimizer_in_bwd = cfg.optimizer_in_bwd
        self._log_grad_norm = cfg.get("log_grad_norm", False)

        if self.optimizer_in_bwd and self._clip_grad_norm is not None:
            raise RuntimeError(
                "Gradient clipping is not supported with optimizer_in_bwd: True"
            )
        if self.optimizer_in_bwd and self._gradient_accumulation_steps > 1:
            raise RuntimeError(
                "Gradient accumulation is not supported with optimizer_in_bwd: True"
            )

    def _setup_subclass_specific(self, checkpoint_dict: dict[str, Any]) -> None:
        cfg = self._cfg

        # Handle checkpoint resumption
        if self._resume_from_checkpoint:
            # If async checkpointing is enabled, intermediate checkpoints are saved asynchronously
            # using the DistributedCheckpointer.
            if self._enable_async_checkpointing:
                try:
                    checkpoint_dict = (
                        self._checkpoint_client.load_distributed_checkpoint(
                            self._model,
                            self._optimizer,
                            dataloader=self._dataloader,
                        )
                    )
                except Exception as e:
                    self._logger.warning(
                        f"Failed to load distributed checkpoint: {e}. Training will start from the base checkpoint."
                    )
            self._update_recipe_state(checkpoint_dict)

        # Setup checkpoint saving configuration
        if self.save_every_n_steps is None:
            self.save_every_n_steps = self._steps_per_epoch
            self.checkpoint_dir_prefix = "epoch"
        else:
            self.checkpoint_dir_prefix = "step"

        if (
            self._resume_from_checkpoint
            and self.global_step % self._steps_per_epoch == 0
        ):
            list(self._dataloader)

        # Handle token embedding resizing
        if cfg.get("resize_token_embeddings", False):
            resize_token_embeddings(self._model, self._tokenizer.vocab_size)

        # Handle initial checkpoint saving
        if cfg.get("save_init", False):
            self.save_intermediate_checkpoint(epoch=0, step=0)

    def _setup_model(
        self,
        cfg_model: DictConfig,
        enable_activation_checkpointing: bool,
        enable_activation_offloading: bool,
        compile_model: bool,
        checkpoint_dict: dict[str, Any],
    ) -> nn.Module:
        model_state_dict = checkpoint_dict[training.MODEL_KEY]

        with training.set_default_dtype(self._dtype), self._device:
            model = config.instantiate(cfg_model)

        if compile_model:
            training.compile_model(model)

        if enable_activation_checkpointing:
            training.set_activation_checkpointing(
                model, auto_wrap_policy={modules.TransformerSelfAttentionLayer}
            )

        model.load_state_dict(model_state_dict)

        # Validate model was loaded in with the expected dtype.
        training.validate_expected_param_dtype(
            model.named_parameters(), dtype=self._dtype
        )

        # Enable activation offloading
        self.activations_handling_ctx = training.get_act_offloading_ctx_manager(
            model, enable_activation_offloading
        )

        self._logger.info(f"Model is initialized with precision {self._dtype}.")

        if self._device.type != "cpu":
            memory_stats = training.get_memory_stats(device=self._device)
            training.log_memory_stats(memory_stats)

        return model

    def _setup_optimizer(
        self,
        cfg_optimizer: DictConfig,
        opt_state_dict: Optional[dict[str, Any]] = None,
    ) -> Optimizer:
        if self.optimizer_in_bwd:
            optimizer_cls = _get_component_from_path(cfg_optimizer.pop("_component_"))
            optimizer = OptimizerInBackward(
                params=self._model.parameters(),
                optimizer_cls=optimizer_cls,
                **cfg_optimizer,
            )
        else:
            optimizer = config.instantiate(
                cfg_optimizer, params=self._model.parameters()
            )
        if opt_state_dict:
            optimizer.load_state_dict(opt_state_dict)
        self._logger.info("Optimizer is initialized.")
        return optimizer

    def save_intermediate_checkpoint(
        self, epoch: int, step: Optional[int] = None
    ) -> None:
        self._logger.info("🐠 Saving checkpoint at epoch", epoch, "and step", step)
        sd = {k: v.cpu() for k, v in self._model.state_dict().items()}
        if step is not None:
            torch.save(sd, self._output_dir + f"/model_step_{step}.pt")
        else:
            torch.save(sd, self._output_dir + f"/model_epoch_{epoch}.pt")

    def save_checkpoint(self, epoch: int, **kwargs) -> None:
        step = kwargs.get("step", self.global_step)
        full_tensors = kwargs.get("full_tensors", False)

        # Since we might save at an epoch boundary, we need to increment the epoch counter
        training_progress_epoch = epoch
        if step % self._steps_per_epoch == 0:
            training_progress_epoch += 1

        self._checkpoint_client.save_checkpoint(
            model=self._model,
            optimizer=self._optimizer,
            training_progress=TrainingProgress(
                seed=self.seed,
                epochs_run=training_progress_epoch,
                total_epochs=self.total_epochs,
                max_steps_per_epoch=self.max_steps_per_epoch,
                dataloader_state_dict=self._dataloader.state_dict(),
                steps_run=step,
                total_training_steps=self.total_epochs * self._steps_per_epoch,
            ),
            epoch=epoch,
            single_device=True,
            full_tensors=full_tensors,
            dir_prefix=self.checkpoint_dir_prefix,
        )
