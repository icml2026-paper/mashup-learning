import time
from functools import partial
from typing import Any, Optional
from warnings import warn

import torch
from omegaconf import DictConfig, ListConfig

from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler
from torchtune import config, training, utils
from torchtune.config._utils import _get_component_from_path
from torchtune.data import padded_collate_packed
from torchtune.datasets import ConcatDataset
from torchtune.modules.loss import SFTLoss
from torchtune.recipe_interfaces import FTRecipeInterface
from torchtune.training import DummyProfiler
from torchtune.training.checkpointing._checkpoint_client import CheckpointClient

from tqdm import tqdm

from mashup_learning.configure import Configurator
from mashup_learning.evaluate import Evaluator

from loguru import logger


configurator = Configurator()


class BaseFinetuneRecipeSingleDevice(FTRecipeInterface):
    def __init__(self, cfg: DictConfig) -> None:
        cfg = configurator.configure(cfg, type(self).__name__)
        self._cfg = cfg

        self._init_subclass_specific(cfg)

        self._device = utils.get_device(device=cfg.device)
        self._dtype = training.get_dtype(cfg.dtype, device=self._device)

        if self._dtype == torch.float16:
            raise ValueError(
                "fp16 precision is not supported in this recipe. Please use fp32 or bf16."
            )

        self._output_dir = cfg.output_dir
        self._log_every_n_steps = cfg.get("log_every_n_steps", 1)
        self._log_peak_memory_stats = cfg.get("log_peak_memory_stats", False)
        self._logger = logger

        if self._log_peak_memory_stats and self._device.type == "cpu":
            self._logger.info(
                "log_peak_memory_stats was set to True, however, training uses cpu. Setting log_peak_memory_stats=False."
            )
            self._log_peak_memory_stats = False

        self._resume_from_checkpoint = cfg.resume_from_checkpoint
        self._gradient_accumulation_steps = cfg.gradient_accumulation_steps
        self._clip_grad_norm = cfg.get("clip_grad_norm", None)

        self._checkpoint_client = CheckpointClient(cfg)
        self._enable_async_checkpointing = cfg.get("enable_async_checkpointing", False)

        self._enable_activation_checkpointing = cfg.get(
            "enable_activation_checkpointing", False
        )
        self._enable_activation_offloading = cfg.get(
            "enable_activation_offloading", False
        )
        if self._enable_activation_offloading:
            if self._device.type != "cuda" and self._device.type != "xpu":
                raise RuntimeError(
                    "enable_activation_offloading should only be True when training on CUDA or XPU"
                )
            if not self._enable_activation_checkpointing:
                raise RuntimeError(
                    "enable_activation_offloading should only be True when enable_activation_checkpointing is True"
                )
        elif (
            self._enable_activation_checkpointing
            and cfg.checkpointer.model_type != "LLAMA3_VISION"
        ):
            utils.log_rank_zero(
                self._logger,
                "Hint: enable_activation_checkpointing is True, but enable_activation_offloading isn't. "
                "Enabling activation offloading should reduce memory further.",
            )

        self.seed = training.set_seed(
            seed=cfg.seed, debug_mode=cfg.get("cudnn_deterministic_mode", "warn")
        )
        self.epochs_run = 0
        self.total_epochs = cfg.epochs
        self.max_steps_per_epoch = cfg.max_steps_per_epoch
        self.global_step = 0

    def _init_subclass_specific(self, cfg: DictConfig) -> None:
        pass

    def _update_recipe_state(self, ckpt_dict: dict[str, Any]) -> None:
        if training.STEPS_KEY in ckpt_dict:
            self.global_step = ckpt_dict[training.STEPS_KEY]
        self.epochs_run = ckpt_dict[training.EPOCHS_KEY]

        if self.seed != ckpt_dict[training.SEED_KEY]:
            warn(
                message=(
                    "Config value for seed does not match the checkpoint value, "
                    f"using the checkpoint value: {ckpt_dict[training.SEED_KEY]}"
                )
            )
            self.seed = ckpt_dict[training.SEED_KEY]

        if self.max_steps_per_epoch != ckpt_dict[training.MAX_STEPS_KEY]:
            warn(
                message=(
                    "Config value for max_steps_per_epoch does not match the checkpoint value, "
                    f"using the checkpoint value: {ckpt_dict[training.MAX_STEPS_KEY]}"
                )
            )
            self.max_steps_per_epoch = ckpt_dict[training.MAX_STEPS_KEY]

        if self.total_epochs != ckpt_dict[training.TOTAL_EPOCHS_KEY]:
            warn(
                message=(
                    "Config value for total_epochs does not match the checkpoint value, "
                    f"using the config value: {self.total_epochs}"
                )
            )

    def setup(self, **kwargs) -> None:
        cfg = self._cfg
        self._metric_logger = config.instantiate(cfg.metric_logger)
        self._metric_logger.log_config(cfg)

        self._compile = cfg.compile
        if cfg.device == "npu" and cfg.compile:
            raise ValueError(
                "NPU does not support model compilation. Please set `compile: False` in the config."
            )

        checkpoint_dict = self._checkpoint_client.load_base_checkpoint()

        self._model = self._setup_model(
            cfg_model=cfg.model,
            enable_activation_checkpointing=self._enable_activation_checkpointing,
            enable_activation_offloading=self._enable_activation_offloading,
            compile_model=self._compile,
            checkpoint_dict=checkpoint_dict,
        )

        self._tokenizer = config.instantiate(cfg.tokenizer)
        self._logger.info("Tokenizer is initialized from file.")

        self._optimizer = self._setup_optimizer(
            cfg_optimizer=cfg.optimizer,
            opt_state_dict=(
                checkpoint_dict[training.OPT_KEY]
                if training.OPT_KEY in checkpoint_dict
                else None
            ),
        )

        self._loss_fn = config.instantiate(cfg.loss)
        if isinstance(self._loss_fn, SFTLoss):
            self._loss_fn.set_model_output(self._model)
        if self._compile:
            self._loss_fn = training.compile_loss(self._loss_fn)
        self._logger.info("Loss is initialized.")

        collate_name = cfg.get("collate_fn", "torchtune.data.padded_collate_sft")
        self._dataloader = self._setup_data(
            cfg_dataset=cfg.dataset,
            shuffle=cfg.shuffle,
            batch_size=cfg.batch_size,
            collate_fn=collate_name,
            split="train",
        )

        self._steps_per_epoch = (
            len(self._dataloader) // self._gradient_accumulation_steps
        )
        if (
            self.max_steps_per_epoch is not None
            and self.max_steps_per_epoch < self._steps_per_epoch
        ):
            self._steps_per_epoch = self.max_steps_per_epoch

        self._lr_scheduler = self._setup_lr_scheduler(
            cfg_lr_scheduler=cfg.lr_scheduler,
            num_training_steps=self.total_epochs * self._steps_per_epoch,
            last_epoch=self.global_step - 1,
        )

        torch.cuda.manual_seed(self.seed)
        self._logger.info(f"Seed: {self.seed}")
        torch.backends.cudnn.deterministic = True

        self._eval_on_test_before_training = cfg.get(
            "eval_on_test_before_training", False
        )
        self._eval_on_val_before_training = cfg.get(
            "eval_on_val_before_training", False
        )
        self._eval_on_test_intermediate = cfg.get("eval_on_test_intermediate", False)
        self._eval_on_val_intermediate = cfg.get("eval_on_val_intermediate", False)
        self._eval_on_test_final = cfg.get("eval_on_test_final", False)
        self._eval_on_val_final = cfg.get("eval_on_val_final", False)

        self._setup_eval_dataloaders()

        self.evaluator = Evaluator(
            val_dataloader=self._val_dataloader,
            test_dataloader=self._test_dataloader,
            device=cfg.device,
            batch_size=cfg.val_batch_size,
            shift=cfg.eval_shift,
            evaluator_type=cfg.evaluator,
            loss_fn=self._loss_fn,
            metric_logger=self._metric_logger,
            task_name=cfg.task_name,
            tokenizer=self._tokenizer,
            model_name=cfg.model._component_.split(".")[-1],
        )

        self._checkpoint_every_n_steps = cfg.get("checkpoint_every_n_steps", 123456789)
        self._do_evaluate = cfg.get("do_evaluate", True)
        self._do_train = cfg.get("do_train", True)
        self._eval_every_n_steps = cfg.get("eval_every_n_steps", 10)
        self._save_final_checkpoint = cfg.get("save_final_checkpoint", True)

        self._setup_subclass_specific(checkpoint_dict)

        self._metric_logger._wandb.config.update(
            {
                "output_dir": self._output_dir,
                "method": self.__class__.__name__,
                "task": cfg.task_name,
                "model.name": cfg.model_name,
            },
            allow_val_change=True,
        )

    def _setup_subclass_specific(self, checkpoint_dict: dict[str, Any]) -> None:
        pass

    def _setup_profiler(
        self, cfg_profiler: DictConfig | None = None
    ) -> torch.profiler.profile | DummyProfiler:
        raise NotImplementedError()

    def _setup_model(
        self,
        cfg_model: DictConfig,
        enable_activation_checkpointing: bool,
        enable_activation_offloading: bool,
        compile_model: bool,
        checkpoint_dict: dict[str, Any],
    ) -> nn.Module:
        raise NotImplementedError("Subclasses must implement _setup_model")

    def _get_activations_handling_ctx(
        self, model: nn.Module, enable_activation_offloading: bool
    ):
        return training.get_act_offloading_ctx_manager(
            model, enable_activation_offloading
        )

    def _setup_optimizer(
        self,
        cfg_optimizer: DictConfig,
        opt_state_dict: Optional[dict[str, Any]] = None,
    ) -> Optimizer:
        raise NotImplementedError("Subclasses must implement _setup_optimizer")

    def _setup_lr_scheduler(
        self,
        cfg_lr_scheduler: DictConfig,
        num_training_steps: int,
        last_epoch: int,
    ) -> LambdaLR:
        lr_scheduler = config.instantiate(
            cfg_lr_scheduler,
            optimizer=self._optimizer,
            num_training_steps=num_training_steps,
            last_epoch=last_epoch,
        )
        self._logger.info("Learning rate scheduler is initialized.")
        return lr_scheduler

    def _setup_eval_dataloaders(self):
        self._val_dataloader, self._test_dataloader = None, None

        if (
            self._eval_on_val_before_training
            or self._eval_on_val_intermediate
            or self._eval_on_val_final
        ):
            self._val_dataloader = self._setup_data(
                cfg_dataset=self._cfg.dataset,
                shuffle=False,
                batch_size=self._cfg.val_batch_size,
                collate_fn=self._cfg.get(
                    "collate_fn", "torchtune.data.padded_collate_sft"
                ),
                split="validation",
            )

        if (
            self._eval_on_test_before_training
            or self._eval_on_test_intermediate
            or self._eval_on_test_final
        ):
            self._test_dataloader = self._setup_data(
                cfg_dataset=self._cfg.dataset,
                shuffle=False,
                batch_size=self._cfg.val_batch_size,
                collate_fn=self._cfg.get(
                    "collate_fn", "torchtune.data.padded_collate_sft"
                ),
                split="test",
            )

    def _setup_data(
        self,
        cfg_dataset: DictConfig,
        shuffle: bool,
        batch_size: int,
        collate_fn: str,
        split: str = "train",
    ) -> StatefulDataLoader:
        if isinstance(cfg_dataset, ListConfig):
            datasets = [
                config.instantiate(single_cfg_dataset, self._tokenizer, split=split)
                for single_cfg_dataset in cfg_dataset
            ]
            ds = ConcatDataset(datasets=datasets)
            packed = getattr(ds, "packed", False)
        else:
            ds = config.instantiate(cfg_dataset, self._tokenizer, split=split)
            packed = cfg_dataset.get("packed", False)

        # Instantiate collate_fn
        if "left_pad_sequence" in collate_fn:
            raise RuntimeError("left_pad_sequence collator is only for inference.")
        collate_fn = _get_component_from_path(collate_fn)

        sampler = StatefulDistributedSampler(
            ds,
            num_replicas=1,
            rank=0,
            shuffle=shuffle,
            seed=self.seed,
        )

        dataloader = StatefulDataLoader(
            dataset=ds,
            batch_size=batch_size,
            sampler=sampler,
            collate_fn=(
                partial(
                    collate_fn,
                    padding_idx=self._tokenizer.pad_id,
                    ignore_idx=self._loss_fn.ignore_index,
                )
                if not packed
                else padded_collate_packed
            ),
            # dropping last avoids shape issues with compile + flex attention
            drop_last=True,
        )

        return dataloader

    def save_checkpoint(self, epoch: int, **kwargs) -> None:
        raise NotImplementedError("Subclasses must implement save_checkpoint")

    def evaluate(self, split: str, step: int):
        if self._do_evaluate:
            result = self.evaluator.evaluate(self._model, split=split, step=step)
            return result
        else:
            self._logger.warning("⚠️ Warning: This run is set up to skip evaluation")
            return None

    def _loss_step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        labels = batch.pop("labels")

        with self.activations_handling_ctx:
            outputs = self._model(**batch)

        if not isinstance(self._loss_fn, SFTLoss):
            labels = labels.reshape(-1)
            outputs = outputs.reshape(-1, outputs.size(-1))

        loss = self._loss_fn(outputs, labels)

        del outputs

        return loss

    def train(self, **kwargs) -> None:
        if self._eval_on_test_before_training:
            self._logger.info("🐠 Evaluating on test before training")
            self.evaluate(split="test", step=0)
        if self._eval_on_val_before_training:
            self._logger.info("🐠 Evaluating on val before training")
            self.evaluate(split="val", step=0)

        if not self._do_train:
            return

        t0 = time.perf_counter()
        running_loss = 0
        num_tokens = 0

        for curr_epoch in range(self.epochs_run, self.total_epochs):
            pbar = tqdm(total=self._steps_per_epoch)
            self._dataloader.sampler.set_epoch(curr_epoch)

            for idx, batch in enumerate(self._dataloader):
                utils.batch_to_device(batch, self._device)
                current_num_tokens = (
                    batch["labels"] != self._loss_fn.ignore_index
                ).sum()
                num_tokens += current_num_tokens

                current_loss = self._loss_step(batch) * current_num_tokens
                running_loss += current_loss
                current_loss.backward()

                if (idx + 1) % self._gradient_accumulation_steps == 0:
                    training.scale_grads(self._model, 1 / num_tokens)

                    grad_norm = None
                    if self._clip_grad_norm is not None:
                        grad_norm = torch.nn.utils.clip_grad_norm_(
                            self._model.parameters(),
                            max_norm=float(self._clip_grad_norm),
                        )

                    self._optimizer.step()
                    self._optimizer.zero_grad(set_to_none=True)
                    self._lr_scheduler.step()
                    self.global_step += 1

                    if self.global_step % self._checkpoint_every_n_steps == 0:
                        self.save_intermediate_checkpoint(self.global_step)

                    loss_to_log = running_loss.detach().item() / num_tokens
                    pbar.update(1)
                    pbar.set_description(
                        f"{curr_epoch + 1}|{self.global_step}|Loss: {loss_to_log}"
                    )

                    if self.global_step % self._log_every_n_steps == 0:
                        time_per_step = time.perf_counter() - t0
                        log_dict = {
                            "loss": loss_to_log,
                            "lr": self._optimizer.param_groups[0]["lr"],
                            "tokens_per_second_per_gpu": num_tokens / time_per_step,
                        }
                        if self._device.type != "cpu" and self._log_peak_memory_stats:
                            log_dict.update(
                                training.get_memory_stats(device=self._device)
                            )
                        if grad_norm is not None:
                            log_dict.update({"grad_norm": grad_norm})
                        self._metric_logger.log_dict(
                            log_dict,
                            step=self.global_step,
                        )

                    running_loss = 0
                    num_tokens = 0
                    t0 = time.perf_counter()

                if (
                    (idx + 1) // self._gradient_accumulation_steps
                ) == self.max_steps_per_epoch:
                    break

                if self.global_step % self._eval_every_n_steps == 0:
                    if self._eval_on_val_intermediate:
                        self._logger.info("🐠 Evaluating on val intermediate")
                        self.evaluate(split="val", step=self.global_step)
                    if self._eval_on_test_intermediate:
                        self._logger.info("🐠 Evaluating on test intermediate")
                        self.evaluate(split="test", step=self.global_step)

            self.epochs_run += 1

            if self._eval_on_test_final:
                self._logger.info("🐠 Evaluating on test final")
                self.evaluate(split="test", step=self.global_step)
            if self._eval_on_val_final:
                self._logger.info("🐠 Evaluating on val final")
                self.evaluate(split="val", step=self.global_step)

            if self._save_final_checkpoint:
                start_save_checkpoint = time.perf_counter()
                self._logger.info("Starting checkpoint save...")
                self.save_checkpoint(epoch=curr_epoch)
                self._logger.info(
                    "Checkpoint saved in {:.2f} seconds.".format(
                        time.perf_counter() - start_save_checkpoint
                    )
                )

    def save_intermediate_checkpoint(self, idx: int) -> None:
        pass

    def cleanup(self, **kwargs) -> None:
        self._metric_logger.close()
