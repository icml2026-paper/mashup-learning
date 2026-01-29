import torch
from mashup_learning.evaluate import Evaluator
from omegaconf import DictConfig
from mashup_learning.full_finetune_single_device import FullFinetuneRecipeSingleDevice


class FullFTZeroShotEval(FullFinetuneRecipeSingleDevice):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self.checkpoint_path = cfg.checkpoint_path

    def load_checkpoint(self, checkpoint_path: str):
        checkpoint_sd = torch.load(checkpoint_path)
        self._model.load_state_dict(checkpoint_sd)

    def setup(self):
        super().setup()

        self.load_checkpoint(self.checkpoint_path)

        self.evaluator = Evaluator(
            val_dataloader=self._dataloader,
            test_dataloader=None,
            device=self._cfg.device,
            batch_size=self._cfg.val_batch_size,
            shift=self._cfg.eval_shift,
            evaluator_type=self._cfg.evaluator,
            loss_fn=self._loss_fn,
            metric_logger=self._metric_logger,
            task_name=self._cfg.task_name,
            tokenizer=self._tokenizer,
            model_name=self._cfg.model._component_.split(".")[-1],
        )

    def evaluate(self, split: str, step: int, max_batches: int | None = None):
        return self.evaluator.evaluate(
            self._model, split=split, step=step, max_batches=max_batches
        )
