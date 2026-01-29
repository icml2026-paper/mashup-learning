from mashup_learning.evaluate import Evaluator
from omegaconf import DictConfig
from mashup_learning.merging.average import Average


class ZeroShotEval(Average):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)

    def setup(self):
        super().setup()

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
        """Evaluate the model on the specified split.

        Args:
            split: The split to evaluate on ('val' or 'test')
            step: The current training step
            max_batches: Maximum number of batches to evaluate (None for all)

        Returns:
            EvaluationResult with accuracy, perplexity, nll, split, and step
        """
        return self.evaluator.evaluate(
            self._model, split=split, step=step, max_batches=max_batches
        )
