from mashup_learning.lora_finetune_single_device import LoRAFinetuneRecipeSingleDevice
from omegaconf import DictConfig
import torch
from tqdm import tqdm
from torchtune import utils, training
from mashup_learning.evaluate import EvaluationResult


class FisherInformation(LoRAFinetuneRecipeSingleDevice):
    """
    Compute Fisher Information for an adapter.
    Requires: base_adapter (single adapter path to compute Fisher info on)
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        if not self.base_adapter:
            raise ValueError(
                "FisherInformation requires 'base_adapter' to be specified"
            )

        self._logger.info(
            f"🧶 Computing Fisher information for adapter: {self.base_adapter}"
        )

    def setup(self):
        super().setup()
        self._load_adapter(self.base_adapter)
        self._model.skip_output_layer = False
        self._fisher_accumulator = self._init_fisher_accumulator()

    def _score_function(self, outputs, labels) -> torch.Tensor:
        probs = torch.nn.functional.softmax(outputs, dim=-1)
        label_probs = probs[torch.arange(probs.shape[0]), labels]
        return label_probs.mean()

    def _init_fisher_accumulator(self):
        accumulator = {}
        for name, param in self._model.named_parameters():
            if param.requires_grad:
                accumulator[name] = torch.zeros_like(param)
        return accumulator

    def _update_fisher_accumulator(self):
        for name, param in self._model.named_parameters():
            if param.requires_grad:
                self._fisher_accumulator[name] += param.grad.pow(2).detach()

    def _normalize_fisher_accumulator(self, num_steps: int):
        for name, param in self._fisher_accumulator.items():
            self._fisher_accumulator[name] /= num_steps
        return self._fisher_accumulator

    def _loss_step(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        # Shape [b, s], needed for the loss not the model
        labels = batch.pop("labels")
        # run model
        with self.activations_handling_ctx:
            outputs = self._model(**batch)

        labels = labels.reshape(-1)
        outputs = outputs.reshape(-1, outputs.size(-1))

        # Compute loss
        loss = self._score_function(outputs, labels)

        # free outputs otherwise it peaks backward memory
        del outputs

        return loss

    def evaluate(
        self, split: str = "train", step: int = 0, max_batches: int | None = None
    ):
        """Evaluate and compute Fisher information for the adapter.

        Args:
            split: The split to compute Fisher info on (unused, for API compatibility)
            step: The current step (unused, for API compatibility)
            max_batches: Maximum number of batches to process (None for all)

        Returns:
            dict: The computed Fisher information accumulator
        """
        self._logger.info("Estimating Fisher information")
        total = max_batches if max_batches is not None else len(self._dataloader)
        pbar = tqdm(desc="Estimating Fisher information", total=total)
        num_steps = 0
        for idx, batch in enumerate(self._dataloader):
            if max_batches is not None and idx >= max_batches:
                break
            num_steps += 1
            utils.batch_to_device(batch, self._device)
            num_tokens = (batch["labels"] != self._loss_fn.ignore_index).sum()
            if batch["tokens"].shape[1] > 500:
                continue
            # Loss is normalized by default so we multiply by the number of tokens
            # This way we can normalize by the total number of tokens if we're accumulating gradients
            current_loss = self._loss_step(batch) * num_tokens
            # break
            current_loss.backward()
            training.scale_grads(self._model, 1 / num_tokens)
            self._update_fisher_accumulator()
            self._optimizer.zero_grad(set_to_none=True)
            pbar.update()
        self._normalize_fisher_accumulator(num_steps)
        pbar.close()

        self.save_fisher_accumulator()

        return EvaluationResult(0, 0, 0, 0, 0)

    def save_fisher_accumulator(self):
        torch.save(
            self._fisher_accumulator, self._output_dir + "/fisher_information.pt"
        )
