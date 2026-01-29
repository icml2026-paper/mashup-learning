import torch
from torchtune import utils
from collections import namedtuple
from loguru import logger

EvaluationResult = namedtuple(
    "EvaluationResult", ["accuracy", "perplexity", "nll", "split", "step"]
)


class Evaluator:
    def __init__(
        self,
        val_dataloader,
        test_dataloader,
        device,
        loss_fn,
        metric_logger,
        model_name,
        batch_size=1,
        shift=0,
        task_name=None,
        tokenizer=None,
        evaluator_type: str = "likelihood",
        max_length=2048,
    ):
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.shift = shift
        self.evaluator_type = evaluator_type
        self.loss_fn = loss_fn
        self.metric_logger = metric_logger
        self.model_name = model_name

    def evaluate(
        self,
        model,
        split: str,
        step: int,
        min_accuracy: float = 0.0,
        max_batches: int | None = None,
    ):
        if self.evaluator_type == "likelihood":
            return self.likelihood_evaluate(
                model, split, step, min_accuracy, max_batches
            )
        elif self.evaluator_type == "prediction":
            return self.prediction_evaluate(
                model, split, step, min_accuracy, max_batches
            )
        else:
            raise ValueError(f"Invalid evaluator type: {self.evaluator_type}")

    def likelihood_evaluate(
        self,
        model,
        split: str,
        step: int,
        min_accuracy: float = 0.0,
        max_batches: int | None = None,
    ):
        logger.info(f"🍎 Evaluating {split} (per-token mode)")

        dataloader = self.val_dataloader if split == "val" else self.test_dataloader
        torch.cuda.empty_cache()
        model.eval()
        original_skip_output_layer = model.skip_output_layer
        model.skip_output_layer = False

        total = 0
        correct = 0
        ce_loss = []
        for idx, batch in enumerate(dataloader):
            if max_batches is not None and idx >= max_batches:
                logger.info("Reached max_batches, stopping evaluation")
                break
            utils.batch_to_device(batch, self.device)
            labels = batch.pop("labels")
            if self.model_name == "lora_llama2_7b":
                labels[labels == 29871] = self.loss_fn.ignore_index
            elif "mistral_7b" in self.model_name:
                labels[labels == 28705] = self.loss_fn.ignore_index

            ignore_mask = labels == self.loss_fn.ignore_index

            total += labels.shape[0]
            with torch.no_grad():
                logits = model(**batch)

            # Per-token evaluation: compute accuracy across all tokens
            answer_logits = logits[~ignore_mask].reshape(-1, logits.shape[-1])
            labels_flat = labels[~ignore_mask].reshape(-1)
            ce_loss.append(
                torch.nn.functional.cross_entropy(answer_logits, labels_flat)
                .cpu()
                .item()
            )
            correct += (
                sum(answer_logits.argmax(dim=-1) == labels_flat).cpu().item()
                / answer_logits.shape[0]
            )

        accuracy = correct / total
        perplexity = torch.exp(torch.tensor(ce_loss).mean()).cpu().item()
        nll = torch.tensor(ce_loss).mean().item()

        logger.info(f"accuracy: {accuracy}")
        logger.info(f"perplexity: {perplexity}")

        model.train()
        model.skip_output_layer = original_skip_output_layer

        self.metric_logger.log_dict(
            {
                f"{split}_accuracy": accuracy,
                f"{split}_perplexity": perplexity,
                f"{split}_nll": nll,
            },
            step=step,
        )

        return EvaluationResult(
            accuracy=accuracy, perplexity=perplexity, nll=nll, split=split, step=step
        )

    def prediction_evaluate(
        self,
        model,
        split: str,
        step: int,
        min_accuracy: float = 0.0,
        max_batches: int | None = None,
    ):
        logger.info("🐠 Evaluating")
        dataloader = self.val_dataloader if split == "val" else self.test_dataloader
        torch.cuda.empty_cache()
        model.eval()
        original_skip_output_layer = model.skip_output_layer
        model.skip_output_layer = False

        total = 0
        correct = 0
        ce_loss = []
        for idx, batch in enumerate(dataloader):
            if max_batches is not None and idx >= max_batches:
                logger.info("Reached max_batches, stopping evaluation")
                break
            utils.batch_to_device(batch, self.device)
            labels = batch.pop("labels")
            if self.model_name == "lora_llama2_7b":
                labels[labels == 29871] = self.loss_fn.ignore_index
            elif "mistral_7b" in self.model_name:
                labels[labels == 28705] = self.loss_fn.ignore_index

            ignore_mask = labels == self.loss_fn.ignore_index

            total += labels.shape[0]
            with torch.no_grad():
                logits = model(**batch)
            preds = logits.argmax(dim=-1)
            answer_logits = logits[~ignore_mask].reshape(
                labels.shape[0], -1, logits.shape[-1]
            )[:, self.shift]
            preds = preds[~ignore_mask].reshape(labels.shape[0], -1)[:, self.shift]
            labels = labels[~ignore_mask].reshape(labels.shape[0], -1)[:, self.shift]
            ce_loss.append(
                torch.nn.functional.cross_entropy(answer_logits, labels).cpu().item()
            )
            correct += sum(preds == labels).cpu().item()

        accuracy = correct / total
        perplexity = torch.exp(torch.tensor(ce_loss).mean()).cpu().item()

        model.train()
        model.skip_output_layer = original_skip_output_layer

        nll = torch.tensor(ce_loss).mean().item()

        self.metric_logger.log_dict(
            {
                f"{split}_accuracy": accuracy,
                f"{split}_perplexity": perplexity,
                f"{split}_nll": nll,
            },
            step=step,
        )

        return EvaluationResult(
            accuracy=accuracy, perplexity=perplexity, nll=nll, split=split, step=step
        )
