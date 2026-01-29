import torch
from omegaconf import DictConfig
from mashup_learning.lora_finetune_single_device import LoRAFinetuneRecipeSingleDevice
from mashup_learning.evaluate import EvaluationResult
from tqdm import tqdm
from torchtune import utils


class RegGram(LoRAFinetuneRecipeSingleDevice):
    """
    Compute Gram matrices for an adapter.
    Requires: base_adapter (single adapter path to compute grams on)
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        if not self.base_adapter:
            raise ValueError("RegGram requires 'base_adapter' to be specified")

        self._logger.info(f"🧶 Computing grams for adapter: {self.base_adapter}")

    def setup(self):
        super().setup()
        adapter = torch.load(self.base_adapter)
        adapter = self._clean_names(adapter)
        self._install_adapter(adapter)
        self.hooks = self.add_hooks()

        self.grams = {}
        self.xn = {}

    def add_hooks(self):
        hooks = {}
        for name, module in self._model.named_modules():
            if "lora" in name and name not in hooks:
                hooks[name] = module.register_forward_pre_hook(self.get_gram(name))
        return hooks

    def get_gram(self, name):
        def hook(module, input) -> None:
            x = input[0].detach()  # $[b,t,h]
            x = x.view(-1, x.size(-1))

            # Compute gram matrix with explicit cleanup
            x_t = x.transpose(0, 1)
            xtx = torch.matmul(x_t, x)  # [h,h]
            batch_size = x.size(0)

            # Clear intermediate tensors
            del x, x_t

            if name not in self.grams:
                self.grams[name] = (
                    xtx / batch_size
                ).cpu()  # Move to CPU to save GPU memory
                self.xn[name] = batch_size
            else:
                # Use in-place operations where possible
                current_gram = self.grams[name].to(xtx.device)
                total_samples = self.xn[name] + batch_size

                # Update gram matrix
                updated_gram = (current_gram * self.xn[name] + xtx) / total_samples
                self.grams[name] = updated_gram.cpu()  # Move back to CPU
                self.xn[name] = total_samples

                # Clean up intermediate tensors
                del current_gram, updated_gram

            # Clean up xtx
            del xtx

        return hook

    def evaluate(
        self, split: str = "train", step: int = 0, max_batches: int | None = None
    ):
        """Fake evaluate function and compute gram matrices for the adapter."""
        self._logger.info("Calculating grams")
        total = max_batches if max_batches is not None else len(self._dataloader)
        pbar = tqdm(desc="Calculating grams", total=total)
        num_steps = 0
        self._model.eval()

        for idx, batch in enumerate(self._dataloader):
            num_steps += 1
            utils.batch_to_device(batch, self._device)
            batch.pop("labels")
            with torch.no_grad():
                outputs = self._model(**batch)

            # Explicitly delete outputs and clear cache
            del outputs
            torch.cuda.empty_cache() if torch.cuda.is_available() else None

            pbar.update(1)
        pbar.close()

        # Final cleanup after gram calculation
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        self.save_grams()

        return EvaluationResult(0, 0, 0, 0, 0)

    def save_grams(self):
        torch.save(self.grams, self._output_dir + "/grams.pt")

    def cleanup(self):
        # Remove forward hooks to prevent memory leaks
        for hook in self.hooks.values():
            hook.remove()
        self.hooks.clear()

        # Clear gram matrices and counters
        self.grams.clear()
        self.xn.clear()

        # Call parent cleanup
        super().cleanup()
