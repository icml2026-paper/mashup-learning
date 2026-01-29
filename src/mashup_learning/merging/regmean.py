import torch
from omegaconf import DictConfig
from collections import defaultdict
from mashup_learning.lora_finetune_single_device import LoRAFinetuneRecipeSingleDevice


class RegMean(LoRAFinetuneRecipeSingleDevice):
    """
    Regularized Mean merging using Gram matrices.
    Requires: adapter_finals (list of adapter paths)
             gram_paths (list of gram file paths, corresponding to adapters)
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        # Get gram paths - either from explicit config or matching adapter_finals
        self.gram_paths = self._cfg.get("gram_paths", None)

        if not self.adapter_finals:
            raise ValueError("RegMean requires 'adapter_finals' to be specified")

        # If gram_paths not provided, infer from adapter_finals
        if not self.gram_paths:
            raise ValueError("RegMean requires 'gram_paths' to be specified")
        # Assume grams.pt is in same directory as each adapter

        if len(self.adapter_finals) != len(self.gram_paths):
            raise ValueError(
                f"adapter_finals ({len(self.adapter_finals)}) and gram_paths ({len(self.gram_paths)}) must have the same length"
            )

        self._logger.info(
            f"🧶 RegMean initialized with {len(self.adapter_finals)} adapters and grams"
        )

    def setup(self):
        super().setup()

        self.adapters, self.grams = self.collect_adapters()
        self._install_adapter(self.merge())
        del self.adapters, self.grams

    def collect_adapters(self):
        """Load adapters and grams from explicit paths."""
        adapters = []
        grams = []
        for adapter_path, gram_path in zip(self.adapter_finals, self.gram_paths):
            adapter = self._clean_names(torch.load(adapter_path))
            adapters.append(self._preprocess(adapter))

            gram = torch.load(gram_path)
            # Clean names if it's a dict, otherwise use as-is
            if isinstance(gram, dict):
                gram = self._clean_names(gram)
            grams.append(self._preprocess(gram))
        return adapters, grams

    def _preprocess(self, adapter: dict):
        return self.adapter_to_device(
            self._clear_grads(self._clean_names(adapter)), torch.device("cpu")
        )

    def adapter_to_device(self, adapter: dict, device: torch.device):
        for name, param in adapter.items():
            adapter[name] = param.to(device)
        return adapter

    def _clear_grads(self, adapter: dict):
        for key in adapter.keys():
            if hasattr(adapter[key], "grad"):
                adapter[key].grad = None
        return adapter

    def _reduce_non_diag(self, cov_mat: torch.Tensor, a: float) -> torch.Tensor:
        diag_weight = (
            torch.diag(torch.ones(cov_mat.size(0)) - a)
            .to(cov_mat.device)
            .to(cov_mat.dtype)
        )
        non_diag_weight = torch.zeros_like(diag_weight).fill_(a).to(cov_mat.dtype)
        weight = diag_weight + non_diag_weight
        return cov_mat * weight

    def merge(self):
        self._logger.info("👀 Looking at adapters before merging")
        for a in self.adapters:
            self.look_at_adapter(a)

        adapter_ = {}

        with torch.no_grad():
            for key in self.grams[0].keys():
                if "lora_a" in key:
                    continue
                grams = [gram[key].to(torch.device("cuda")) for gram in self.grams]
                key_ = key + ".weight"
                adapters = [
                    adapter[key_].to(torch.device("cuda")) for adapter in self.adapters
                ]
                sum_gram = torch.stack(grams, 0).sum(0)
                sum_gram_inv = torch.inverse(sum_gram.float()).to(sum_gram.dtype)
                sum_gram_m_ws = torch.stack(
                    [
                        torch.matmul(gram, adapter.transpose(0, 1))
                        for adapter, gram in zip(adapters, grams)
                    ],
                    0,
                ).sum(0)
                wt = torch.matmul(sum_gram_inv, sum_gram_m_ws)
                w = wt.transpose(0, 1)
                adapter_[key_] = w

        lora_a = defaultdict(list)
        for adapter in self.adapters:
            for key in adapter.keys():
                if "lora_a" in key:
                    lora_a[key].append(adapter[key].to(torch.device("cuda")))

        for k, v in lora_a.items():
            lora_a[k] = torch.stack(v, 0).mean(0)

        for key in lora_a.keys():
            adapter_[key] = lora_a[key]

        return adapter_

    def look_at_adapter(self, adapter) -> None:
        params_norm = [v.norm().item() for k, v in adapter.items()]
        self._logger.info(torch.tensor(params_norm).mean().item(), "🧿", params_norm)
