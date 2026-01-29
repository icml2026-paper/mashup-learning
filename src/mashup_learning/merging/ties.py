import torch
from omegaconf import DictConfig
from mashup_learning.lora_finetune_single_device import LoRAFinetuneRecipeSingleDevice


class TiesMerging(LoRAFinetuneRecipeSingleDevice):
    """
    TIES-Merging: Resolving interference when merging models.
    Requires: adapter_finals (list of final adapter paths)
             adapter_inits (list of initial adapter paths)
    """

    def __init__(self, cfg: DictConfig):
        self.k = cfg.get("ties.k", 0.3)
        self.lambda_val = cfg.get("ties.lambda_val", 1)
        super().__init__(cfg)

        if not self.adapter_finals or not self.adapter_inits:
            raise ValueError(
                "TiesMerging requires both 'adapter_finals' and 'adapter_inits' to be specified"
            )

        if len(self.adapter_finals) != len(self.adapter_inits):
            raise ValueError(
                f"adapter_finals ({len(self.adapter_finals)}) and adapter_inits ({len(self.adapter_inits)}) must have the same length"
            )

    def setup(self):
        super().setup()

        # Load final and initial adapters
        self.adapters = [self.load_adapter(p) for p in self.adapter_finals]
        self.init_adapters = [self.load_adapter(p) for p in self.adapter_inits]

        # Merge and install
        merged = self.merge(self.k, self.lambda_val)
        self._install_adapter(self.adapter_to_device(merged, torch.device("cuda")))

    def adapter_to_device(self, adapter: dict[str, torch.Tensor], device: torch.device):
        for name, param in adapter.items():
            adapter[name] = param.to(device)
        return adapter

    def load_adapter(self, path: str) -> dict:
        """Load and clean adapter"""
        adapter = self._clean_names(torch.load(path))
        adapter = self.adapter_to_device(adapter, torch.device("cpu"))
        return {k: v.requires_grad_(False) for k, v in adapter.items()}

    def merge(self, k: float, lambda_val: float) -> dict:
        self._logger.info("👀 Merging", len(self.adapters), "adapters")

        with torch.no_grad():
            # Create task vectors: τ_t = θ_t - θ_init
            task_vectors = [
                {key: adapter[key] - init_adapter[key] for key in adapter}
                for adapter, init_adapter in zip(self.adapters, self.init_adapters)
            ]

            # Step 1: Trim - keep top-k%, zero rest
            trimmed_vectors = [self._trim(tv, k) for tv in task_vectors]

            # Step 2 & 3: Elect signs and disjoint merge
            merged_task_vector = self._disjoint_merge(trimmed_vectors)

            # Final: θ_m = θ_init + λ * τ_m
            mean_init_adapter = self.get_mean_adapter(self.init_adapters)
            merged_adapter = {
                key: mean_init_adapter[key] + lambda_val * merged_task_vector[key]
                for key in mean_init_adapter
            }

        self._logger.info("🔮 Merged adapter stats:")
        self.look_at_adapter(merged_adapter)
        return merged_adapter

    def get_mean_adapter(self, adapters: list) -> dict:
        return {
            key: torch.mean(
                torch.stack([adapter[key] for adapter in adapters], dim=0), dim=0
            )
            for key in adapters[0].keys()
        }

    def _trim(self, task_vector: dict, k: float) -> dict:
        """Keep top-k parameters by magnitude, zero rest"""
        trimmed = {}
        for key, param in task_vector.items():
            abs_param = param.abs()
            num_keep = max(1, int(abs_param.numel() * k))
            threshold = (
                abs_param.flatten().kthvalue(abs_param.numel() - num_keep + 1).values
            )
            trimmed[key] = param * (abs_param >= threshold)
        return trimmed

    def _disjoint_merge(self, task_vectors: list) -> dict:
        """Elect signs and merge parameters that agree"""
        merged = {}
        keys = task_vectors[0].keys()

        for key in keys:
            # Stack all task vectors for this key: [n_tasks, ...]
            stacked = torch.stack([tv[key] for tv in task_vectors], dim=0)

            # Elect final signs: sgn(Σ τ̂_t)
            final_sign = torch.sign(stacked.sum(dim=0))

            # Mask where each task agrees with final sign
            signs = torch.sign(stacked)
            agreement_mask = signs == final_sign.unsqueeze(0)

            # Average only agreeing parameters
            sum_agreeing = (stacked * agreement_mask).sum(dim=0)
            count_agreeing = agreement_mask.sum(dim=0).clamp(min=1).float()

            merged[key] = sum_agreeing / count_agreeing

        return merged

    def look_at_adapter(self, adapter: dict) -> None:
        norms = [v.norm().item() for v in adapter.values()]
        self._logger.info(
            f"  Mean: {sum(norms) / len(norms):.4f}, Range: [{min(norms):.4f}, {max(norms):.4f}]"
        )
