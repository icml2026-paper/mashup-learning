import torch
from omegaconf import DictConfig
from mashup_learning.merging.ties import TiesMerging


class DareTies(TiesMerging):
    """
    DARE-TIES: Drop And REscale TIES merging.
    Inherits adapter_finals and adapter_inits from TiesMerging.
    """

    def __init__(self, cfg: DictConfig):
        self.drop_rate = cfg.get("dare.drop_rate", 0.7)
        self.rescale_factor = 1 / (1 - self.drop_rate)
        super().__init__(cfg)
        self._logger.info(f"👀 DareTies initialized with drop_rate={self.drop_rate}")

    def setup(self):
        super().setup()

    def drop_rescale(self, task_vectors: list) -> list:
        task_vectors_ = []
        for tv in task_vectors:
            tv_ = {}
            for key, value in tv.items():
                mask = torch.rand_like(value, dtype=value.dtype) > self.drop_rate
                tv_[key] = value * mask * self.rescale_factor
            task_vectors_.append(tv_)
        return task_vectors_

    def merge(self, k: float, lambda_val: float) -> dict:
        self._logger.info("⏰ Dare Merging", len(self.adapters), "adapters")

        with torch.no_grad():
            # Create task vectors: τ_t = θ_t - θ_init
            task_vectors = [
                {key: adapter[key] - init_adapter[key] for key in adapter}
                for adapter, init_adapter in zip(self.adapters, self.init_adapters)
            ]

            # Dare drop
            task_vectors = self.drop_rescale(task_vectors)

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
