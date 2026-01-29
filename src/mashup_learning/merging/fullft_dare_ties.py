import torch
from omegaconf import DictConfig
from mashup_learning.full_finetune_single_device import FullFinetuneRecipeSingleDevice
from omegaconf import OmegaConf


class FullFTDareTies(FullFinetuneRecipeSingleDevice):
    def __init__(self, cfg: DictConfig):
        self.checkpoints_epoch = OmegaConf.select(
            cfg, "ties.checkpoints_epoch", default=2
        )
        self.k = OmegaConf.select(cfg, "ties.k", default=0.3)
        self.lambda_val = OmegaConf.select(cfg, "ties.lambda_val", default=1)
        self.drop_rate = OmegaConf.select(cfg, "dare.drop_rate", default=0.7)

        self.rescale_factor = 1 / (1 - self.drop_rate)
        super().__init__(cfg)

        self.checkpoint_paths = cfg.checkpoint_paths
        self.init_checkpoints_path = cfg.init_checkpoint_paths

        self._logger.info(f"🔍 Drop rate: {self.drop_rate}")
        self._logger.info(f"🔍 K: {self.k}")
        self._logger.info(f"🔍 Lambda val: {self.lambda_val}")

    def setup(self):
        self.checkpoints = [
            torch.load(p, map_location="cpu") for p in self.checkpoint_paths
        ]
        self.init_checkpoints = [
            torch.load(p, map_location="cpu") for p in self.init_checkpoints_path
        ]
        self.inits_are_same = self._inits_are_same()

        self.merged_weights = self.merge()

        super().setup()

        self._logger.info("🔍 Loading merged weights into model...")
        self._model.load_state_dict(self.merged_weights)

    def _inits_are_same(self) -> bool:
        ref = self.init_checkpoints[0]
        for init_ckpt in self.init_checkpoints[1:]:
            for key in ref.keys():
                if not torch.allclose(ref[key], init_ckpt[key]):
                    return False
        return True

    def merge(self):
        self._logger.info("🔍 Merging checkpoints (memory-efficient mode)...")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._logger.info(
            f"🔍 Using device: {device} for merge operations (per-parameter)"
        )

        merged_adapter = {}
        keys = list(self.checkpoints[0].keys())

        with torch.no_grad():
            for key in keys:
                task_vectors = [
                    adapter[key].to(device) - init_adapter[key].to(device)
                    for adapter, init_adapter in zip(
                        self.checkpoints, self.init_checkpoints
                    )
                ]
                rescaled_task_vectors = [self._drop_rescale(tv) for tv in task_vectors]

                trimmed_vectors = [self._trim(tv) for tv in rescaled_task_vectors]

                merged_task_vector = self._disjoint_merge(trimmed_vectors)
                if self.inits_are_same:
                    init_adapter = self.init_checkpoints[0][key].to(device)
                else:
                    init_adapter = self._mean_weights(
                        [ckpt[key].to(device) for ckpt in self.init_checkpoints]
                    )

                merged_adapter[key] = (
                    init_adapter + self.lambda_val * merged_task_vector
                ).cpu()

        return merged_adapter

    def _mean_weights(self, weights: list[torch.Tensor]) -> torch.Tensor:
        return torch.mean(torch.stack(weights, dim=0), dim=0)

    def _drop_rescale(self, weights: torch.Tensor) -> torch.Tensor:
        mask = torch.rand_like(weights) > self.drop_rate
        weights = weights * mask * self.rescale_factor
        return weights

    def _trim(self, weights: torch.Tensor) -> torch.Tensor:
        abs_weights = weights.abs()
        num_keep = max(1, int(abs_weights.numel() * self.k))
        threshold = (
            abs_weights.flatten().kthvalue(abs_weights.numel() - num_keep + 1).values
        )
        weights = weights * (abs_weights >= threshold)
        return weights

    def _disjoint_merge(self, task_vectors: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(task_vectors, dim=0)
        final_sign = torch.sign(stacked.sum(dim=0))
        signs = torch.sign(stacked)
        agreement_mask = signs == final_sign.unsqueeze(0)
        sum_agreeing = (stacked * agreement_mask).sum(dim=0)
        count_agreeing = agreement_mask.sum(dim=0).clamp(min=1).float()
        merged = sum_agreeing / count_agreeing
        return merged
