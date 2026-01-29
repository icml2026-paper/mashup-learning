import torch
from omegaconf import DictConfig
from mashup_learning.full_finetune_single_device import FullFinetuneRecipeSingleDevice
from omegaconf import OmegaConf


class FullFTAverage(FullFinetuneRecipeSingleDevice):
    def __init__(self, cfg: DictConfig):
        self.checkpoints_epoch = OmegaConf.select(
            cfg, "average.checkpoints_epoch", default=4
        )
        super().__init__(cfg)
        self.checkpoint_paths = cfg.checkpoint_paths

    def setup(self):
        super().setup()
        self.checkpoints = [
            torch.load(p, map_location="cpu") for p in self.checkpoint_paths
        ]

        average_weights = self._average_weights(self.checkpoints)

        self._logger.info("🔍 Loading average weights into model...")
        self._model.load_state_dict(average_weights)

    def _average_weights(self, checkpoints: list) -> dict:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        average_weights = {}
        for key in checkpoints[0].keys():
            average_weights[key] = torch.mean(
                torch.stack([checkpoint[key].to(device) for checkpoint in checkpoints]),
                dim=0,
            )
        return average_weights
