from omegaconf import DictConfig
from mashup_learning.lora_finetune_single_device import LoRAFinetuneRecipeSingleDevice
from collections import defaultdict
import torch


class Average(LoRAFinetuneRecipeSingleDevice):
    """
    Simple averaging of multiple adapters.
    Requires: adapter_finals (list of adapter paths to average)
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        if not self.adapter_finals:
            raise ValueError(
                "Average merging requires 'adapter_finals' to be specified"
            )

    def setup(self):
        super().setup()
        self._install_adapter(self._average_adapters())

    def _average_adapters(self) -> dict[str, torch.Tensor]:
        """Average all adapters specified in adapter_finals."""
        mixed_sd = defaultdict(list)

        for path in self.adapter_finals:
            adapter_sd = self._clean_names(torch.load(path))
            for k, v in adapter_sd.items():
                mixed_sd[k].append(v)

        averaged_sd = {}
        for k, v_list in mixed_sd.items():
            averaged_sd[k] = torch.mean(torch.stack(v_list), dim=0)

        return averaged_sd
