from mashup_learning.lora_finetune_single_device import LoRAFinetuneRecipeSingleDevice
from omegaconf import DictConfig
import torch
from collections import defaultdict


class FisherMerging(LoRAFinetuneRecipeSingleDevice):
    """
    Fisher-weighted merging of multiple adapters.
    Requires: adapter_finals (list of adapter paths)
             fisher_info_paths (list of fisher_information.pt paths, corresponding to adapters)
    """

    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

        # Get fisher info paths - either from explicit config or matching adapter_finals
        self.fisher_info_paths = self._cfg.get("fisher_info_paths", None)

        if not self.adapter_finals:
            raise ValueError("FisherMerging requires 'adapter_finals' to be specified")

        # If fisher_info_paths not provided, infer from adapter_finals
        if not self.fisher_info_paths:
            raise ValueError(
                "FisherMerging requires 'fisher_info_paths' to be specified"
            )

        if len(self.adapter_finals) != len(self.fisher_info_paths):
            raise ValueError(
                f"adapter_finals ({len(self.adapter_finals)}) and "
                f"fisher_info_paths ({len(self.fisher_info_paths)}) must have the same length"
            )

        self._logger.info(
            f"🧶 FisherMerging initialized with {len(self.adapter_finals)} adapters"
        )

    def setup(self):
        super().setup()
        self.adapters, self.information = self.collect_adapters()
        self._install_adapter(
            self.adapter_to_device(self.merge_adapters(), torch.device("cuda"))
        )
        del self.adapters, self.information

    def collect_adapters(self):
        """Load adapters and fisher information from explicit paths."""
        adapters = []
        information = []

        for adapter_path, fisher_path in zip(
            self.adapter_finals, self.fisher_info_paths
        ):
            # Skip if adapter is from the same dataset we're training on (if applicable)
            if (
                self._cfg.get("dataset", {}).get("source")
                and self._cfg.dataset.source in adapter_path
            ):
                print(f"⏭️  Skipping {adapter_path} (same as target dataset)")
                continue

            self._logger.info(f"📦 Loading adapter: {adapter_path}")
            adapter = self._preprocess(torch.load(adapter_path))
            adapters.append(adapter)

            self._logger.info(f"📊 Loading Fisher info: {fisher_path}")
            fisher_info = self._preprocess(torch.load(fisher_path))
            information.append(fisher_info)

        if not adapters:
            raise ValueError("No adapters loaded after filtering")

        return adapters, information

    def _preprocess(self, adapter: dict[str, torch.Tensor]):
        return self.adapter_to_device(self.clean_names(adapter), torch.device("cpu"))

    def adapter_to_device(self, adapter: dict[str, torch.Tensor], device: torch.device):
        for name, param in adapter.items():
            adapter[name] = param.to(device)
        return adapter

    def clean_names(self, adapter: dict[str, torch.Tensor]):
        adapter_ = {}
        for name in adapter.keys():
            name_ = name.replace("_checkpoint_wrapped_module.", "")
            adapter_[name_] = adapter[name]
        return adapter_

    def merge_adapters(self):
        adapter_ = defaultdict(list)
        information_sum = defaultdict(list)
        for adapter, information in zip(self.adapters, self.information):
            for name in adapter.keys():
                # print("🍎 Name: ", name, "adapter", adapter[name].mean(), "information", information[name].mean())
                adapter_[name].append(adapter[name] * information[name])
                information_sum[name].append(information[name])

        for k, v in information_sum.items():
            information_sum[k] = torch.stack(v).sum(dim=0)
            # print("🪦 Information sum: ", k, information_sum[k].mean())

        for name in adapter_.keys():
            adapter_[name] = torch.stack(adapter_[name]).sum(dim=0)
            adapter_[name] /= information_sum[name]
            adapter_[name][torch.isnan(adapter_[name])] = 0
            # print("💋 Adapter: ", name, adapter_[name].mean())
        return adapter_

    def install_adapter(self, adapter: dict[str, torch.Tensor]):
        self._logger.info("Installing adapter")
        sd = self._model.state_dict()
        for k, v in adapter.items():
            sd[k] = v
        self._model.load_state_dict(sd)
