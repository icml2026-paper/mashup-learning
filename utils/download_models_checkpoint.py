import huggingface_hub
from pathlib import Path
from typing import NamedTuple


class ModelEntry(NamedTuple):
    repo_id: str
    revision: str
    local_name: str


_MODEL_LIST = [
    ModelEntry(
        repo_id="mistralai/Mistral-7B-Instruct-v0.1",
        revision="ec5deb64f2c6e6fa90c1abf74a91d5c93a9669ca",
        local_name="mistral-7b-instruct-v1",
    ),
    ModelEntry(
        repo_id="mistralai/Mistral-7B-Instruct-v0.2",
        revision="63a8b081895390a26e140280378bc85ec8bce07a",
        local_name="mistral-7b-instruct-v2",
    ),
    ModelEntry(
        repo_id="google/gemma-7b",
        revision="ff6768d9368919a1f025a54f9f5aa0ee591730bb",
        local_name="gemma-7b",
    ),
]


def download_models(local_dir=Path("./data")):
    if not local_dir.exists():
        local_dir.mkdir()

    hf_api = huggingface_hub.HfApi()
    for model in _MODEL_LIST:
        hf_api.snapshot_download(
            model.repo_id,
            revision=model.revision,
            local_dir=local_dir / model.local_name,
        )


if __name__ == "__main__":
    download_models()
