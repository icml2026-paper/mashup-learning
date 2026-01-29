from pathlib import Path
from typing import List
from torchtune.utils import get_logger

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

logger = get_logger("INFO")


PREFIX = "Mistral-7B-Instruct-v0.2-4b-r16"
ORGANIZATION = "Lots-of-LoRAs"
OUTPUT_DIR = "./adapters/lots-of-loras"
HF_TOKEN = None


def list_repos_with_prefix(organization: str, prefix: str, api: HfApi) -> List[str]:
    """
    List all repositories in an organization that contain the given prefix in their repo_id.

    Args:
        organization: The HF organization name (e.g., "Lots-of-LoRAs")
        prefix: The prefix to filter repo_ids by
        api: HfApi instance

    Returns:
        List of matching repository IDs
    """
    logger.info(f"Fetching repositories from {organization}...")

    models = api.list_models(author=organization, full=True)

    matching_repos = []
    for model in models:
        repo_id = model.id
        repo_name = repo_id.split("/")[-1]
        if prefix in repo_name:
            matching_repos.append(repo_id)
            logger.info(f"  Found: {repo_id}")

    logger.info(f"Found {len(matching_repos)} repositories matching prefix '{prefix}'")
    return matching_repos


def download_adapter_checkpoint(
    repo_id: str,
    local_dir: str,
    api: HfApi,
) -> bool:
    """
    Download an adapter checkpoint from a Hugging Face repository.

    Args:
        repo_id: The repository ID (e.g., "Lots-of-LoRAs/my-adapter")
        local_dir: Local directory to save the checkpoint
        api: HfApi instance

    Returns:
        True if successful, False otherwise
    """
    allow_patterns = [
        "*.safetensors",
        "*.json",
        "*.txt",
        "*.md",
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapter_model.bin",
        "README.md",
    ]

    ignore_patterns = [
        ".git*",
        "*.ckpt",
        "*.pt",
    ]

    logger.info(f"Downloading {repo_id}...")
    logger.info(f"  Destination: {local_dir}")

    try:
        snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            local_dir_use_symlinks=False,
        )
        logger.info(f"  ✓ Successfully downloaded {repo_id}")
        return True

    except HfHubHTTPError:
        logger.exception(f"  ✗ Error downloading {repo_id}")
        return False
    except Exception:
        logger.exception(f"  ✗ Unexpected error downloading {repo_id}")
        return False


def main():
    api = HfApi(token=HF_TOKEN)

    matching_repos = list_repos_with_prefix(
        organization=ORGANIZATION, prefix=PREFIX, api=api
    )

    if not matching_repos:
        logger.warning(
            f"No repositories found with prefix '{PREFIX}' in organization '{ORGANIZATION}'"
        )
        return

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Output directory: {output_dir.absolute()}")

    logger.info(f"Starting download of {len(matching_repos)} repositories...")

    success_count = 0
    failed_repos = []

    for i, repo_id in enumerate(matching_repos, 1):
        logger.info(f"[{i}/{len(matching_repos)}] Processing {repo_id}")

        repo_name = repo_id.split("/")[-1]
        local_dir = output_dir / repo_name

        success = download_adapter_checkpoint(
            repo_id=repo_id,
            local_dir=str(local_dir),
            api=api,
        )

        if success:
            success_count += 1
        else:
            failed_repos.append(repo_id)

    logger.info(f"Total repositories: {len(matching_repos)}")
    logger.info(f"Successfully downloaded: {success_count}")
    logger.info(f"Failed: {len(failed_repos)}")

    if failed_repos:
        for repo_id in failed_repos:
            logger.warning(f"Failed repositories:  - {repo_id}")

    logger.info(f"Checkpoints saved to: {output_dir.absolute()}")


if __name__ == "__main__":
    main()
