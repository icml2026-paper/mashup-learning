from safetensors import safe_open
import torch
import re
import typer
from pathlib import Path
from torchtune.utils import get_logger

logger = get_logger("INFO")

_FROM_HF = {
    "base_model.model.model.layers.{}.self_attn.q_proj.lora_A.weight": "layers.{}.attn.q_proj.lora_a.weight",
    "base_model.model.model.layers.{}.self_attn.k_proj.lora_A.weight": "layers.{}.attn.k_proj.lora_a.weight",
    "base_model.model.model.layers.{}.self_attn.v_proj.lora_A.weight": "layers.{}.attn.v_proj.lora_a.weight",
    "base_model.model.model.layers.{}.self_attn.o_proj.lora_A.weight": "layers.{}.attn.output_proj.lora_a.weight",
    "base_model.model.model.layers.{}.self_attn.q_proj.lora_B.weight": "layers.{}.attn.q_proj.lora_b.weight",
    "base_model.model.model.layers.{}.self_attn.k_proj.lora_B.weight": "layers.{}.attn.k_proj.lora_b.weight",
    "base_model.model.model.layers.{}.self_attn.v_proj.lora_B.weight": "layers.{}.attn.v_proj.lora_b.weight",
    "base_model.model.model.layers.{}.self_attn.o_proj.lora_B.weight": "layers.{}.attn.output_proj.lora_b.weight",
    "base_model.model.model.layers.{}.mlp.gate_proj.lora_A.weight": "layers.{}.mlp.w1.lora_a.weight",
    "base_model.model.model.layers.{}.mlp.up_proj.lora_A.weight": "layers.{}.mlp.w3.lora_a.weight",
    "base_model.model.model.layers.{}.mlp.down_proj.lora_A.weight": "layers.{}.mlp.w2.lora_a.weight",
    "base_model.model.model.layers.{}.mlp.gate_proj.lora_B.weight": "layers.{}.mlp.w1.lora_b.weight",
    "base_model.model.model.layers.{}.mlp.up_proj.lora_B.weight": "layers.{}.mlp.w3.lora_b.weight",
    "base_model.model.model.layers.{}.mlp.down_proj.lora_B.weight": "layers.{}.mlp.w2.lora_b.weight",
    "lm_head.lora_A.weight": "output.lora_a.weight",
    "lm_head.lora_B.weight": "output.lora_b.weight",
}


def get_mapped_key(key: str, mapping_dict: dict[str, str]) -> str:
    try:
        # Checks if there is a layer # in the key
        if any(k.isdigit() for k in key.split(".")):
            # Replace layer number with "{}" to create key for lookup
            abstract_key = re.sub(r"(\.\d+)", ".{}", key)
            layer_num = re.search(r"\d+", key).group(0)
            new_key = mapping_dict[abstract_key]
            new_key = new_key.format(layer_num)
        else:
            new_key = mapping_dict[key]
    except KeyError as e:
        raise Exception(
            f'Error converting the state dict. Found unexpected key: "{key}". '
            "Please make sure you're loading a checkpoint with the right format. "
        ) from e

    return new_key


def hf_to_tune_adapters(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted_state_dict = {}
    for key, value in state_dict.items():
        new_key = get_mapped_key(key, _FROM_HF)
        converted_state_dict[new_key] = value
    return converted_state_dict


def convert(input_safetensors_filepath: Path, output_pt_filepath: Path):
    if not output_pt_filepath.parent.exists():
        output_pt_filepath.parent.mkdir(parents=True)

    with safe_open(input_safetensors_filepath, framework="pt") as input_fd:
        tensors = {k: input_fd.get_tensor(k) for k in input_fd.keys()}
        tensors = hf_to_tune_adapters(tensors)
        torch.save(tensors, output_pt_filepath)


def find_safetensors_files(root_path: Path) -> list[Path]:
    """
    Recursively search for all .safetensors files in the given directory.

    Args:
        root_path: Root directory to search in

    Returns:
        List of paths to .safetensors files
    """
    safetensors_files = []
    for filepath in root_path.rglob("*.safetensors"):
        safetensors_files.append(filepath)
    return safetensors_files


app = typer.Typer()


@app.command()
def main(
    input_dir: Path = typer.Argument(
        ...,
        help="Input folder to search for .safetensors adapter files",
        exists=True,
        file_okay=False,
        dir_okay=True,
        resolve_path=True,
    ),
):
    logger.info(f"Searching for .safetensors files in: {input_dir}")

    safetensors_files = find_safetensors_files(input_dir)

    if not safetensors_files:
        logger.error("No .safetensors files found!")
        raise typer.Exit(code=1)

    logger.info(f"Found {len(safetensors_files)} .safetensors file(s):")
    for file in safetensors_files:
        logger.info(f"  - {file}")

    logger.info("Converting files...")
    converted_count = 0
    failed_count = 0

    for input_file in safetensors_files:
        output_file = input_file.with_suffix(".pt")
        try:
            logger.info(f"Converting: {input_file.name} -> {output_file.name}")
            convert(input_file, output_file)
            converted_count += 1
            logger.info("Successfully converted!")
        except Exception:
            failed_count += 1
            logger.exception(f"Failed: to convert {input_file.name}")

    logger.info(f"Successfully converted: {converted_count}")
    if failed_count > 0:
        logger.error(f"Failed: {failed_count}")


if __name__ == "__main__":
    app()
