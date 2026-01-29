from safetensors.torch import save_file
import torch
import re
import typer
from pathlib import Path
import json
from torchtune.utils import get_logger

logger = get_logger("INFO")

_TO_HF = {
    "layers.{}.attn.q_proj.lora_a.weight": "base_model.model.model.layers.{}.self_attn.q_proj.lora_A.weight",
    "layers.{}.attn.k_proj.lora_a.weight": "base_model.model.model.layers.{}.self_attn.k_proj.lora_A.weight",
    "layers.{}.attn.v_proj.lora_a.weight": "base_model.model.model.layers.{}.self_attn.v_proj.lora_A.weight",
    "layers.{}.attn.output_proj.lora_a.weight": "base_model.model.model.layers.{}.self_attn.o_proj.lora_A.weight",
    "layers.{}.attn.q_proj.lora_b.weight": "base_model.model.model.layers.{}.self_attn.q_proj.lora_B.weight",
    "layers.{}.attn.k_proj.lora_b.weight": "base_model.model.model.layers.{}.self_attn.k_proj.lora_B.weight",
    "layers.{}.attn.v_proj.lora_b.weight": "base_model.model.model.layers.{}.self_attn.v_proj.lora_B.weight",
    "layers.{}.attn.output_proj.lora_b.weight": "base_model.model.model.layers.{}.self_attn.o_proj.lora_B.weight",
    "layers.{}.mlp.w1.lora_a.weight": "base_model.model.model.layers.{}.mlp.gate_proj.lora_A.weight",
    "layers.{}.mlp.w3.lora_a.weight": "base_model.model.model.layers.{}.mlp.up_proj.lora_A.weight",
    "layers.{}.mlp.w2.lora_a.weight": "base_model.model.model.layers.{}.mlp.down_proj.lora_A.weight",
    "layers.{}.mlp.w1.lora_b.weight": "base_model.model.model.layers.{}.mlp.gate_proj.lora_B.weight",
    "layers.{}.mlp.w3.lora_b.weight": "base_model.model.model.layers.{}.mlp.up_proj.lora_B.weight",
    "layers.{}.mlp.w2.lora_b.weight": "base_model.model.model.layers.{}.mlp.down_proj.lora_B.weight",
    "output.lora_a.weight": "lm_head.lora_A.weight",
    "output.lora_b.weight": "lm_head.lora_B.weight",
}


def get_mapped_key(key: str, mapping_dict: dict[str, str]) -> str:
    try:
        if any(k.isdigit() for k in key.split(".")):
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


def tune_to_hf_adapters(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    converted_state_dict = {}
    for key, value in state_dict.items():
        new_key = get_mapped_key(key, _TO_HF)
        converted_state_dict[new_key] = value
    return converted_state_dict


def create_adapter_config(
    base_model: str,
    target_modules: list[str],
    rank: int,
    alpha: int,
    lora_dropout: float = 0.05,
) -> dict:
    """
    Create adapter_config.json for PEFT LoRA adapter.

    Args:
        base_model: Base model name or path (e.g., "mistralai/Mistral-7B-Instruct-v0.2")
        target_modules: List of target modules (e.g., ["q_proj", "k_proj", "v_proj"])
        rank: LoRA rank (r)
        alpha: LoRA alpha
        lora_dropout: LoRA dropout rate

    Returns:
        Dictionary containing adapter configuration
    """
    return {
        "alpha_pattern": {},
        "auto_mapping": None,
        "base_model_name_or_path": base_model,
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "init_lora_weights": True,
        "layer_replication": None,
        "layers_pattern": None,
        "layers_to_transform": None,
        "loftq_config": {},
        "lora_alpha": alpha,
        "lora_dropout": lora_dropout,
        "megatron_config": None,
        "megatron_core": "megatron.core",
        "modules_to_save": None,
        "peft_type": "LORA",
        "r": rank,
        "rank_pattern": {},
        "revision": None,
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
        "use_dora": False,
        "use_rslora": False,
    }


def convert(
    input_pt_filepath: Path,
    output_dir: Path,
    base_model: str,
    target_modules: list[str],
    rank: int,
    alpha: int,
    lora_dropout: float = 0.05,
):
    """
    Convert a .pt checkpoint to a PEFT-compatible safetensors adapter.

    Args:
        input_pt_filepath: Path to input .pt file
        output_dir: Directory where adapter will be saved
        base_model: Base model name or path
        target_modules: List of target modules
        rank: LoRA rank
        alpha: LoRA alpha
        lora_dropout: LoRA dropout rate
    """
    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    logger.info(f"Loading checkpoint from {input_pt_filepath}")
    state_dict = torch.load(input_pt_filepath, map_location="cpu")

    logger.info("Converting to HuggingFace PEFT format")
    converted_state_dict = tune_to_hf_adapters(state_dict)

    output_safetensors_path = output_dir / "adapter_model.safetensors"
    logger.info(f"Saving safetensors to {output_safetensors_path}")
    save_file(converted_state_dict, output_safetensors_path)

    adapter_config = create_adapter_config(
        base_model=base_model,
        target_modules=target_modules,
        rank=rank,
        alpha=alpha,
        lora_dropout=lora_dropout,
    )

    config_path = output_dir / "adapter_config.json"
    logger.info(f"Saving adapter config to {config_path}")
    with open(config_path, "w") as f:
        json.dump(adapter_config, f, indent=2)

    logger.info("Conversion complete!")


app = typer.Typer()


@app.command()
def main(
    input_pt_file: Path = typer.Argument(
        ...,
        help="Path to input .pt checkpoint file",
        exists=True,
        file_okay=True,
        dir_okay=False,
        resolve_path=True,
    ),
    output_dir: Path = typer.Argument(
        ...,
        help="Output directory for PEFT adapter (will contain adapter_model.safetensors and adapter_config.json)",
        resolve_path=True,
    ),
    base_model: str = typer.Option(
        ...,
        "--base-model",
        "-b",
        help="Base model name or path (e.g., 'mistralai/Mistral-7B-Instruct-v0.2')",
    ),
    target_modules: str = typer.Option(
        "v_proj,w1,w2,w3",
        "--target-modules",
        "-t",
        help="Comma-separated list of target modules (e.g., 'v_proj,w1,w2,w3')",
    ),
    rank: int = typer.Option(
        8,
        "--rank",
        "-r",
        help="LoRA rank (r)",
    ),
    alpha: int = typer.Option(
        16,
        "--alpha",
        "-a",
        help="LoRA alpha",
    ),
    lora_dropout: float = typer.Option(
        0.0,
        "--lora-dropout",
        "-d",
        help="LoRA dropout rate",
    ),
):
    logger.info(f"Input file: {input_pt_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Base model: {base_model}")

    target_modules_list = [m.strip() for m in target_modules.split(",")]
    logger.info(f"Target modules: {target_modules_list}")
    logger.info(f"Rank: {rank}, Alpha: {alpha}, Dropout: {lora_dropout}")

    try:
        convert(
            input_pt_filepath=input_pt_file,
            output_dir=output_dir,
            base_model=base_model,
            target_modules=target_modules_list,
            rank=rank,
            alpha=alpha,
            lora_dropout=lora_dropout,
        )
    except Exception:
        logger.exception(f"Failed to convert {input_pt_file.name}")
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
