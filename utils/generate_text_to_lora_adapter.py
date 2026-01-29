import subprocess
import re
import tempfile
from pathlib import Path
import os
import shutil

import typer
from torchtune.utils import get_logger

logger = get_logger("INFO")
app = typer.Typer()

env = os.environ.copy()
del env["VIRTUAL_ENV"]

tasks = [
    "ai2_arc/ARC-Easy",
    "openbookqa/main",
    "winogrande/winogrande_xl",
    "piqa/piqa",
    "math_qa/math_qa",
    "hellaswag/hellaswag",
    # "social_i_qa/social_i_qa",
    # "commonsense_qa/commonsense_qa"
]

tasks2prompts = {
    "ai2_arc/ARC-Easy": [
        "Your job is to discern which information best answers a posed question, focusing on practical examples and scientific principles. This requires a strong grasp of underlying concepts in ecology or physics.",
        "You will analyze questions that explore important connections such as environmental issues or animal adaptations. Utilize your background knowledge to evaluate and select the most fitting answer.",
        "This task involves selecting answers that reflect accurate relationships or effects seen in nature or society. You will need to sort through potential choices critically to find the appropriate one.",
    ],
    "openbookqa/main": [
        "Analyze the provided statements carefully and determine which one best fits into the context of the passage. This requires comprehension skills and the ability to make logical inferences.",
        "Consider each option in relation to what is presented in the input. Discern which one logically completes or responds accurately to the notion being expressed.",
        "Here, you'll be presented with different statements, and your role is to decide which one appropriately complements or responds to a scenario. This process involves critical analysis and synthesis of information.",
    ],
    "winogrande/winogrande_xl": [
        "In this exercise, you need to read short narratives and discern which person or object fits best within the context of the sentence.",
        "This task requires synthesizing information from concise textual scenarios to identify crucial elements that drive the narrative forward.",
        "The goal is to evaluate descriptions and select the entity that best aligns with the sentiments or actions presented in the scenario.",
    ],
    "piqa/piqa": [
        "You will explore practical questions and select an answer that presents a logical and widely accepted approach to solve a given problem or complete a task successfully.",
        "Analyze the provided scenarios where practical advice or solutions are required, focusing on selecting the most commonly used or convenient method.",
        "Given a question related to common tasks, your responsibility is to discern which proposed solution aligns with typical practices or makes the task easier to achieve.",
    ],
    "math_qa/math_qa": [
        "You will be tasked with interpreting mathematical situations described in words. The goal is to use logical reasoning and calculations to determine the numerical answers based on the context provided.",
        "This task challenges your problem-solving abilities through mathematical reasoning. You must carefully read each scenario and systematically work through the data to compute the final outcome.",
        "Your role is to engage with practical math scenarios presented as questions. The task requires translating textual data into numerical operations that will lead you to the final solution.",
    ],
    "hellaswag/hellaswag": [
        "This task revolves around completing an unfinished text by selecting an ending that matches its tone and context. It requires you to think critically about how narratives develop and conclude effectively.",
        "This task asks you to select a suitable conclusion for an unfinished narrative or instructional content. It tests your comprehension and reasoning skills as you assess how well each option aligns with the given text.",
        "Your task involves completing an incomplete passage by selecting the ending that logically continues the context provided. This requires reading comprehension and the ability to infer meaning from a text.",
    ],
    # "social_i_qa/social_i_qa": [],
    # "commonsense_qa/commonsense_qa": [],
}


def prepare_t2l_environment(t2l_dir):
    """Run preparation steps for text-to-lora environment."""
    logger.info("Preparing text-to-lora environment...")

    venv_path = t2l_dir / ".venv"
    if venv_path.exists():
        logger.info("Removing existing .venv directory...")
        shutil.rmtree(venv_path)
        logger.info("Existing .venv removed")

    logger.info("Creating new virtual environment...")
    venv_cmd = ["uv", "venv", "--python", "3.10", "--seed"]
    result = subprocess.run(
        venv_cmd, cwd=str(t2l_dir), capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        logger.error(f"venv creation failed: {result.stderr}")
        return False
    logger.info("Virtual environment created successfully")

    logger.info("Running uv sync...")
    sync_cmd = ["uv", "sync"]
    result = subprocess.run(
        sync_cmd, cwd=str(t2l_dir), capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        logger.error(f"uv sync failed: {result.stderr}")
        return False
    logger.info("uv sync completed successfully")

    logger.info("Downloading adapter-generator model...")
    download_cmd = [
        "uv",
        "run",
        "huggingface-cli",
        "download",
        "SakanaAI/text-to-lora",
        "--local-dir",
        ".",
        "--include",
        "trained_t2l/*",
    ]
    result = subprocess.run(
        download_cmd, cwd=str(t2l_dir), capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        logger.error(f"Model download failed: {result.stderr}")
        return False
    logger.info("Adapter-generator model downloaded successfully")

    logger.info("Installing flash-attention...")
    flash_cmd = ["uv", "pip", "install", "flash-attn", "--no-build-isolation"]
    result = subprocess.run(
        flash_cmd, cwd=str(t2l_dir), capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        logger.error(f"Flash-attention installation failed: {result.stderr}")
        return False
    logger.info("Flash-attention installed successfully")

    logger.info("Installing fishfarm...")
    fishfarm_cmd = ["uv", "pip", "install", "src/fishfarm", "--no-build-isolation"]
    result = subprocess.run(
        fishfarm_cmd, cwd=str(t2l_dir), capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        logger.error(f"Fishfarm installation failed: {result.stderr}")
        return False
    logger.info("Fishfarm installed successfully")

    return True


def generate_cmd(task, prompt, generator_model_path, t2l_dir):
    generator_model_path_obj = Path(generator_model_path)
    absolute_generator_model_path = generator_model_path_obj.resolve()

    cmd = [
        "uv",
        "run",
        "scripts/generate_lora.py",
        str(absolute_generator_model_path),
        prompt,
    ]
    return cmd


def organize_lora_adapters(task, prompt_idx, lora_source_dir, output_dir):
    task_key = f"{task}_prompt_{prompt_idx}"

    try:
        task_output_dir = output_dir / task.replace("/", "_")
        task_output_dir.mkdir(parents=True, exist_ok=True)

        lora_source = Path(lora_source_dir)
        if not lora_source.exists():
            logger.warning(f"Source LoRA directory not found: {lora_source_dir}")
            return None

        for item in lora_source.iterdir():
            if item.is_file():
                suffix = f"_prompt_{prompt_idx}"
                new_name = item.stem + suffix + item.suffix
                shutil.copy2(item, task_output_dir / new_name)

        logger.info(
            f"Organized LoRA for {task} prompt {prompt_idx} copied to: {task_output_dir}"
        )
        return (task_key, str(task_output_dir))

    except Exception as e:
        logger.error(f"Failed to organize LoRA for {task} prompt {prompt_idx}: {e}")
        return None


def process_prompt(task, prompt_idx, cmd, cuda_env, t2l_dir):
    with (
        tempfile.NamedTemporaryFile(
            mode="w+", suffix=".stdout.log", delete=False
        ) as stdout_file,
        tempfile.NamedTemporaryFile(
            mode="w+", suffix=".stderr.log", delete=False
        ) as stderr_file,
    ):
        stdout_path = stdout_file.name
        stderr_path = stderr_file.name

        try:
            with open(stdout_path, "w") as stdout_f, open(stderr_path, "w") as stderr_f:
                result = subprocess.run(
                    cmd,
                    stdout=stdout_f,
                    stderr=stderr_f,
                    text=True,
                    env=cuda_env,
                    cwd=t2l_dir,
                )

            with open(stdout_path, "r") as stdout_f:
                stdout_content = stdout_f.read()

            match = re.search(r"Saved lora to (.+)", stdout_content)
            if not match:
                logger.error(
                    f"Could not extract lora directory for task {task} prompt {prompt_idx}"
                )
                return None

            lora_dir = match.group(1).strip()
            logger.info(f"Task {task} prompt {prompt_idx} -> LoRA Dir: {lora_dir}")

            if result.returncode != 0:
                logger.error(
                    f"Task {task} prompt {prompt_idx} failed with return code {result.returncode}"
                )

            return lora_dir

        finally:
            try:
                Path(stdout_path).unlink()
                Path(stderr_path).unlink()
                logger.debug(f"Cleaned up temp files for {task} prompt {prompt_idx}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp files: {e}")


def process_task(
    task,
    generator_model_path,
    t2l_dir,
    output_dir,
    cuda_visible_devices,
    task_to_lora_dir,
):
    prompts = tasks2prompts.get(task, [])
    if not prompts:
        logger.warning(f"No prompts found for task {task}, skipping")
        return

    logger.info(f"Found {len(prompts)} prompts for task {task}")

    for prompt_idx, prompt in enumerate(prompts):
        logger.info(f"Processing task {task}, prompt {prompt_idx}")
        cmd = generate_cmd(task, prompt, str(generator_model_path), str(t2l_dir))
        cuda_env = env.copy()
        cuda_env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

        lora_source_dir = process_prompt(task, prompt_idx, cmd, cuda_env, t2l_dir)
        if lora_source_dir is None:
            continue

        result = organize_lora_adapters(task, prompt_idx, lora_source_dir, output_dir)
        if result:
            task_key, lora_path = result
            task_to_lora_dir[task_key] = lora_path


@app.command()
def main(
    cuda_visible_devices: str = typer.Option(
        "0", help="CUDA_VISIBLE_DEVICES to use for generation"
    ),
):
    logger.info("Starting LoRA generation for all tasks")
    task_to_lora_dir = {}

    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    t2l_dir = project_root / "text-to-lora"

    if not t2l_dir.exists():
        logger.error(f"text-to-lora directory not found at {t2l_dir}")
        return

    if not prepare_t2l_environment(t2l_dir):
        logger.error("Failed to prepare text-to-lora environment")
        return

    generator_model_path = t2l_dir / "trained_t2l" / "mistral_7b_t2l"

    if not generator_model_path.exists():
        logger.error(f"Generator model not found at {generator_model_path}")
        logger.error("Please check if the model download was successful")
        return

    logger.info(f"Using generator model at: {generator_model_path}")

    output_dir = project_root / "adapters" / "text-to-lora"
    output_dir.mkdir(exist_ok=True, parents=True)
    logger.info(f"Output directory for organized LoRAs: {output_dir}")

    for task in tasks:
        logger.info(f"Processing task: {task}")
        process_task(
            task,
            generator_model_path,
            t2l_dir,
            output_dir,
            cuda_visible_devices,
            task_to_lora_dir,
        )

    logger.info(f"All LoRAs are organized in: {output_dir}")
    for task_key, lora_dir in task_to_lora_dir.items():
        logger.info(f"Summary: {task_key}: {lora_dir}")

    total_expected = sum(len(tasks2prompts.get(task, [])) for task in tasks)

    if len(task_to_lora_dir) != total_expected:
        logger.warning(
            f"Only {len(task_to_lora_dir)}/{total_expected} task-prompt combinations completed successfully"
        )
    else:
        logger.info(
            f"All {total_expected} task-prompt combinations completed successfully!"
        )

    return task_to_lora_dir


if __name__ == "__main__":
    app()
