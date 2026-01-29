#!/bin/bash
set -e

echo "=== Text-to-LoRA Workflow ==="

if [ ! -d "text-to-lora" ]; then
    git clone https://github.com/SakanaAI/text-to-lora
fi

uv run utils/generate_text_to_lora_adapter.py

uv run utils/convert_safetensors_to_pt.py adapters/text-to-lora

uv run utils/generate_text_to_lora_configs.py

uv run scripts/run_merging_lora_parallel.py \
    --results-table csv/text2lora_results.csv \
    --config-dir configs_auto/text2lora_inits \
    --job-logs results/CompareT2L

echo "=== Completed ==="
