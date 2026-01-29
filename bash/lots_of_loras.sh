#!/bin/bash
set -e

echo "=== Lots-of-LoRA Workflow ==="

uv run utils/download_lots_of_loras.py

uv run utils/convert_safetensors_to_pt.py adapters/lots-of-loras

uv run scripts/eval_adapter_on_dataset.py --config configs/eval_lol_mistral_v2_compare_lots_of_loras.yaml

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/lots_of_loras_mistral_cross_evals.csv \
    --base-config configs/average_merging_lots_of_loras.yaml \
    --output-dir ./configs_auto/lots_of_loras \
    --metric perplexity \
    --k 2 \
    --method average

uv run scripts/run_merging_lora_parallel.py \
    --results-table csv/lots_of_loras.csv \
    --config-dir configs_auto/lots_of_loras \
    --job-logs results/CompareT2L

echo "=== Completed ==="
