#!/bin/bash
set -e

echo "=== Average/DareTies on Basic LoRAs (Compare with Text2LoRA) ==="

uv run scripts/run_basic_lora_parallel.py \
    --results-table csv/t2l_mistral_compare.csv \
    --config configs/basic_lora_mistral_v2_compare_t2l.yaml \
    --output-dir-prefix results/BasicLoRA/CompareT2L

uv run scripts/eval_adapter_on_dataset.py --config configs/eval_basic_lora_mistral_v2_compare_t2l.yaml

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/t2l_mistral_cross_evals.csv \
    --base-config configs/merging_compare_t2l.yaml \
    --output-dir ./configs_auto/compare_t2l/ \
    --metric perplexity \
    --k 2 \
    --method Average

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/t2l_mistral_cross_evals.csv \
    --base-config configs/merging_compare_t2l.yaml \
    --output-dir ./configs_auto/compare_t2l/ \
    --metric perplexity \
    --k 3 \
    --method DareTies

uv run scripts/run_merging_lora_parallel.py \
    --results-table csv/t2l_mistral_merging.csv \
    --config-dir configs_auto/compare_t2l \
    --job-logs results/CompareT2L

echo "=== Completed ==="
