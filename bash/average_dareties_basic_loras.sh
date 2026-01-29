#!/bin/bash
set -e

uv run scripts/run_basic_lora_parallel.py \
    --results-table csv/mistral.csv \
    --config configs/basic_lora_mistral_v2.yaml \
    --output-dir-prefix results/BasicLoRA/Mistral

uv run scripts/eval_adapter_on_dataset.py --config configs/eval_basic_lora_mistral_v2.yaml

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/mistral_cross_evals.csv \
    --base-config configs/merging_compare.yaml \
    --output-dir ./configs_auto/mistral_compare/ \
    --metric perplexity \
    --k 2 \
    --method Average

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/mistral_cross_evals.csv \
    --base-config configs/merging_compare.yaml \
    --output-dir ./configs_auto/mistral_compare/ \
    --metric perplexity \
    --k 3 \
    --method DareTies

uv run scripts/run_merging_lora_parallel.py \
    --results-table csv/mistral_merging.csv \
    --config-dir configs_auto/mistral_compare \
    --job-logs results/CompareMistral

uv run scripts/run_basic_lora_parallel.py \
    --results-table csv/gemma_7b.csv \
    --config configs/basic_lora_gemma_7b.yaml \
    --output-dir-prefix results/BasicLoRA/Gemma7B

uv run scripts/eval_adapter_on_dataset.py --config configs/eval_basic_lora_gemma_7b.yaml

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/gemma_7b_cross_evals.csv \
    --base-config configs/merging_gemma_7b.yaml \
    --output-dir ./configs_auto/gemma_7b_compare/ \
    --metric perplexity \
    --k 2 \
    --method Average

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/gemma_7b_cross_evals.csv \
    --base-config configs/merging_gemma_7b.yaml \
    --output-dir ./configs_auto/gemma_7b_compare/ \
    --metric perplexity \
    --k 3 \
    --method DareTies

uv run scripts/run_merging_lora_parallel.py \
    --results-table csv/gemma_7b_merging.csv \
    --config-dir configs_auto/gemma_7b_compare \
    --job-logs results/CompareGemma7B
