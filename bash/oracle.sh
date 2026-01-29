#!/bin/bash
set -e

echo "=== Oracle Workflow ==="

uv run scripts/run_basic_lora_parallel.py \
    --results-table csv/mistral.csv \
    --config configs/basic_lora_mistral_v2.yaml \
    --output-dir-prefix results/BasicLoRA/Basic

uv run utils/generate_oracle_configs.py \
    --checkpoint-dir results/BasicLoRA/Basic \
    --base-config configs/merging_compare_t2l.yaml \
    --output-dir ./configs_auto/oracle_k2_average/ \
    --k 2 \
    --method Average

uv run scripts/run_merging_lora_parallel.py \
    --config-dir configs_auto/oracle_k2_average \
    --output-dir-prefix results/Oracle_k2_Average \
    --results-table csv/oracle_results.csv

echo "=== Completed ==="
