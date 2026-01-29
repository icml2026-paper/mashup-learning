#!/bin/bash
set -e

echo "=== Comparing Merging Methods on Basic LoRAs ==="

uv run scripts/run_basic_lora_parallel.py \
    --results-table csv/mistral.csv \
    --config configs/basic_lora_mistral_v2.yaml \
    --output-dir-prefix results/BasicLoRA/Basic

uv run scripts/eval_adapter_on_dataset.py --config configs/eval_basic_lora_mistral_v2.yaml

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/mistral_cross_evals.csv \
    --base-config configs/merging/average_base.yaml \
    --output-dir configs_auto/basic_lora_average \
    --metric accuracy \
    --k 3 \
    --method average

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/mistral_cross_evals.csv \
    --base-config configs/merging/ties_base.yaml \
    --output-dir configs_auto/basic_lora_ties \
    --metric accuracy \
    --k 3 \
    --method ties

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/mistral_cross_evals.csv \
    --base-config configs/merging/dareties_base.yaml \
    --output-dir configs_auto/basic_lora_dareties \
    --metric accuracy \
    --k 3 \
    --method dareties

uv run utils/generate_topk_eval_configs.py \
    --cross-eval-csv csv/mistral_cross_evals.csv \
    --base-config configs/eval/reggrams_base.yaml \
    --output-dir configs_auto/basic_lora_reggrams_eval \
    --metric accuracy \
    --k 3 \
    --methods reggrams

uv run utils/generate_topk_eval_configs.py \
    --cross-eval-csv csv/mistral_cross_evals.csv \
    --base-config configs/eval/fisher_base.yaml \
    --output-dir configs_auto/basic_lora_fisher_eval \
    --metric accuracy \
    --k 3 \
    --methods fisher

echo "=== Running RegGrams and Fisher evaluations (WARNING: resource-intensive) ==="

uv run scripts/run_merging_lora_parallel.py \
    --config-dir configs_auto/basic_lora_reggrams_eval \
    --output-dir-prefix results/BasicLoRA_RegGrams \
    --results-table csv/basic_lora_reggrams.csv \
    --num-gpu 8

uv run scripts/run_merging_lora_parallel.py \
    --config-dir configs_auto/basic_lora_fisher_eval \
    --output-dir-prefix results/BasicLoRA_Fisher \
    --results-table csv/basic_lora_fisher.csv \
    --num-gpu 8

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/mistral_cross_evals.csv \
    --base-config configs/merging/regmean_base.yaml \
    --output-dir configs_auto/basic_lora_regmean \
    --metric accuracy \
    --k 3 \
    --method regmeans

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/mistral_cross_evals.csv \
    --base-config configs/merging/fisher_base.yaml \
    --output-dir configs_auto/basic_lora_fisher_merge \
    --metric accuracy \
    --k 3 \
    --method fisher

uv run scripts/run_merging_lora_parallel.py \
    --config-dir configs_auto/basic_lora_average \
    --output-dir-prefix results/BasicLoRA_Average \
    --results-table csv/basic_lora_average.csv \
    --num-gpu 8

uv run scripts/run_merging_lora_parallel.py \
    --config-dir configs_auto/basic_lora_ties \
    --output-dir-prefix results/BasicLoRA_Ties \
    --results-table csv/basic_lora_ties.csv \
    --num-gpu 8

uv run scripts/run_merging_lora_parallel.py \
    --config-dir configs_auto/basic_lora_dareties \
    --output-dir-prefix results/BasicLoRA_DareTies \
    --results-table csv/basic_lora_dareties.csv \
    --num-gpu 8

uv run scripts/run_merging_lora_parallel.py \
    --config-dir configs_auto/basic_lora_regmean \
    --output-dir-prefix results/BasicLoRA_RegMean \
    --results-table csv/basic_lora_regmean.csv \
    --num-gpu 8

uv run scripts/run_merging_lora_parallel.py \
    --config-dir configs_auto/basic_lora_fisher_merge \
    --output-dir-prefix results/BasicLoRA_FisherMerge \
    --results-table csv/basic_lora_fisher_merge.csv \
    --num-gpu 8

echo "=== Completed ==="
