#!/bin/bash
set -e

uv run scripts/run_basic_ft_parallel.py --config configs/basic_full_mistral_v2.yaml

uv run scripts/eval_fullft_on_dataset.py --config configs/eval_basic_fullft_mistral_v2.yaml

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/fullft_mistral_cross_evals.csv \
    --base-config configs/merging_fullft.yaml \
    --output-dir ./configs_auto/fullft_average/ \
    --metric perplexity \
    --k 2 \
    --method Average_Full

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/fullft_mistral_cross_evals.csv \
    --base-config configs/merging_fullft.yaml \
    --output-dir ./configs_auto/fullft_dareties/ \
    --metric perplexity \
    --k 3 \
    --method DareTies_Full

uv run scripts/run_merging_fullft_parallel.py \
    --config-dir configs_auto/fullft_average \
    --output-dir-prefix results/FullFTAverage \
    --results-table csv/fullft_mistral_average.csv

uv run scripts/run_merging_fullft_parallel.py \
    --config-dir configs_auto/fullft_dareties \
    --output-dir-prefix results/FullFTDareTies \
    --results-table csv/fullft_mistral_dareties.csv

uv run scripts/run_basic_ft_parallel.py --config configs/basic_full_gemma_7b.yaml

uv run scripts/eval_fullft_on_dataset.py --config configs/eval_basic_fullft_gemma_7b.yaml

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/fullft_gemma_7b_cross_evals.csv \
    --base-config configs/merging_fullft_gemma_7b.yaml \
    --output-dir ./configs_auto/fullft_gemma_7b_average/ \
    --metric perplexity \
    --k 2 \
    --method Average_Full

uv run utils/generate_topk_merging_configs.py \
    --cross-eval-csv csv/fullft_gemma_7b_cross_evals.csv \
    --base-config configs/merging_fullft_gemma_7b.yaml \
    --output-dir ./configs_auto/fullft_gemma_7b_dareties/ \
    --metric perplexity \
    --k 3 \
    --method DareTies_Full

uv run scripts/run_merging_fullft_parallel.py \
    --config-dir configs_auto/fullft_gemma_7b_average \
    --output-dir-prefix results/FullFTAverageGemma7B \
    --results-table csv/fullft_gemma_7b_average.csv

uv run scripts/run_merging_fullft_parallel.py \
    --config-dir configs_auto/fullft_gemma_7b_dareties \
    --output-dir-prefix results/FullFTDareTiesGemma7B \
    --results-table csv/fullft_gemma_7b_dareties.csv
