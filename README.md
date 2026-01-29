# mashup-learning

Official implementation of the paper "Mashup Learning: Faster Fine-tuning by Remixing Past Checkpoints".

---

<h1 align="center">🛠️ Installation</h1>

Install `uv` if you don't have it (see https://docs.astral.sh/uv/getting-started/installation/)

With `uv` installed, run the following to install the dependencies:
```bash
git clone https://github.com/icml2026-paper/mashup-learning
cd mashup-learning
# make sure you have `uv` installed
uv self update
uv venv --python 3.12 --seed
uv sync
uv run wandb login
uv run hf auth login
# download base models (e.g., Mistral-7B-Instruct-v0.2)
uv run utils/download_models_checkpoint.py
```

---

<h1 align="center">🚀 Experiments</h1>

**1. Average/DareTies on Basic LoRAs**
```bash
bash bash/average_dareties_basic_loras.sh
```
Trains Basic LoRAs for Mistral and Gemma 7B, cross-evaluates adapters, generates merging configs for Average (k=2) and DareTies (k=3), then trains and evaluates merged models.

**Results:**
- Mistral: `results/Compare/`, `csv/mistral_merging.csv`
- Gemma 7B: `results/CompareGemma7B/`, `csv/gemma_7b_merging.csv`

---

**2. Full Finetune Run**
```bash
bash bash/full_finetune.sh
```
Trains full fine-tuned models (not LoRA) for Mistral and Gemma 7B, cross-evaluates checkpoints, generates merging configs, then trains and evaluates merged models.

**Results:** 
- Mistral: `results/FullFTAverage/`, `results/FullFTDareTies/`, `csv/fullft_mistral_cross_evals.csv`
- Gemma 7B: `results/FullFTAverageGemma7B/`, `results/FullFTDareTiesGemma7B/`, `csv/fullft_gemma_7b_cross_evals.csv`

---

**3. Oracle Run**
```bash
bash bash/oracle.sh
```
Trains Basic LoRAs, generates configs for ALL combinations of k=2 adapters, and evaluates every possible merge.

⚠️ **NOTE:** Creates combinatorially many experiments.

**Results:** `results/Oracle_k2_Average/`, `csv/oracle_results.csv`

---

**4. Compare Merging Methods**
```bash
bash bash/compare_merging_methods.sh
```
Comprehensive comparison of 5 merging methods: Average, Ties, DareTies, RegMean, and Fisher.

⚠️ **WARNING:** Most resource-intensive workflow. Requires significant time, GPU resources, CPU memory, and storage.

**Results:**
- `results/BasicLoRA_Average/`, `csv/basic_lora_average.csv`
- `results/BasicLoRA_Ties/`, `csv/basic_lora_ties.csv`
- `results/BasicLoRA_DareTies/`, `csv/basic_lora_dareties.csv`
- `results/BasicLoRA_RegMean/`, `csv/basic_lora_regmean.csv`
- `results/BasicLoRA_FisherMerge/`, `csv/basic_lora_fisher_merge.csv`

---

**5. Average/DareTies to Compare with Text2LoRA**
```bash
bash bash/average_dareties_compare_t2l.sh
```
Same as workflow #1 but configured for Text2LoRA comparison.

**Results:** `results/CompareT2L/`, `csv/t2l_mistral_merging.csv`

---

**6. Text-to-LoRA Run**

If you want to compare the implementation with Text-to-LoRA, please clone the repo before running the script:

```bash
git clone https://github.com/SakanaAI/text-to-lora
```

After a successful run, you are free to run the script to compare results:

```bash
bash bash/text_to_lora.sh
```
Generates adapters using Text-to-LoRA, converts to PyTorch format, and runs experiments.

**Results:** `results/CompareT2L/`, `csv/text2lora_results.csv`

---

**7. Lots-of-LoRA Run**
```bash
bash bash/lots_of_loras.sh
```
Downloads 500+ pre-trained LoRA adapters, converts them, cross-evaluates, selects best k=2 adapters and merges them.

**Results:** `results/CompareT2L/`, `csv/lots_of_loras.csv`

---

<h1 align="center">⚙️ Customization</h1>

To modify a workflow, edit the relevant script in `bash/` and adjust parameters:
- Change `--k 2` to `--k 5` for more adapters
- Change `--metric perplexity` to `--metric accuracy`
- Change `--num-gpu 8` to match your available GPUs
- Change `num_batches` argument in the evaluation configs to control the amount of data to use for adapter selection

**Parallel Execution Example:**
```bash
# Run multiple merging methods in parallel on different GPUs
uv run scripts/run_merging_lora_parallel.py \
  --config-dir configs_auto/basic_lora_average \
  --output-dir-prefix results/BasicLoRA_Average \
  --results-table csv/basic_lora_average.csv \
  --gpu-ids 0 --gpu-ids 1 &

uv run scripts/run_merging_lora_parallel.py \
  --config-dir configs_auto/basic_lora_ties \
  --output-dir-prefix results/BasicLoRA_Ties \
  --results-table csv/basic_lora_ties.csv \
  --gpu-ids 2 --gpu-ids 3 &
```

---

<h1 align="center">📁 Project Structure</h1>

```
exps-mom/
├── bash/           # Workflow scripts
├── configs/        # YAML configuration files
├── scripts/        # Utility scripts
├── src/            # Core implementation
├── utils/          # Helper functions
├── results/        # Experiment outputs
├── csv/            # Result tables
└── adapters/       # Saved LoRA adapters
```

---

<h1 align="center">📦 Dependencies</h1>

- PyTorch & TorchTune (model training)
- Hugging Face Transformers & PEFT (model architecture)
- W&B (experiment tracking)
- CUDA (GPU acceleration)
