# EmoSSL: beating an MFCC LSTM-Transformer baseline with self-supervised speech transformers

Speech emotion recognition on **RAVDESS** (1,440 speech clips, 24 actors, 8 emotions).

**Target paper:** F. Andayani, L. B. Theng, M. T. Tsun, C. Chua, "Hybrid LSTM-Transformer Model for Emotion Recognition From Speech Audio Files," *IEEE Access*, vol. 10, pp. 36018–36027, 2022. https://doi.org/10.1109/ACCESS.2022.3163856. It reports **75.62%** accuracy on RAVDESS.

## What is in this folder

| Path | What it is |
|---|---|
| `notebooks/01_baseline_and_wavlm_v1.ipynb` | First run: downloads RAVDESS, builds the folds, trains the **re-implemented paper baseline** (MFCC → 2-layer BiLSTM → 2-layer Transformer), a **frozen WavLM Base+** with a layer-weighted head, and a **fully fine-tuned WavLM Base+**. |
| `notebooks/02_improved_wavlm_v2.ipynb` | Improved run: **frozen WavLM Base+ and Large**, mean vs mean+std pooling, **3-seed head ensembles**; **fine-tuned WavLM Base+** with a linear probe first, then the top 4 or top 6 layers. Picks the reported model in each family by **validation UAR only**, and prints the main comparison table and the ablation of every variant. |
| `scripts/run_all.sh` | Runs both notebooks in order, headless. |
| `scripts/slurm_job.sh` | Template SLURM job for an HPC cluster. |
| `requirements.txt` | Python packages. |
| `results_reference/` | The result tables from our own runs, to compare yours against. |
| `docs/` | Project report (PDF) and the presentation's speaker notes. |

## Architectures tested (all on the same folds)

| Family | Variant | Notebook |
|---|---|---|
| Baseline | Paper model re-implemented: 40 MFCCs → 2-layer BiLSTM (128/dir) → 2-layer Transformer encoder → classifier | 01 |
| Frozen | WavLM Base+, mean pooling, 1 head | 01 |
| Fine-tuned | WavLM Base+, all 12 layers, lr 3e-5, 15 epochs | 01 |
| Frozen | WavLM Base+, mean pooling, 3-seed ensemble | 02 |
| Frozen | WavLM Base+, mean+std pooling, 3-seed ensemble | 02 |
| Frozen | WavLM Large, mean pooling, 3-seed ensemble | 02 |
| Frozen | **WavLM Large, mean+std pooling, 3-seed ensemble** (selected in our run) | 02 |
| Fine-tuned | WavLM Base+, linear probe then top 4 layers, lr 1e-5, 30 epochs, time masking | 02 |
| Fine-tuned | **WavLM Base+, linear probe then top 6 layers** (selected in our run) | 02 |

## Protocol (why the comparison is fair)

- **Speaker-independent folds:** 5 folds stratified by emotion and grouped by actor (seed 0), so no actor is in both training and test. Every model uses the same folds.
- **Inner validation:** 15% of the training actors in each fold are held out to pick the best epoch and, across variants, the model to report. The test folds play no part in any choice.
- **Metrics:** accuracy, UAR, macro F1, weighted F1, macro precision, macro recall, Cohen's kappa, MCC; mean ± SD over folds; paired per-fold gain over the baseline and a Wilcoxon signed-rank test (with 5 folds its smallest possible p is 0.0625).

## How to run

**Order matters:** run notebook 01, then notebook 02, **with the same results folder**. Notebook 02 reuses the baseline and first-run results saved by 01, then adds its own variants. Every finished fold is saved, so an interrupted run resumes where it stopped.

### Option A: Google Colab
1. Upload both notebooks. Choose *Runtime → Change runtime type → T4 GPU* (or better).
2. Run all cells of notebook 01, then all cells of notebook 02 in the same session, so both use `/content/results`.
3. Optional: set `USE_DRIVE = True` in notebook 01 to keep results on Google Drive. For notebook 02, point `SER_OUT_DIR` (or `OUT_DIR`) at the same Drive folder.

### Option B: HPC cluster (SLURM)
```bash
pip install -r requirements.txt          # in your Python environment (PyTorch with CUDA must already be installed)
export SER_DATA_DIR=$HOME/ser/data       # where RAVDESS is downloaded
export SER_OUT_DIR=$HOME/ser/results     # where results are saved (keep the same for both notebooks)
sbatch scripts/slurm_job.sh              # run from this folder; edit partition/account/env lines first
```
If the job is pre-empted or hits its time limit, submit it again: completed folds are skipped.

Compute nodes need internet access for the first run (RAVDESS from Zenodo, about 200 MB; WavLM weights from Hugging Face; the notebooks' `pip install` line). If they don't have it, run once on a login node or pre-download, and set `HF_HOME` to a shared cache.

## Settings you may want to change

| Setting | Where | Default |
|---|---|---|
| `SPLIT` | both notebooks, configuration cell | `"actor"` (speaker-independent). Use `"random"` for a speaker-dependent split, closer to what the paper may have used; use a **new results folder** for it. |
| `FROZEN_BACKBONES`, `FROZEN_POOLINGS`, `MODEL_SEEDS` | notebook 02 | Base+ and Large; mean and mean+std; seeds 0, 1, 2 |
| `FT_BACKBONE`, `FT_TOP_K`, `FT_EPOCHS`, `FT_LR_ENCODER` | notebook 02 | Base+; top 4 and 6; 30; 1e-5 |
| `FT_MASK_TIME_PROB` | notebook 02 | 0.10 |
| `RUN_BASELINE`, `RUN_FROZEN`, `RUN_FT` | notebook 02 | all on |

## Outputs (in the results folder)

- `results_ravdess_actor.json`: every model's per-fold metrics and predictions.
- `comparison_ravdess_actor.csv` (notebook 01) and `comparison_v2_ravdess_actor.csv` (notebook 02): main comparison against the paper.
- `ablation_v2_ravdess_actor.csv`: every variant, with the validation score used for selection.
- `feats*.npy`: cached frozen-backbone features (safe to delete; rebuilt on the next run).

## Our results (for reference)

On one NVIDIA RTX PRO 6000 Blackwell GPU slice (MIG 1g.24gb), PyTorch 2.13: notebook 01 took about 23 minutes; notebook 02 took about 65 minutes of GPU time across two jobs (the first was pre-empted and the second resumed).

| Model (RAVDESS, actor-wise 5-fold) | Accuracy (%) | UAR (%) | Macro F1 (%) | Cohen's kappa |
|---|---|---|---|---|
| Paper (reported) | 75.62 | not reported | not reported | not reported |
| Paper model, re-implemented | 48.88 ± 7.28 | 47.66 ± 7.24 | 47.16 ± 7.78 | 0.412 ± 0.084 |
| **Ours: frozen WavLM Large** | **79.88 ± 5.30** | **80.09 ± 5.18** | **79.75 ± 5.07** | **0.769 ± 0.061** |
| Ours: fine-tuned WavLM Base+ | 70.33 ± 7.93 | 69.31 ± 8.30 | 68.95 ± 8.68 | 0.659 ± 0.091 |

The frozen WavLM Large is 31.0 points above the re-implemented paper model on the same folds (ahead on all 5) and 4.26 points above the paper's published 75.62%. The paper does not state its split, so the second comparison is indicative; the paired comparison on identical folds is the rigorous one. Your numbers can differ slightly from ours (GPU, library versions, non-deterministic kernels).

## Data licence

RAVDESS: Livingstone & Russo (2018), *PLoS ONE* 13(5): e0196391, licence CC BY-NC-SA 4.0 (non-commercial use).
