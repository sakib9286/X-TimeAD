# X-TimeAD

Code and per-machine results for **X-TimeAD: Explainable Transformer-Based Anomaly Detection for Multivariate Server Time Series with Root-Cause-Validated Explanations**, by Mohd Sakib.

X-TimeAD is a transformer autoencoder for server metrics. Its window-level anomaly score is attributed to individual metrics and time steps, so each alert comes with a ranked list of suspect metrics. The explanations are checked against the root-cause labels of the Server Machine Dataset (SMD).

## Results

Mean over 28 SMD machines and three seeds (%), window level, no point adjustment.

| Method | F1 (best-F1) | AUC | F1 (label-free) | Recall (label-free) |
|---|---|---|---|---|
| Isolation Forest | 47.81 | 80.88 | 22.58 | 22.76 |
| PCA | **65.68** | **87.90** | 31.12 | 40.57 |
| LSTM-AE | 64.12 | 87.57 | 28.25 | 45.00 |
| USAD | 44.47 | 71.07 | 22.36 | 35.52 |
| Anomaly Transformer | 47.94 | 74.61 | 15.70 | 22.40 |
| X-TimeAD | 63.01 | 87.02 | **34.18** | **58.57** |

The label-free threshold is the 99.9th percentile of each model's training scores.

## Contents

| Path | What it holds |
|---|---|
| `experiment_code/xtimead.py` | X-TimeAD, Isolation Forest, PCA, LSTM-AE and USAD, with explanations. `--part main`, `sens` (sensitivity) or `mask` (design variants) |
| `experiment_code/at_baseline.py` | Anomaly Transformer under the same protocol |
| `experiment_code/preflight.py` | Environment and data check |
| `analysis_code/` | Produces every table and result figure from `results/`; trains nothing |
| `results/main_seed*`, `at_seed*` | Scores per machine (`machines/*.json`) and window scores (`scores/*.npz`) for seeds 42, 43 and 44 |
| `results/mask_seed42`, `sens_seed42` | Design variants and sensitivity study |
| `results/timing_run_T4` | Single-process run on one Tesla T4, used only for the reported times |

## Data

SMD is released by its authors at <https://github.com/NetManAIOps/OmniAnomaly>. It is not copied here.

```bash
git clone --depth 1 https://github.com/NetManAIOps/OmniAnomaly data/OmniAnomaly
```

## Reproduce the tables and figures

```bash
pip install -r requirements.txt
python analysis_code/analysis.py results data/OmniAnomaly/ServerMachineDataset analysis_out tables
python analysis_code/figures.py results analysis_out figures
```

The figures use the Arial font if it is installed.

## Rerun the experiments

```bash
bash run_experiments.sh "$PWD/data/OmniAnomaly/ServerMachineDataset" "$PWD/new_results"
```

The published runs used one NVIDIA H100 (80 GB), Python 3.11.16 and PyTorch 2.8.0 with CUDA 12.8.

## Citation

Mohd Sakib. *X-TimeAD: Code and Results for Explainable Transformer-Based Anomaly Detection in Multivariate Server Time Series*. Zenodo, 2026. <https://doi.org/10.5281/zenodo.25302569>

## Licence

MIT, see [LICENSE](LICENSE). The Anomaly Transformer code is adapted from its authors' MIT-licensed repository, see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
