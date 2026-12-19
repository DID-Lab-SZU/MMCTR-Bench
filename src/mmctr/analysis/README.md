# Analysis

Run from the repository root. Defaults: AntM2C, seed 2025, GPU 0.
Prepare [QARM/PSRQ quantizers](../../../configs/models/README.md#quantizers) before using those models.

## Usage

Alignment and fusion support multimodal models; cold-start and robustness support all registered models.
Cold-start uses AntM2C or EB-NeRD; the other experiments support all four datasets.

```bash
python -m mmctr.analysis.alignment.run --model dmf --method cosine --weight 0.01 --lr 1e-3 --l2 1e-5
python -m mmctr.analysis.fusion.run --model make --method maf --lr 1e-4 --dropout 0.1
python -m mmctr.analysis.cold_start.run --model psrq --regime both --batch-size 512
python -m mmctr.analysis.robustness.run --model simcen --probability 0.3 --lr 1e-4
```

## Experiment Options

| Experiment | Options |
|---|---|
| Alignment | `--method kl/infonce/cosine/mmd/adv`; required `--weight` (finite, ≥0), e.g. `--weight 0.01`. |
| Fusion | `--method cat/dmf/dta/fq-former/lmf/maf/mtfn/simcen/src`; optional `--operator-config` YAML for fusion settings. |
| Cold start | `--regime few/zero/both` (default: `both`). |
| Robustness | `--probability 0.1/0.3/0.5/0.7`; optional `--modalities text image` and `--mask-seed` (default: 2025). |

## Common Options

Parameter priority: command line > `--config` > model YAML. Treatment and control use the same parameter overrides.

| Option | Usage |
|---|---|
| `--model` | Required; see the [model list](../../../configs/models/README.md#models). |
| `--dataset` | `antm2c`, `microlens`, `tiktok`, or `ebnerd`. |
| `--lr`, `--l2`, `--dropout` | Learning rate (>0), weight decay (≥0), dropout ([0, 1)). |
| `--optim` | `adam`, `adamw`, or `sgd`; alignment requires Adam. |
| `--batch-size`, `--max-epochs`, `--early-stop-patience` | Batch size, training limit and early stopping; positive integers. |
| `--seed`, `--cuda`, `--num-threads` | Defaults: 2025, 0, 1; `--cuda -1` selects CPU. |
| `--config` | YAML overrides with `model` and/or `training` mappings. |
| `--model-config-dir`, `--dataset-config` | Custom model directory or dataset catalog. |
| `--output-root`, `--run-id` | Output directory (default: `outputs/analysis`) and optional unique run name. |

```bash
python -m mmctr.analysis.fusion.run --dataset tiktok --model make --method maf \
  --lr 1e-3 --l2 1e-5 --dropout 0.1 --batch-size 512 \
  --max-epochs 20 --early-stop-patience 5 --cuda 0
```

## Manual Parameters

Set parameters with the flags above or edit the model YAML; each command uses one parameter setting.
Choose settings using validation scores; commands record resolved parameters in each run's `resolved_config.yaml` and leave model YAMLs unchanged.

```bash
python -m mmctr.analysis.fusion.run --dataset antm2c --model make --method maf \
  --lr 1e-4 --l2 1e-6 --dropout 0.1
```

## Outputs

Results: `outputs/analysis/<experiment>/<dataset>/<model>/<run-id>/result.json` and `result.csv`.
Fusion reports identify structural adaptations; cold-start reports use `null` AUC for empty or single-class subsets.

Measure training and inference latency, throughput, parameter counts and peak memory with the CLI.
The command uses one real batch and saves JSON reports under `outputs/analysis/efficiency/`.

```bash
python -m mmctr.cli efficiency --dataset-name antm2c --model-name dmf --mode both --cuda 0
```

Use `--mode training` or `--mode inference` for one measurement. Set `--warmup-steps`, `--measured-steps`, `--batch-size` and `--output` as needed. Batch transfer and data loading are excluded from the timed step.
