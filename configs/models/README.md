# Model Parameters

Default model and training parameters are stored in `configs/models/<dataset>/<model>.yaml`.
Edit the YAML file to change the defaults or use command-line options for a single run.

| Key | Contents |
|---|---|
| `model` | Model parameters, including dropout and layer sizes. |
| `training` | `lr`, `l2`, `batch_size`, `optim`, `max_epochs`, `early_stop_patience`. |
| `pretraining` | PSRQ fitting uses lr, l2, batch_size, optim and max_epochs. |

```bash
python -m mmctr.cli validate-config --config configs/models/tiktok/dmf.yaml
bash scripts/train_model.sh --dataset tiktok --model dmf --gpu 0
```

NAML uses attention and a dot product, so it has no MLP, dropout or batch normalization settings. SimCEN uses `hidden_unit` for its expert widths. Set GMMF weight decay with `training.l2`.

## Models

| Group | Names |
|---|---|
| ID-only | `dnn`, `deepfm`, `din`, `autoint`, `dcn` |
| Multimodal | `mmmlp`, `diff_msin`, `dmf`, `make`, `m3srec`, `em3`, `psrq`, `qarm`, `naml`, `mb`, `lmf`, `simcen`, `mtfn`, `pamd`, `gmmf`, `marn` |
| DNN variants | `dnn_mm`, `dnn_mm_seq` |

## Quantizers

Prepare QARM/PSRQ artifacts before single-model training; batch training prepares them automatically.
Artifacts go to `outputs/quantization/artifacts/`; `rq.yaml` and PSRQ's `pretraining` section control fitting.

```bash
python -m mmctr.quantization.ensure --dataset-name tiktok --cuda 0
```

RQ fits KMeans on each feature table and derives its width from the input. Its only loader setting is training.batch_size. PSRQ uses the fixed epoch count under `pretraining`. Its CTR early stopping settings apply only to downstream training. Quantizers are reused by dataset name and compatible structure. Regenerate them when changing features or preprocessing.

## Options

| Option | Usage |
|---|---|
| `--lr`, `--l2`, `--dropout` | Learning rate (>0), weight decay (≥0), dropout ([0, 1)). |
| `--batch-size`, `--max-epochs`, `--early-stop-patience` | Positive integers; omitted values come from model YAML. |
| `--optim` | `adam`, `adamw`, or `sgd`; model-specific restrictions still apply. |
| `--config` | Per-run YAML overrides; batch training applies them to all selected CTR models. |
| `--validation-only` | Train and validate without evaluating test. |
| `--model-config-dir` | Read model parameters from another directory (`mmctr train`). |
| `--strict-data-match` | With `mmctr train`, check a dataset fingerprint if supplied in a custom model YAML. |
