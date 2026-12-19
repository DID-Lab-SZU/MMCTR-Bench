# KDD27_MMCTR-Bench

Experiment code for **MMCTR-Bench: A Comprehensive and Diagnostic Benchmark for Multimodal Click-Through Rate Prediction**. Kailiang Hao, Chaohua Yang, Xiongda Chen, Jintao Huang, Yonglin Wei, Dugang Liu, Xing Tang, Xiuqiang He, Zhong Ming.

**Please cite our paper if you use this code. Thanks!**

## Requirements

Use Linux, Python 3.8 and PyTorch 1.13. For a fresh setup, create the `bm` environment
from [environment.yml](environment.yml). Run these commands from the repository root.

```bash
conda activate bm
python -m pip install -e '.[training,data,multimodal]'
```

## Data Preprocessing

See the [data preparation guide](data/README.md) for download links, file layouts and preprocessing commands for each dataset.

```bash
python -m mmctr.data.datasets.antm2c --device cuda:0
```

## Usage

Train one model or all 23 models; batch training prepares missing QARM/PSRQ quantizers automatically.
Defaults come from `configs/models/<dataset>/<model>.yaml`; override them with command-line [parameters](configs/models/README.md#options).

```bash
bash scripts/train_model.sh --dataset tiktok --model dmf --gpu 0 \
  --lr 1e-4 --l2 1e-6 --dropout 0.1 --batch-size 512
bash scripts/train_all_models.sh --dataset tiktok --gpus 0,1
```

Results are saved under `outputs/training/`. Add `--validation-only` when comparing parameters; omit it for final testing.

Optional self-supervised pretraining is available for MAKE and M3SRec. Pretrain an encoder, then use its weights to initialize CTR fine-tuning.

```bash
python -m mmctr.pretraining pretrain --model make --dataset antm2c --weights outputs/pretraining/make-antm2c.pt --cuda 0
python -m mmctr.pretraining finetune --model make --dataset antm2c --weights outputs/pretraining/make-antm2c.pt --cuda 0
```

## Analysis

Run alignment, fusion, cold-start, or missing-modality experiments for one model at a time.
Results are saved under `outputs/analysis/`; see the [analysis guide](src/mmctr/analysis/README.md) for parameter options.

```bash
python -m mmctr.analysis.alignment.run --dataset antm2c --model dmf --method cosine --weight 0.01 \
  --lr 1e-3 --l2 1e-5 --dropout 0.1
python -m mmctr.analysis.fusion.run --dataset antm2c --model make --method maf \
  --lr 1e-4 --l2 1e-6 --batch-size 512
python -m mmctr.analysis.cold_start.run --dataset antm2c --model psrq \
  --lr 1e-3 --l2 1e-5 --max-epochs 20 --early-stop-patience 5
python -m mmctr.analysis.robustness.run --dataset antm2c --model simcen --probability 0.3 \
  --lr 1e-4 --l2 1e-6 --dropout 0.2
python -m mmctr.cli efficiency --dataset-name antm2c --model-name dmf --mode both --cuda 0
```

## Models

The [23 models](configs/models/README.md#models) include five ID-only baselines,
16 multimodal methods and two additional DNN variants.
Use the listed names with `--model`, or `--models dmf,qarm,psrq` to train a subset.

```bash
python -m mmctr.cli list-models
python -m mmctr.cli list-datasets
```

## Reference results

Reference results for 21 models on four datasets, reported as mean ± sample standard deviation over seeds 2025–2029.
Individual runs may vary with the seed and environment.

<details>
<summary>Results on AntM2C, MicroLens, TikTok and EB-NeRD</summary>

### AntM2C

| Model | AUC ↑ (mean ± std) | LogLoss ↓ (mean ± std) |
|---|---:|---:|
| autoint | 0.884128 ± 0.000809 | 0.421399 ± 0.002359 |
| dcn | 0.884699 ± 0.001107 | 0.419060 ± 0.003393 |
| deepfm | 0.887097 ± 0.001893 | 0.410402 ± 0.003539 |
| diff_msin | 0.881637 ± 0.013155 | 0.440979 ± 0.030383 |
| din | 0.887064 ± 0.001458 | 0.418307 ± 0.004718 |
| dmf | 0.908311 ± 0.000322 | 0.374496 ± 0.001439 |
| dnn | 0.884258 ± 0.002401 | 0.420548 ± 0.005119 |
| em3 | 0.889635 ± 0.004621 | 0.418489 ± 0.014813 |
| gmmf | 0.886243 ± 0.002975 | 0.410659 ± 0.006689 |
| lmf | 0.905294 ± 0.000223 | 0.377256 ± 0.000848 |
| m3srec | 0.899237 ± 0.003106 | 0.390508 ± 0.006807 |
| make | 0.896653 ± 0.001272 | 0.394648 ± 0.002272 |
| marn | 0.866871 ± 0.015812 | 0.455690 ± 0.038687 |
| mb | 0.903311 ± 0.000847 | 0.384100 ± 0.002345 |
| mmmlp | 0.908270 ± 0.001454 | 0.374370 ± 0.003598 |
| mtfn | 0.903014 ± 0.000914 | 0.382127 ± 0.001457 |
| naml | 0.891398 ± 0.000809 | 0.403886 ± 0.001553 |
| pamd | 0.906366 ± 0.000583 | 0.374789 ± 0.001121 |
| psrq | 0.894886 ± 0.002341 | 0.403884 ± 0.005997 |
| qarm | 0.907282 ± 0.001041 | 0.378289 ± 0.011832 |
| simcen | 0.899257 ± 0.002229 | 0.390400 ± 0.003929 |

### MicroLens

| Model | AUC ↑ (mean ± std) | LogLoss ↓ (mean ± std) |
|---|---:|---:|
| autoint | 0.957427 ± 0.000175 | 0.202241 ± 0.000123 |
| dcn | 0.957632 ± 0.000145 | 0.201845 ± 0.000443 |
| deepfm | 0.958371 ± 0.000142 | 0.200462 ± 0.000382 |
| diff_msin | 0.957071 ± 0.001849 | 0.229109 ± 0.024270 |
| din | 0.957340 ± 0.000273 | 0.203440 ± 0.000341 |
| dmf | 0.957865 ± 0.000308 | 0.203602 ± 0.000848 |
| dnn | 0.957561 ± 0.000156 | 0.201857 ± 0.000479 |
| em3 | 0.968902 ± 0.007069 | 0.177373 ± 0.016146 |
| gmmf | 0.958775 ± 0.000708 | 0.201636 ± 0.001412 |
| lmf | 0.971991 ± 0.000587 | 0.169853 ± 0.001581 |
| m3srec | 0.964057 ± 0.003375 | 0.238818 ± 0.074210 |
| make | 0.973433 ± 0.000100 | 0.166115 ± 0.000449 |
| marn | 0.952199 ± 0.013224 | 0.212854 ± 0.023797 |
| mb | 0.970448 ± 0.000479 | 0.172986 ± 0.000641 |
| mmmlp | 0.970966 ± 0.001302 | 0.174439 ± 0.004818 |
| mtfn | 0.971252 ± 0.000293 | 0.171994 ± 0.000863 |
| naml | 0.972434 ± 0.000564 | 0.169860 ± 0.001692 |
| pamd | 0.973717 ± 0.000473 | 0.165708 ± 0.001379 |
| psrq | 0.963130 ± 0.000381 | 0.191107 ± 0.001113 |
| qarm | 0.968736 ± 0.000315 | 0.178645 ± 0.000708 |
| simcen | 0.957187 ± 0.001847 | 0.207295 ± 0.007351 |

### TikTok

| Model | AUC ↑ (mean ± std) | LogLoss ↓ (mean ± std) |
|---|---:|---:|
| autoint | 0.769759 ± 0.005939 | 0.469214 ± 0.015520 |
| dcn | 0.762052 ± 0.006234 | 0.494021 ± 0.038708 |
| deepfm | 0.770466 ± 0.003499 | 0.441353 ± 0.072469 |
| diff_msin | 0.753061 ± 0.012195 | 0.421233 ± 0.035093 |
| din | 0.768122 ± 0.004027 | 0.466679 ± 0.004939 |
| dmf | 0.764711 ± 0.002790 | 0.463781 ± 0.003203 |
| dnn | 0.762481 ± 0.006416 | 0.472025 ± 0.008558 |
| em3 | 0.769581 ± 0.004616 | 0.461108 ± 0.025540 |
| gmmf | 0.743747 ± 0.007753 | 0.432577 ± 0.037012 |
| lmf | 0.746793 ± 0.003495 | 0.457212 ± 0.005753 |
| m3srec | 0.762954 ± 0.002835 | 0.455193 ± 0.016295 |
| make | 0.760972 ± 0.002415 | 0.473985 ± 0.004822 |
| marn | 0.729187 ± 0.032554 | 0.442987 ± 0.033977 |
| mb | 0.766587 ± 0.002944 | 0.375061 ± 0.003088 |
| mmmlp | 0.791964 ± 0.007825 | 0.447259 ± 0.063048 |
| mtfn | 0.748527 ± 0.004596 | 0.450759 ± 0.001832 |
| naml | 0.776620 ± 0.000750 | 0.401439 ± 0.001136 |
| pamd | 0.766851 ± 0.010744 | 0.419870 ± 0.042921 |
| psrq | 0.771455 ± 0.005320 | 0.512716 ± 0.032672 |
| qarm | 0.775227 ± 0.001804 | 0.446220 ± 0.007287 |
| simcen | 0.756221 ± 0.003707 | 0.407645 ± 0.030151 |

### EB-NeRD

| Model | AUC ↑ (mean ± std) | LogLoss ↓ (mean ± std) |
|---|---:|---:|
| autoint | 0.769991 ± 0.002017 | 0.256667 ± 0.001036 |
| dcn | 0.770415 ± 0.000956 | 0.257339 ± 0.000456 |
| deepfm | 0.768070 ± 0.000971 | 0.259772 ± 0.000560 |
| diff_msin | 0.764184 ± 0.001955 | 0.264270 ± 0.002573 |
| din | 0.769162 ± 0.001312 | 0.260265 ± 0.001310 |
| dmf | 0.768385 ± 0.001389 | 0.265622 ± 0.003806 |
| dnn | 0.768546 ± 0.000994 | 0.261218 ± 0.001325 |
| em3 | 0.767380 ± 0.001923 | 0.261757 ± 0.003041 |
| gmmf | 0.766106 ± 0.003429 | 0.261111 ± 0.002891 |
| lmf | 0.763650 ± 0.001388 | 0.265818 ± 0.002480 |
| m3srec | 0.769934 ± 0.000500 | 0.261598 ± 0.000401 |
| make | 0.767937 ± 0.001755 | 0.268071 ± 0.002520 |
| marn | 0.760019 ± 0.002831 | 0.278603 ± 0.040688 |
| mb | 0.770734 ± 0.001286 | 0.256948 ± 0.002155 |
| mmmlp | 0.769615 ± 0.001338 | 0.266131 ± 0.004908 |
| mtfn | 0.712496 ± 0.001293 | 0.266070 ± 0.000822 |
| naml | 0.758331 ± 0.003007 | 0.264334 ± 0.004025 |
| pamd | 0.767653 ± 0.000939 | 0.259673 ± 0.002901 |
| psrq | 0.768982 ± 0.001615 | 0.261380 ± 0.002974 |
| qarm | 0.770242 ± 0.000760 | 0.258044 ± 0.001552 |
| simcen | 0.759884 ± 0.001956 | 0.260031 ± 0.001611 |

</details>


## Citation

If you use MMCTR-Bench in your research, please cite [our paper](https://doi.org/10.1145/3862868.3871586).

```bibtex
@inproceedings{hao2027mmctrbench,
  author    = {Kailiang Hao and Chaohua Yang and Xiongda Chen and Jintao Huang and Yonglin Wei and Dugang Liu and Xing Tang and Xiuqiang He and Zhong Ming},
  title     = {MMCTR-Bench: A Comprehensive and Diagnostic Benchmark for Multimodal Click-Through Rate Prediction},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD '27)},
  year      = {2027},
  doi       = {10.1145/3862868.3871586}
}
```

## Contact

If you have any issues or ideas, feel free to contact us (kailianghao12@gmail.com)


## License

Code and documentation use [Apache-2.0](LICENSE); datasets and checkpoints retain their providers' terms.
AI tools assisted with code development.
