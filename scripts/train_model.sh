#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/train_model.sh [options]

Train one MMCTR model.

Options:
  --dataset NAME       Dataset registry name (default: antm2c)
  --model NAME         Model registry name (default: dnn)
  --gpu ID             CUDA device index (default: 0)
  --python PATH        Python interpreter (default: MMCTR_PYTHON or active environment)
  --output-root PATH   Run output root (default: outputs)
  --num-threads N      CPU thread count passed to mmctr (default: 8)
  --config PATH        YAML model/training overrides
  --lr N --l2 N        Learning rate and weight decay
  --dropout N          CTR model dropout
  --optim NAME         adam, adamw or sgd (model restrictions apply)
  --batch-size N       Training batch size
  --max-epochs N       Maximum training epochs
  --early-stop-patience N  Epochs without validation improvement
  --seed N             Random seed
  --validation-only    Train and validate without evaluating test
  -h, --help           Show this help

Unspecified parameters use configs/models/<dataset>/<model>.yaml.
EOF
}

source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
common_options+=" --gpu --output-root $parameter_options"
model="dnn"
while (($#)); do
  case "$1" in
    --model) (($# >= 2)) || die "--model requires a value"; model="$2"; shift 2 ;;
    *) common_option "$@"; shift "$consumed" ;;
  esac
done
setup_runtime
validate_name dataset "$dataset"
validate_name model "$model"
build_train_command "$model" "$gpu"
printf 'Starting %s/%s on cuda:%s\n' "$dataset" "$model" "$gpu"
exec "${command[@]}"
