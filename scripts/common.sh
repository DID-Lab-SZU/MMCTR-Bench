# Source this file for shared launcher setup.
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
dataset="antm2c"
gpu="0"
python_bin="${MMCTR_PYTHON:-}"
output_root="${MMCTR_OUTPUT_ROOT:-outputs}"
num_threads="${MMCTR_NUM_THREADS:-8}"
common_options="--dataset --python --num-threads -h --help"
parameter_options="--config --lr --l2 --dropout --optim --batch-size --max-epochs --early-stop-patience --seed --validation-only"
parameter_args=()

die() { printf 'error: %s\n' "$*" >&2; exit 2; }

# Each launcher parses its model and GPU-list options separately.
common_option() {
  [[ " $common_options " == *" $1 "* ]] || die "unknown option: $1"
  consumed=1
  case "$1" in
    --config|--lr|--l2|--dropout|--optim|--batch-size|--max-epochs|--early-stop-patience|--seed)
      (($# >= 2)) || die "$1 requires a value"
      if [[ "$1" == --config && "$2" != /* ]]; then
        parameter_args+=("$1" "$PWD/$2")
      else
        parameter_args+=("$1" "$2")
      fi
      consumed=2 ;;
    --validation-only) parameter_args+=("$1") ;;
    --dataset|--gpu|--python|--output-root|--num-threads)
      (($# >= 2)) || die "$1 requires a value"
      case "$1" in
        --dataset) dataset="$2" ;;
        --gpu) gpu="$2" ;;
        --python) python_bin="$2" ;;
        --output-root) output_root="$2" ;;
        --num-threads) num_threads="$2" ;;
      esac
      consumed=2 ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1" ;;
  esac
}

setup_runtime() {
  [[ "$gpu" =~ ^[0-9]+$ ]] || die "--gpu must be a non-negative integer"
  [[ "$num_threads" =~ ^[1-9][0-9]*$ ]] || die "--num-threads must be a positive integer"
  if [[ -z "$python_bin" ]]; then
    python_bin="$(command -v python || true)"
  elif [[ "$python_bin" != */* ]]; then
    python_bin="$(command -v "$python_bin" || true)"
  fi
  [[ -n "$python_bin" && -x "$python_bin" ]] || die \
    "Python was not found; activate bm or pass --python /absolute/path/to/python"
  # Resolve a relative interpreter before changing the working directory.
  python_bin="$(cd -- "$(dirname -- "$python_bin")" && pwd)/$(basename -- "$python_bin")"
  export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
  export TMPDIR="$project_root/.tmp"
  export OMP_NUM_THREADS="$num_threads" MKL_NUM_THREADS="$num_threads"
  export OPENBLAS_NUM_THREADS="$num_threads" NUMEXPR_NUM_THREADS="$num_threads"
  mkdir -p "$TMPDIR"
  cd "$project_root"
}

validate_name() {
  local kind="$1" value="$2" choices
  choices="$("$python_bin" -m mmctr.cli "list-${kind}s")"
  [[ $'\n'"$choices"$'\n' == *$'\n'"$value"$'\n'* ]] || die "unknown $kind: $value"
}

build_train_command() {
  command=("$python_bin" -m mmctr.cli train --dataset-name "$dataset"
    --model-name "$1" --cuda "$2" --output-root "$output_root" --num-threads "$num_threads"
    "${parameter_args[@]}")
}
