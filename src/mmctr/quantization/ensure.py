"""Check and prepare frozen quantizers before batch CTR training."""

import argparse
import fcntl
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Mapping, Optional, Sequence
from zipfile import BadZipFile

from mmctr.config import load_dataset_catalog, load_model_config, runtime_defaults
from mmctr.data import available_datasets
from mmctr.models import available_models

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def artifact_problem(model: str, config: Mapping, data: Mapping, root: Path) -> Optional[str]:
    """Return an artifact error, using the same checks as the CTR consumer."""
    from mmctr.core import ContractError
    from mmctr.quantization.artifacts import QuantizationArtifactError
    from mmctr.quantization.loading import load_model_quantization_dependencies

    try:
        load_model_quantization_dependencies(model, config, data, root)
    except (QuantizationArtifactError, ContractError, BadZipFile, EOFError) as error:
        return str(error)
    return None


def _missing_rq_modalities(config: Mapping, data: Mapping, root: Path) -> List[str]:
    """Return QARM modalities with missing or invalid codebook artifacts."""
    missing_modalities: List[str] = []
    for modality in data["use_mm_features"]:
        if modality == "id":
            continue
        problem = artifact_problem("qarm", config, dict(data, use_mm_features=[modality]), root)
        if problem:
            print("RQ/{} needs pretraining: {}".format(modality, problem), flush=True)
            missing_modalities.append(modality)
    return missing_modalities


def _validate_rq_settings(dataset: str, config: Mapping) -> None:
    """Reject codebook settings that would not match the consuming QARM model."""
    rq_config = load_model_config(PROJECT_ROOT / "configs/models", dataset, "rq")["model"]
    for key, default in (("n_levels", 3), ("codebook_size", 1024)):
        if int(config.get(key, default)) != int(rq_config.get(key, default)):
            raise ValueError("QARM and RQ {} must match in configs/models/{}".format(key, dataset))


def ensure_quantizers(
    dataset: str,
    models: Sequence[str],
    cuda: int = 0,
) -> None:
    """Reuse valid artifacts; fit and revalidate only required missing/invalid ones.

    Real preparation is serialized per dataset across batch launchers. A failed
    pretrainer or failed post-fit validation propagates before CTR workers start.
    """
    if dataset not in available_datasets():
        raise ValueError("unknown dataset: " + dataset)
    for model in models:
        if model not in available_models():
            raise ValueError("unknown model: " + model)
    required = [name for name in ("qarm", "psrq") if name in models]
    if not required:
        return
    data = load_dataset_catalog(
        PROJECT_ROOT / "configs/datasets/catalog.yaml", dataset, project_root=PROJECT_ROOT
    )[dataset]
    root = Path(runtime_defaults(PROJECT_ROOT)["quantization_artifact_dir"])
    parameters = {
        model: load_model_config(PROJECT_ROOT / "configs/models", dataset, model)["model"]
        for model in required
    }

    def prepare() -> None:
        for model in required:
            config = parameters[model]
            if model == "qarm":
                missing_modalities = _missing_rq_modalities(config, data, root)
                if not missing_modalities:
                    print("QARM quantizers ready; reusing existing artifacts.", flush=True)
                    continue
                _validate_rq_settings(dataset, config)
                module = "mmctr.quantization.rq_entrypoint"
                options = ["--modalities", *missing_modalities]
            else:
                problem = artifact_problem(model, config, data, root)
                if problem is None:
                    print("PSRQ quantizer ready; reusing existing artifact.", flush=True)
                    continue
                print("PSRQ needs pretraining: {}".format(problem), flush=True)
                module = "mmctr.quantization.psrq_entrypoint"
                options = ["--cuda", str(cuda)]
            command = [sys.executable, "-m", module, "--dataset-name", dataset, *options]
            print("Pretraining: " + shlex.join(command), flush=True)
            subprocess.run(command, cwd=str(PROJECT_ROOT), check=True)
            problem = artifact_problem(model, config, data, root)
            if problem:
                raise RuntimeError(
                    "{} pretraining did not produce usable artifacts: {}".format(model, problem)
                )
            print("{} quantizers ready after pretraining.".format(model.upper()), flush=True)

    root.mkdir(parents=True, exist_ok=True)
    with (root / (".prepare-" + dataset + ".lock")).open("a") as lock:
        # Hold the dataset preparation lock while checking and fitting required quantizers.
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare()


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-name", default="antm2c")
    parser.add_argument("--models", default="qarm,psrq")
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.num_threads < 1:
        parser.error("--num-threads must be positive")
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = str(args.num_threads)
    ensure_quantizers(
        dataset=args.dataset_name,
        models=args.models.split(","),
        cuda=args.cuda,
    )


if __name__ == "__main__":
    main()
