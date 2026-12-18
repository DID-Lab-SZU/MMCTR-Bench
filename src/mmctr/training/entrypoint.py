"""Build a training run from dataset/model settings and manage its lifecycle."""

import argparse
import os
import warnings
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch

from mmctr.cli.app import add_train_arguments, dispatch
from mmctr.config import (
    MODEL_TRAINING_KEYS,
    load_dataset_catalog,
    load_model_config,
    resolve_training_config,
)
from mmctr.core import RunResult
from mmctr.data import ensure_canonical_loader, get_data_loader
from mmctr.models.common.registry import (
    create_model,
    create_model_from_artifacts,
    model_spec,
    resolve_model_config,
)
from mmctr.training import (
    AlternatingPhase,
    CheckpointManager,
    TrainingEngine,
    build_optimizer,
    build_phased_adam,
)
from mmctr.utils import helper
from mmctr.utils.run_context import create_run_context

PROJECT_ROOT = Path(__file__).resolve().parents[3]


class Trainer:
    """Resolve configuration, assemble the runtime, and record each run's result."""

    def __init__(
        self,
        dataset_name: str = "antm2c",
        model_name: str = "dnn",
        cuda: Optional[int] = None,
        output_root: Optional[str] = None,
        seed: Optional[int] = None,
        save_checkpoints: bool = True,
        dataset_config_path: Optional[str] = None,
        model_overrides: Optional[Mapping] = None,
        training_overrides: Optional[Mapping] = None,
        model_config_dir: Optional[Path] = None,
        validate_model_data: bool = False,
        run_parent: Optional[Path] = None,
    ) -> None:
        requested_model_name = str(model_name).lower()
        specification = model_spec(requested_model_name)
        self.model_name = specification.name
        self.dataset_name = str(dataset_name).lower()

        dataset_config = load_dataset_catalog(
            dataset_config_path or PROJECT_ROOT / "configs/datasets/catalog.yaml",
            self.dataset_name,
            project_root=PROJECT_ROOT,
        )[self.dataset_name]
        parameters = load_model_config(
            model_config_dir or PROJECT_ROOT / "configs/models",
            self.dataset_name,
            self.model_name,
            dataset_config["fingerprint"] if validate_model_data else None,
        )
        training_overrides = {**parameters["training"], **(training_overrides or {})}
        model_parameters = self._apply_model_overrides(
            parameters["model"],
            model_overrides,
            uses_quantization=bool(specification.metadata.get("quantization_artifacts")),
        )
        self.model_config = resolve_model_config(model_parameters, dataset_config)
        self.data_config = {self.dataset_name: dataset_config}
        if set(training_overrides) - MODEL_TRAINING_KEYS:
            raise ValueError("unsupported training override")
        runtime = dict(training_overrides)
        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
                raise ValueError("seed must be an integer in [0, 2**32)")
            runtime["seed"] = seed
        if cuda is not None:
            runtime["cuda"] = cuda
        if output_root or os.environ.get("MMCTR_OUTPUT_ROOT"):
            runtime["output_root"] = output_root or os.environ["MMCTR_OUTPUT_ROOT"]
        self.train_config = resolve_training_config(runtime, PROJECT_ROOT).to_dict()
        quantization_artifact_dir = self.train_config["quantization_artifact_dir"]
        experiment_config = {
            "model": self.model_config,
            "data": self.data_config[self.dataset_name],
            "train": self.train_config,
        }
        self.run_context = create_run_context(
            output_root=self.train_config["output_root"],
            experiment_name="training",
            run_parent=run_parent,
            dataset=self.dataset_name,
            model=self.model_name,
            resolved_config=experiment_config,
            repository_root=PROJECT_ROOT,
            metadata={
                "checkpoint_policy": "disk" if save_checkpoints else "memory_best_only",
                "seed": self.train_config.get("seed"),
                "parameter_selection": parameters["selection"],
                "parameter_data_fingerprint": parameters.get("data_fingerprint"),
                "parameter_data_match": (
                    parameters["data_fingerprint"] == dataset_config["fingerprint"]
                    if parameters.get("data_fingerprint")
                    else None
                ),
                "strict_parameter_data": validate_model_data,
                "requested_cuda": self.train_config.get("cuda"),
                "data_fingerprint": self.data_config[self.dataset_name].get(
                    "fingerprint", "unknown"
                ),
            },
        )
        experiment_config["run"] = self.run_context.runtime_config()
        self.run_context.write_resolved_config(experiment_config)
        try:
            source_loader = get_data_loader(
                self.dataset_name,
                self.data_config[self.dataset_name],
                self.train_config["batch_size"],
            )
            self.logger = helper.get_logger(
                f"{self.model_name}.{self.run_context.run_id}",
                str(self.run_context.root_dir),
                filename="run.log",
            )
            if (
                parameters.get("data_fingerprint")
                and parameters["data_fingerprint"] != dataset_config["fingerprint"]
            ):
                self.logger.info(
                    "Reusing hyperparameters selected on another manifest; "
                    "original selection and current data fingerprints are recorded separately."
                )
            self.runtime_kind = "canonical"
            helper.setup_seed(self.train_config["seed"])
            self.dataloader = ensure_canonical_loader(self.dataset_name, source_loader)
            if specification.metadata.get("quantization_artifacts"):
                self.model = create_model_from_artifacts(
                    self.model_name,
                    self.model_config,
                    self.data_config[self.dataset_name],
                    quantization_artifact_dir,
                )
            else:
                self.model = create_model(
                    self.model_name,
                    self.model_config,
                    self.data_config[self.dataset_name],
                )
            device = helper.get_device(self.train_config["cuda"])
            optimizer, alternating_phases = self._create_optimizer(
                use_gan_phases=specification.metadata.get("alternating_optimization") == "gmmf_gan",
            )
            self.engine = TrainingEngine(
                self.model,
                optimizer,
                device,
                CheckpointManager(self.run_context.checkpoints_dir, persist=save_checkpoints),
                logger=self.logger,
                metric_writer=self.run_context.append_metrics,
                alternating_phases=alternating_phases,
            )
            self.run_context.update_metadata(
                {
                    "device": str(device),
                    "runtime_kind": self.runtime_kind,
                    "algorithm_version": getattr(self.model, "algorithm_version", "native"),
                }
            )

            self.logger.info(f"run_id={self.run_context.run_id}")
            self.logger.info(f"run_dir={self.run_context.root_dir}")
            self.logger.info(self.model_config)
        except BaseException as error:
            self.run_context.finalize("failed", error=repr(error))
            raise

    def _apply_model_overrides(
        self,
        parameters: Mapping,
        overrides: Optional[Mapping],
        *,
        uses_quantization: bool,
    ) -> Dict[str, Any]:
        """Merge run overrides while preserving the frozen quantizer's settings."""
        model_config = dict(parameters)
        if self.model_name == "psrq":
            # Save this before CTR parameters override dropout.
            dataset_parameters = model_config.get(self.dataset_name, model_config)
            quantizer_dropout = dataset_parameters.get(
                "quantizer_dropout", dataset_parameters.get("dropout", 0.0)
            )
            model_config.setdefault("quantizer_dropout", quantizer_dropout)
            if self.dataset_name in model_config:
                model_config[self.dataset_name] = dict(
                    dataset_parameters, quantizer_dropout=quantizer_dropout
                )

        if overrides:
            if "model_name" in overrides:
                raise ValueError("model_name cannot be a model override")
            model_config.update(overrides)
            if uses_quantization and isinstance(model_config.get(self.dataset_name), Mapping):
                shared_overrides = dict(overrides)
                dataset_overrides = shared_overrides.pop(self.dataset_name, {})
                model_config[self.dataset_name] = {
                    **model_config[self.dataset_name],
                    **shared_overrides,
                    **dataset_overrides,
                }
        unused = {
            "naml": ("mlp_dims", "dropout", "batch_norm"),
            "simcen": ("mlp_dims",),
            "gmmf": ("l2",),
        }
        for key in unused.get(self.model_name, ()):
            if key in model_config:
                warnings.warn(f"{self.model_name} ignores model.{key}", UserWarning, stacklevel=2)
                del model_config[key]
        model_config["model_name"] = self.model_name
        return model_config

    def _create_optimizer(
        self, *, use_gan_phases: bool
    ) -> Tuple[torch.optim.Optimizer, Tuple[AlternatingPhase, ...]]:
        """Build the optimizer and any model-specific alternating update phases."""

        if not use_gan_phases:
            optimizer = build_optimizer(
                self.model,
                self.train_config["optim"],
                self.train_config["lr"],
                self.train_config["l2"],
            )
            return optimizer, ()

        optimizer = build_phased_adam(
            self.model.optimization_parameter_groups(),
            {
                "main": self.train_config["lr"],
                "discriminator": self.model.discriminator_learning_rate,
                "generator": self.model.generator_learning_rate,
            },
            self.train_config["l2"],
        )
        # GMMF updates these phases after the main CTR step, in this order.
        phases = (
            AlternatingPhase(
                "discriminator",
                self.model.adversarial_start_epoch,
                self.model.discriminator_loss,
            ),
            AlternatingPhase(
                "generator",
                self.model.adversarial_start_epoch,
                self.model.generator_loss,
            ),
        )
        return optimizer, phases

    def evaluate_final(self, epoch: int) -> RunResult:
        """Evaluate test once, after the caller has frozen model selection."""
        if getattr(self, "_test_evaluated", False):
            raise RuntimeError("final test has already been evaluated for this run")
        self._test_evaluated = True
        evaluation = self.engine.evaluate(self.dataloader, "test", epoch)
        if evaluation.metrics is None:
            raise RuntimeError("test metrics were not produced")
        metrics = {"test_auc": evaluation.metrics.auc, "test_loss": evaluation.metrics.log_loss}
        return RunResult(
            self.run_context.run_id,
            "completed",
            metrics,
            artifact_dir=self.run_context.root_dir,
        )

    def run(self, evaluate_test: bool = True) -> RunResult:
        """Fit on train, select on validation, and optionally evaluate test once."""

        try:
            fit_result = self.engine.fit(
                self.dataloader,
                self.train_config["max_epochs"],
                self.train_config["early_stop_patience"],
                self.run_context.run_id,
                self.run_context.root_dir,
            )
            summary = dict(fit_result.metrics)
            if evaluate_test:
                final = self.evaluate_final(int(fit_result.metrics["best_epoch"]))
                summary.update(final.metrics)
            else:
                validation = self.engine.evaluate(
                    self.dataloader, "val", int(fit_result.metrics["best_epoch"])
                )
                if validation.metrics is None:
                    raise RuntimeError("validation metrics were not produced")
                summary.update(
                    val_auc=validation.metrics.auc, val_log_loss=validation.metrics.log_loss
                )
            self.run_context.finalize("completed", summary=summary)
            return RunResult(
                self.run_context.run_id,
                "completed",
                summary,
                artifact_dir=self.run_context.root_dir,
            )
        except BaseException as error:
            self.run_context.finalize("failed", error=repr(error))
            raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train an MMCTR model")
    add_train_arguments(parser)
    # Direct invocations inherit the caller's thread settings.
    parser.set_defaults(num_threads=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    return dispatch(build_parser(), argv)


if __name__ == "__main__":
    raise SystemExit(main())
