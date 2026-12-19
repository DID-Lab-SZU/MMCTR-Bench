"""Measure model training and inference steps on a real dataset batch."""

from argparse import Namespace
from pathlib import Path
import json
from typing import Dict, Iterable

import torch

from mmctr.analysis.efficiency import EfficiencyProtocol, save_efficiency_report
from mmctr.config import load_dataset_catalog, load_model_config, runtime_defaults
from mmctr.core import Batch, ensure_model_output
from mmctr.data import ensure_canonical_loader, get_data_loader
from mmctr.models import create_model
from mmctr.models.common.registry import (
    create_model_from_artifacts,
    model_spec,
    resolve_model_config,
)
from mmctr.quantization.ensure import ensure_quantizers
from mmctr.training import AlternatingPhase, build_optimizer, build_phased_adam
from mmctr.utils import helper


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _first_batch(loader, split: str) -> Batch:
    try:
        batch = next(loader.iter_batches(split))
    except StopIteration as error:
        raise ValueError("dataset split {!r} has no batches".format(split)) from error
    if not isinstance(batch, Batch):
        raise ValueError("efficiency measurement requires canonical dataset batches")
    return batch


def _training_step(model, optimizer, batch: Batch, phases: Iterable[AlternatingPhase]) -> None:
    optimizer.zero_grad()
    output = ensure_model_output(model(batch))
    loss = torch.nn.functional.binary_cross_entropy_with_logits(output.logits, batch.labels)
    loss = loss + output.auxiliary_loss()
    loss.backward()
    optimizer.step()
    for phase in phases:
        optimizer.zero_grad()
        phase_loss = phase.objective(batch)
        phase_loss.backward()
        optimizer.step_phase(phase.name)


def _alternating_phases(model, training: Dict[str, object]):
    specification = model_spec(str(training["model_name"]))
    if specification.metadata.get("alternating_optimization") != "gmmf_gan":
        return build_optimizer(
            model,
            str(training["optim"]),
            float(training["lr"]),
            float(training["l2"]),
        ), ()

    optimizer = build_phased_adam(
        model.optimization_parameter_groups(),
        {
            "main": float(training["lr"]),
            "discriminator": model.discriminator_learning_rate,
            "generator": model.generator_learning_rate,
        },
        float(training["l2"]),
    )
    phases = (
        AlternatingPhase("discriminator", model.adversarial_start_epoch, model.discriminator_loss),
        AlternatingPhase("generator", model.adversarial_start_epoch, model.generator_loss),
    )
    return optimizer, phases


def run_efficiency(arguments: Namespace) -> int:
    """Build the requested model and save training and/or inference measurements."""
    if arguments.num_threads < 1:
        raise ValueError("num-threads must be positive")
    torch.set_num_threads(arguments.num_threads)
    helper.setup_seed(arguments.seed)
    protocol = EfficiencyProtocol(arguments.warmup_steps, arguments.measured_steps)

    dataset_name = arguments.dataset_name.lower()
    model_name = arguments.model_name.lower()
    catalog_path = arguments.dataset_config or PROJECT_ROOT / "configs/datasets/catalog.yaml"
    model_config_dir = arguments.model_config_dir or PROJECT_ROOT / "configs/models"
    data_config = load_dataset_catalog(
        catalog_path, dataset_name, project_root=PROJECT_ROOT
    )[dataset_name]
    parameters = load_model_config(model_config_dir, dataset_name, model_name)
    model_parameters = dict(parameters["model"], model_name=model_name)
    model_parameters = resolve_model_config(model_parameters, data_config)
    training = dict(parameters["training"], model_name=model_name)
    if arguments.batch_size is not None:
        if arguments.batch_size < 1:
            raise ValueError("batch-size must be positive")
        training["batch_size"] = arguments.batch_size

    device = helper.get_device(arguments.cuda)
    ensure_quantizers(dataset_name, [model_name], cuda=arguments.cuda)
    loader = ensure_canonical_loader(
        dataset_name,
        get_data_loader(dataset_name, data_config, int(training["batch_size"])),
    )
    inference_batch = None
    if arguments.mode in {"both", "inference"}:
        inference_batch = _first_batch(loader, arguments.inference_split).to(device)
    artifact_dir = Path(runtime_defaults(PROJECT_ROOT)["quantization_artifact_dir"])
    specification = model_spec(model_name)
    if specification.metadata.get("quantization_artifacts"):
        model = create_model_from_artifacts(
            model_name, model_parameters, data_config, artifact_dir
        )
    else:
        model = create_model(model_name, model_parameters, data_config)
    model.to(device)

    output = arguments.output or (
        PROJECT_ROOT
        / "outputs/analysis/efficiency"
        / dataset_name
        / model_name
    )
    output.mkdir(parents=True, exist_ok=True)
    results = {}

    if inference_batch is not None:
        model.eval()

        def inference_step():
            with torch.inference_mode():
                ensure_model_output(model(inference_batch))

        report = protocol.measure(
            step=inference_step,
            examples_per_step=inference_batch.batch_size,
            parameter_source=model,
            device=str(device),
        )
        path = output / "inference.json"
        save_efficiency_report(
            path,
            report,
            metadata={
                "dataset": dataset_name,
                "model": model_name,
                "mode": "inference",
                "split": arguments.inference_split,
            },
        )
        results["inference"] = report.to_dict()
        results["inference"]["report"] = str(path)

    if arguments.mode in {"both", "training"}:
        del inference_batch
        if device.type == "cuda":
            torch.cuda.empty_cache()
        train_batch = _first_batch(loader, "train").to(device)
        optimizer, phases = _alternating_phases(model, training)
        model.train()
        report = protocol.measure(
            step=lambda: _training_step(model, optimizer, train_batch, phases),
            examples_per_step=train_batch.batch_size,
            parameter_source=model,
            device=str(device),
        )
        path = output / "training.json"
        save_efficiency_report(
            path,
            report,
            metadata={
                "dataset": dataset_name,
                "model": model_name,
                "mode": "training",
                "split": "train",
            },
        )
        results["training"] = report.to_dict()
        results["training"]["report"] = str(path)

    print(
        json.dumps(
            {"dataset": dataset_name, "model": model_name, "results": results},
            indent=2,
            sort_keys=True,
        )
    )
    return 0
