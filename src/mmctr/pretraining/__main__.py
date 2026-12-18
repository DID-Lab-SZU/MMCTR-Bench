"""Explicitly pretrain an encoder or initialize a CTR run from one.

python -m mmctr.pretraining pretrain --model make --dataset tiktok --weights outputs/make.pt
python -m mmctr.pretraining finetune --model make --dataset tiktok --weights outputs/make.pt
"""

import argparse
from pathlib import Path
from typing import Optional, Sequence

from mmctr.config import load_dataset_catalog, load_model_config
from mmctr.data import create_data_loader
from mmctr.models import create_model
from mmctr.training.entrypoint import PROJECT_ROOT, Trainer
from mmctr.utils import helper

from . import load_pretrained, pretrain


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("pretrain", help="fit encoders on training interactions")
    tune = commands.add_parser("finetune", help="initialize CTR training with saved encoders")
    for command in (train, tune):
        command.add_argument("--model", required=True, choices=["make", "m3srec"])
        command.add_argument("--dataset", required=True)
        command.add_argument("--weights", type=Path, required=True)
        command.add_argument("--cuda", type=int, default=-1, help="CUDA index or -1 for CPU")
        command.add_argument("--seed", type=int, default=2025)
        command.add_argument(
            "--dataset-config", type=Path, default=PROJECT_ROOT / "configs/datasets/catalog.yaml"
        )
    train.add_argument("--epochs", type=int, default=2, help="epochs per pretraining stage")
    train.add_argument("--batch-size", type=int)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--temperature", type=float, default=0.07)
    train.add_argument("--max-batches", type=int, help="limit batches per epoch for smoke tests")
    tune.add_argument("--output-root", type=str)
    tune.add_argument("--validation-only", action="store_true")
    args = parser.parse_args(argv)
    if args.action == "finetune":
        trainer = Trainer(
            dataset_name=args.dataset,
            model_name=args.model,
            cuda=args.cuda,
            seed=args.seed,
            dataset_config_path=str(args.dataset_config),
            output_root=args.output_root,
        )
        try:
            load_pretrained(trainer.model, trainer.dataloader, args.weights)
        except Exception as error:
            trainer.run_context.finalize("failed", error=repr(error))
            raise
        trainer.run_context.update_metadata({"pretrained_encoder": str(args.weights.resolve())})
        trainer.run(evaluate_test=not args.validation_only)
        return
    config = load_model_config(PROJECT_ROOT / "configs/models", args.dataset, args.model)
    data = load_dataset_catalog(args.dataset_config, args.dataset, PROJECT_ROOT)[args.dataset]
    size = args.batch_size if args.batch_size is not None else config["training"]["batch_size"]
    if size < 2:
        parser.error("contrastive training requires --batch-size >= 2")
    helper.setup_seed(args.seed)
    model = create_model(args.model, config["model"], data).to(helper.get_device(args.cuda))
    loader = create_data_loader(args.dataset, data, size)
    pretrain(
        model,
        loader,
        args.weights,
        epochs=args.epochs,
        lr=args.lr,
        temperature=args.temperature,
        max_batches=args.max_batches,
    )
    print(f"Saved encoder to {args.weights}")


if __name__ == "__main__":
    main()
