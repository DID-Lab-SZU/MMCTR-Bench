"""Retrain one model at one missing-modality rate and compare with its complete-input control."""

from mmctr.analysis.common import MASK_RATES, execute, parser_for


def attach(trainer, setting):
    from .data import MissingModalityLoader

    trainer.dataloader = MissingModalityLoader(trainer.dataloader, **setting)
    return {
        "masking": "independent modalities; all splits; same instance target/history mask",
        "evaluation": "retrained under missing modalities",
    }


def main(argv=None):
    parser = parser_for(__doc__)
    parser.add_argument("--probability", type=float, choices=MASK_RATES, required=True)
    parser.add_argument("--mask-seed", type=int, default=2025)
    parser.add_argument("--modalities", nargs="+", help="default: all non-ID item modalities")
    args = parser.parse_args(argv)
    execute(
        args,
        "robustness",
        {
            "probability": args.probability,
            "mask_seed": args.mask_seed,
            "modalities": args.modalities,
        },
        attach,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
