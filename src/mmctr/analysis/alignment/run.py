"""Train with one manually specified alignment objective and weight."""

from mmctr.analysis.common import execute, parser_for
from mmctr.config.overrides import nonnegative_float

METHODS = ("kl", "infonce", "cosine", "mmd", "adv")


def attach(trainer, setting):
    from mmctr.core import ContractError
    from .features import AlignmentFeatures
    from .objectives import AlignmentObjective
    from .trainer import attach_alignment

    model = trainer.model
    names = getattr(model, "feature_names", ())
    if "id" not in names or len(names) < 2:
        raise ContractError("alignment requires ID and at least one non-ID modality")
    extract = AlignmentFeatures(model, trainer.data_config[trainer.dataset_name])
    method = {"infonce": "contrastive", "adv": "adversarial"}.get(
        setting["method"], setting["method"]
    )
    objective = AlignmentObjective(method, names, model.projection_dim, setting["weight"])
    attach_alignment(trainer, objective, extract)
    return {
        "interface": "candidate item ID and candidate modalities",
        "adversarial_generator": "swap ID and content labels" if method == "adversarial" else None,
        "auxiliary_projections": list(extract.projections),
        "native_backbone": "unchanged",
        "infonce_temperature": 0.07,
    }


def main(argv=None):
    parser = parser_for(__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument(
        "--weight",
        type=nonnegative_float,
        required=True,
        help="alignment loss weight (finite and >= 0)",
    )
    args = parser.parse_args(argv)
    execute(args, "alignment", {"method": args.method, "weight": args.weight}, attach)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
