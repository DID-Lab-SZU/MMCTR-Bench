"""Cold-start experiments on AntM2C or EB-NeRD; TikTok/MicroLens are excluded."""

from functools import partial
from mmctr.analysis.common import execute, parser_for

COLD_DATASETS = ("antm2c", "ebnerd")


def evaluate(trainer, epoch, regimes):
    from mmctr.core import ContractError, RunResult
    from mmctr.analysis.comparison import compare_auc
    from .data import PaperColdStartLoader, reserve_oov_embeddings
    from .prepare import COLD_PROTOCOL, build_cold_populations, support_basis, training_exposure

    if trainer.dataset_name not in COLD_DATASETS:
        raise ContractError(
            "cold-start experiments only support antm2c/ebnerd; "
            "tiktok/microlens are excluded due to sparse positives and sampled negatives"
        )
    if getattr(trainer, "_test_evaluated", False):
        raise ContractError("cold-start final evaluation already performed")
    trainer._test_evaluated = True
    root = trainer.data_config[trainer.dataset_name]["data_dir"]
    exposure = training_exposure(root)
    _, seen, offset = exposure
    oov_ids = reserve_oov_embeddings(trainer.model)

    def metrics(selection):
        loader = PaperColdStartLoader(trainer.dataloader, selection, seen, offset, oov_ids)
        result = trainer.engine.evaluate(loader, "test", epoch)
        if result.metrics is None:
            raise ContractError("cold-start test metrics missing")
        return result.metrics

    full = metrics(None)
    values = {"test_full_auc": full.auc, "test_full_loss": full.log_loss}
    populations = {}
    for regime in regimes:
        masks, summaries = build_cold_populations(
            root, "union", regime, exposure=exposure, splits=("test",)
        )
        population = summaries["test"]
        subset = metrics(masks["test"]) if population["auc_evaluable"] else None
        if subset is not None:
            values.update(
                {"test_" + regime + "_auc": subset.auc, "test_" + regime + "_loss": subset.log_loss}
            )
        populations[regime] = {
            "population": population,
            "comparison": compare_auc(subset.auc if subset else None, full.auc),
            "test_log_loss": subset.log_loss if subset else None,
        }
    return RunResult(
        trainer.run_context.run_id,
        "completed",
        values,
        artifact_dir=trainer.run_context.root_dir,
        metadata={
            "cold_protocol": COLD_PROTOCOL,
            "support_basis": support_basis(root),
            "populations": populations,
            "oov_policy": "distinct zero user/item rows; non-ID features retained",
        },
    )


def main(argv=None):
    parser = parser_for(__doc__, datasets=COLD_DATASETS)
    parser.add_argument("--regime", choices=("few", "zero", "both"), default="both")
    args = parser.parse_args(argv)
    regimes = ("few", "zero") if args.regime == "both" else (args.regime,)
    execute(
        args,
        "cold_start",
        {"regimes": list(regimes)},
        final_evaluator=partial(evaluate, regimes=regimes),
        paired=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
