"""Compare one model/operator combination against an independently trained native control."""

from mmctr.analysis.common import execute, parser_for
from .operators import PAPER_FUSIONS


def main(argv=None):
    parser = parser_for(__doc__)
    parser.add_argument("--method", choices=PAPER_FUSIONS, required=True)
    parser.add_argument("--operator-config", help="optional fusion-only YAML settings")
    args = parser.parse_args(argv)
    from mmctr.config import load_yaml_mapping
    from .trainer import attach

    config = load_yaml_mapping(args.operator_config) if args.operator_config else {}
    execute(args, "fusion", {"method": args.method, "operator_config": config}, attach)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
