"""Prepare MicroLens training arrays from interaction and item feature Parquet files."""

from typing import Optional, Sequence

from ..cli import preparation_parser, print_manifest
from .preprocessing import prepare_microlens


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = preparation_parser("microlens", __doc__)
    parser.add_argument("--sequence-length", type=int, default=5, help="History length")
    parser.add_argument("--seed", type=int, default=42, help="Random split seed")
    args = parser.parse_args(argv)
    print_manifest(prepare_microlens(**vars(args)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
