"""Prepare TikTok training arrays from the supplied splits and multimodal features."""

from typing import Optional, Sequence

from ..cli import preparation_parser, print_manifest
from .preprocessing import prepare_tiktok


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = preparation_parser("tiktok", __doc__)
    parser.add_argument("--sequence-length", type=int, default=5, help="History length")
    parser.add_argument("--negative-ratio", type=int, default=5, help="Negatives per positive")
    parser.add_argument("--seed", type=int, default=42, help="Negative sampling seed")
    args = parser.parse_args(argv)
    print_manifest(prepare_tiktok(**vars(args)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
