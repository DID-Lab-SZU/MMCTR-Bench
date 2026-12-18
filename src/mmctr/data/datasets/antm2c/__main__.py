"""Prepare AntM2C training arrays from the original CSV parts and image archive."""

import logging
from pathlib import Path
from typing import Optional, Sequence

from ..cli import preparation_parser, print_manifest
from .preprocessing import prepare_antm2c


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = preparation_parser("antm2c", __doc__)
    parser.add_argument(
        "--bert-dir", type=Path, help="Local BERT checkpoint (default: RAW_DIR/bert)"
    )
    parser.add_argument(
        "--clip-dir", type=Path, help="Local Chinese-CLIP checkpoint (default: RAW_DIR/clip)"
    )
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--batch-size", type=int, default=32, help="Encoder batch size")
    parser.add_argument("--shard-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=2025, help="Training shuffle seed")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    print_manifest(prepare_antm2c(**vars(args)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
