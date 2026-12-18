"""Common paths and manifest output for dataset preparation commands."""

import argparse
import json
from pathlib import Path
from typing import Optional

from mmctr.data.manifest import DatasetManifest


def preparation_parser(dataset: str, description: Optional[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=f"python -m mmctr.data.datasets.{dataset}", description=description
    )
    raw = Path("data/raw") / dataset
    output = Path("data/processed") / dataset
    parser.add_argument("--raw-dir", type=Path, default=raw, help=f"Input files (default: {raw})")
    parser.add_argument(
        "--output-dir", type=Path, default=output, help=f"Training arrays (default: {output})"
    )
    return parser


def print_manifest(manifest: DatasetManifest) -> None:
    print(json.dumps(manifest.to_dict(), indent=2, sort_keys=True))
