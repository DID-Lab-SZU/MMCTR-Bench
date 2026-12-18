"""Check the dataset commands against the corresponding Python functions."""

import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mmctr.data.datasets.microlens import prepare_microlens
from mmctr.data.datasets.tiktok import prepare_tiktok


def _microlens(raw):
    pq.write_table(
        pa.table({"item_id": [1], "txt_emb_BERT": [[1.0]], "img_emb_CLIPRN50": [[2.0]]}),
        raw / "item_feature.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "user_id": list(range(1, 11)),
                "item_seq": [[1]] * 10,
                "item_id": [1] * 10,
                "label": [0, 1] * 5,
            }
        ),
        raw / "train.parquet",
    )


def _tiktok(raw):
    for index, split in enumerate(("train", "val", "test")):
        (raw / f"{split}.json").write_text(json.dumps({"0": [index]}))
    for name in ("image", "text", "audio"):
        np.save(raw / f"{name}_feat.npy", np.arange(9, dtype=np.float32)[:, None])


@pytest.mark.parametrize(
    "name,write_inputs,prepare",
    [("microlens", _microlens, prepare_microlens), ("tiktok", _tiktok, prepare_tiktok)],
)
def test_command_matches_python_api(name, write_inputs, prepare, tmp_path, monkeypatch, capsys):
    main = import_module(f"mmctr.data.datasets.{name}.__main__").main
    monkeypatch.chdir(tmp_path)
    raw = Path("data/raw") / name
    raw.mkdir(parents=True)
    write_inputs(raw)
    output = Path("data/processed") / name
    expected = prepare(raw, tmp_path / "reference")
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out)["fingerprint"] == expected.fingerprint
    assert json.loads((output / "manifest.json").read_text())["fingerprint"] == expected.fingerprint

    raw.rename("inputs")
    options = {"sequence_length": 2, "seed": 11}
    if name == "tiktok":
        options["negative_ratio"] = 1
    args = ["--raw-dir", "inputs", "--output-dir", "custom"]
    for key, value in options.items():
        args.extend(["--" + key.replace("_", "-"), str(value)])
    assert main(args) == 0
    custom = prepare(Path("inputs"), Path("custom"), **options)
    assert json.loads(capsys.readouterr().out)["fingerprint"] == custom.fingerprint
