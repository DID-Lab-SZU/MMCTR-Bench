import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from mmctr.config import load_dataset_catalog
from mmctr.core import ContractError
from mmctr.data.datasets.antm2c import RAW_REQUIRED_FIELDS
from mmctr.data.datasets.antm2c import preprocessing
from mmctr.data.datasets.antm2c.canonical import verify_canonical_dataset
from mmctr.data.registry import create_data_loader
from mmctr.models.common.registry import create_model
from tests.fixtures.manifests import write_manifest


class TextEncoder:
    def __init__(self, checkpoint, device):
        self.texts = []

    def encode(self, values):
        self.texts.extend(values)
        return np.repeat([[len(v)] for v in values], 768, axis=1)


class ImageEncoder:
    def __init__(self, checkpoint, device):
        pass

    def encode(self, values):
        return np.repeat([[image.getpixel((0, 0))[0]] for image in values], 512, axis=1)


@pytest.fixture
def raw(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    (root / "data").mkdir(parents=True)
    for name in ("bert", "clip"):
        (root / name).mkdir()
        (root / name / "config.json").write_text("{}")
    parts = [
        [("u", "a", "06 12:00:00", 0), ("u", "a", "01 01:00:00", 1)],
        [("u", "b", "03 00:00:00", 1), ("u", "a", "03 00:00:00", 1)],
        [("u", "c", "05 00:00:00", 1), ("v", "b", "04 01:00:00", 0)],
    ]
    for part, rows in enumerate(parts):
        with (root / "data" / f"antm2c_10m_part{part}").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(RAW_REQUIRED_FIELDS)
            for user, item, stamp, label in rows:
                writer.writerow(
                    [
                        user,
                        item,
                        "2023-08-" + stamp,
                        label,
                        "x" * (part + 1),
                        "",
                        "query",
                        "entity",
                        "title-" + item,
                        "2",
                    ]
                )
    with tarfile.open(root / "AntM2C_image.tar.gz", "w:gz") as archive:
        buf = io.BytesIO()
        Image.new("RGB", (2, 2), (12, 0, 0)).save(buf, "PNG")
        member = tarfile.TarInfo("AntM2C_image/b.png")
        member.size = buf.tell()
        buf.seek(0)
        archive.addfile(member, buf)
    monkeypatch.setattr(preprocessing, "BertPoolerEncoder", TextEncoder)
    monkeypatch.setattr(preprocessing, "ChineseClipImageEncoder", ImageEncoder)
    return root


def test_cli_defaults_prepare_training_arrays(raw, tmp_path, monkeypatch, capsys):
    from mmctr.data.datasets.antm2c.__main__ import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data/raw").mkdir(parents=True)
    raw.rename(tmp_path / "data/raw/antm2c")
    assert main([]) == 0
    manifest = verify_canonical_dataset(tmp_path / "data/processed/antm2c")
    assert manifest.metadata["source"] == "raw"
    assert json.loads(capsys.readouterr().out)["fingerprint"] == manifest.fingerprint


def test_registered_loader_shares_target_and_history_features(raw, tmp_path):
    output = tmp_path / "out"
    preprocessing.prepare_antm2c(raw, output)
    loader = create_data_loader("antm2c", {"data_dir": str(output)}, batch_size=4)
    targets = {}
    for split in ("train", "val", "test"):
        batch = next(loader.iter_batches(split))
        for row, item in enumerate(batch.item_features["id"].flatten().tolist()):
            targets[item] = batch.item_features["image"][row]
    assert batch.history_features["id"][0].tolist() == [0, 3, 4, 3, 5]
    assert not batch.history_features["image"][0, 0].any()
    for column, item in enumerate([3, 4, 3, 5], start=1):
        assert torch.equal(batch.history_features["image"][0, column], targets[item])


def test_context_order_and_model_backward_on_training_shards(raw, tmp_path):
    output = tmp_path / "out"
    preprocessing.prepare_antm2c(raw, output)
    loader = create_data_loader("antm2c", {"data_dir": str(output)}, batch_size=2)
    batch = next(loader.iter_batches("train"))
    fields = ("service_text", "query_text", "bill_text", "entity_text", "time_context")
    expected = torch.cat([batch.context_features[name] for name in fields], dim=-1)
    assert torch.equal(expected, batch.context_features["text"])
    model = create_model(
        "dnn_mm_seq",
        {"latent_dim": 4, "projection_dim": 4, "mlp_dims": [8], "dropout": 0.0},
        {
            "id_feature_num": 5,
            "use_mm_features": ["id", "image"],
            "mm_seq_dims": {"image": 512},
            "user_features": ["id", "text"],
            "user_features_dim": {"text": 3840},
        },
    )
    logits = model(batch).logits
    assert logits.shape == (2,)
    logits.sum().backward()


def test_text_encoding_batches_unique_strings_in_first_seen_order():
    encoder = TextEncoder(None, "cpu")
    encoded = preprocessing._text_features(["abc", "", "abc", "d"], encoder, batch_size=2)
    assert encoder.texts == ["abc", "", "d"]
    assert encoded[:, 0].tolist() == [3, 0, 3, 1]


def test_raw_preparation_feeds_registered_loader_and_reuses_output(raw, tmp_path, monkeypatch):
    output = tmp_path / "out"
    write_manifest(output, name="antm2c", storage_format="sharded-named-npy")
    result = preprocessing.prepare_antm2c(raw, output, batch_size=2, shard_size=2)
    assert result.fingerprint == verify_canonical_dataset(output).fingerprint
    assert result.metadata["missing_images"] == 2
    assert [result.splits[s].samples for s in ("train", "val", "test")] == [3, 2, 1]
    project = Path(__file__).resolve().parents[2]
    monkeypatch.setenv("MMCTR_ANTM2C_DATA_DIR", str(output))
    config = load_dataset_catalog(project / "configs/datasets/catalog.yaml", "antm2c", project)[
        "antm2c"
    ]
    assert config["min_item_id"] == 3 and config["id_feature_num"] == 5
    loader = create_data_loader("antm2c", config, batch_size=2)
    rows = {}
    for split in ("train", "val", "test"):
        for batch in loader.iter_batches(split):
            for i, key in enumerate(batch.metadata["event_id"].tolist()):
                rows[tuple(key)] = batch.history_features["id"][i].tolist()
                assert batch.context_features["bill_text"][i, 0].item() == key[0] + 1
                assert batch.context_features["text"].shape[1] == 3840
    assert rows[(0, 1)] == rows[(2, 1)] == [0] * 5
    assert rows[(1, 0)] == rows[(1, 1)] == [0, 0, 0, 0, 3]
    assert rows[(2, 0)] == [0, 0, 3, 4, 3]
    assert rows[(0, 0)] == [0, 3, 4, 3, 5]
    assert loader.get_multi_modal()["image"][:, 0].tolist() == [0, 0, 12, 0]
    assert loader.get_multi_modal()["text"][:, 0].tolist() == [0, 7, 7, 7]
    monkeypatch.setattr(preprocessing, "BertPoolerEncoder", lambda *args: pytest.fail("reloaded"))
    reused = preprocessing.prepare_antm2c(raw, output, batch_size=2, shard_size=2)
    assert reused.fingerprint == result.fingerprint
    (raw / "bert/config.json").write_text('{"changed":true}')
    with pytest.raises(ContractError, match="different"):
        preprocessing.prepare_antm2c(raw, output, batch_size=2, shard_size=2)


def test_manifest_detects_item_changes_even_if_layout_matches(raw, tmp_path):
    output = tmp_path / "out"
    preprocessing.prepare_antm2c(raw, output)
    path = output / "items/features/text.npy"
    text = np.load(path)
    text[1, 0] += 1
    np.save(path, text)
    layout_path = output / "layout.json"
    layout = json.loads(layout_path.read_text())
    layout["item_features"]["text"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    layout_path.write_text(json.dumps(layout))
    with pytest.raises(ContractError, match="item feature hash"):
        verify_canonical_dataset(output)


def test_damaged_and_missing_labels_are_rejected(raw, tmp_path):
    output = tmp_path / "out"
    preprocessing.prepare_antm2c(raw, output)
    path = output / "splits/train/shard-000000/labels.npy"
    labels = np.load(path)
    labels[0] = 1 - labels[0]
    np.save(path, labels)
    with pytest.raises(ContractError, match="shard hash mismatch"):
        verify_canonical_dataset(output)

    path.unlink()
    with pytest.raises(ContractError, match="labels.npy"):
        preprocessing.prepare_antm2c(raw, output)


def test_interrupted_encode_resumes_from_completed_shard(raw, tmp_path, monkeypatch):
    output = tmp_path / "out"
    original = preprocessing._write_shard
    written = []

    def interrupt(*args, **kwargs):
        if written:
            raise RuntimeError("stopped")
        result = original(*args, **kwargs)
        written.append(result["path"])
        return result

    monkeypatch.setattr(preprocessing, "_write_shard", interrupt)
    with pytest.raises(RuntimeError, match="stopped"):
        preprocessing.prepare_antm2c(raw, output, shard_size=2)
    assert not output.exists()
    with pytest.raises(ContractError, match="different"):
        preprocessing.prepare_antm2c(raw, output, shard_size=3)

    spool = tmp_path / "out.raw.incomplete/val.jsonl"
    original_events = spool.read_bytes()
    spool.write_bytes(original_events.replace(b"query", b"other"))
    with pytest.raises(ContractError, match="index changed"):
        preprocessing.prepare_antm2c(raw, output, shard_size=2)
    spool.write_bytes(original_events)

    def checked(*args, **kwargs):
        result = original(*args, **kwargs)
        assert result["path"] not in written
        return result

    monkeypatch.setattr(preprocessing, "_write_shard", checked)
    preprocessing.prepare_antm2c(raw, output, shard_size=2)
    assert verify_canonical_dataset(output).splits["train"].samples == 3


def test_requires_all_raw_parts(raw, tmp_path):
    (raw / "data/antm2c_10m_part1").unlink()
    with pytest.raises(ContractError, match="part1"):
        preprocessing.prepare_antm2c(raw, tmp_path / "out")


def test_preserves_existing_training_data(raw, tmp_path):
    output = tmp_path / "out"
    write_manifest(output, name="antm2c", storage_format="sharded-named-npy")
    (output / "layout.json").write_text("{}")
    with pytest.raises(ContractError, match="different source"):
        preprocessing.prepare_antm2c(raw, output)
    assert (output / "layout.json").read_text() == "{}"


def test_rejects_unrelated_image_archive(raw, tmp_path):
    with tarfile.open(raw / "AntM2C_image.tar.gz", "w:gz") as archive:
        archive.addfile(tarfile.TarInfo("AntM2C_image/unknown.png"))
    with pytest.raises(ContractError, match="no PNG"):
        preprocessing.prepare_antm2c(raw, tmp_path / "out")


@pytest.mark.parametrize("include_valid", [True, False])
def test_unreadable_images_keep_zero_rows_without_warnings(
    raw, tmp_path, caplog, recwarn, include_valid
):
    buf = io.BytesIO()
    Image.new("RGB", (128, 128), (23, 0, 0)).save(buf, "PNG")
    png = buf.getvalue()
    members = [("a", png[: len(png) // 2]), ("b", b"invalid")]
    if include_valid:
        members.insert(1, ("c", png))
    with tarfile.open(raw / "AntM2C_image.tar.gz", "w:gz") as archive:
        for item, payload in members:
            member = tarfile.TarInfo(f"AntM2C_image/{item}.png")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))

    output = tmp_path / "out"
    manifest = preprocessing.prepare_antm2c(raw, output, batch_size=2)
    assert not caplog.records
    assert not recwarn
    assert manifest.metadata["missing_images"] == (2 if include_valid else 3)
    assert sum(split.samples for split in manifest.splits.values()) == 6
    images = np.load(output / "items/features/image.npy")
    assert not images[:3].any()
    assert np.all(images[3] == (23 if include_valid else 0))


def test_corrupt_archive_still_fails(raw, tmp_path):
    (raw / "AntM2C_image.tar.gz").write_bytes(b"not a gzip archive")
    with pytest.raises(tarfile.ReadError):
        preprocessing.prepare_antm2c(raw, tmp_path / "out")


def test_keeps_last_five_clicks_across_parts(raw, tmp_path):
    with (raw / "data/antm2c_10m_part2").open("a", newline="") as stream:
        for i in range(3):
            stamp = f"2023-08-05 00:00:0{i + 1}"
            csv.writer(stream).writerow(["u", str(i), stamp, 1, "", "", "", "", "", "1"])
    preprocessing._index_events(sorted((raw / "data").iterdir()), tmp_path)
    histories = np.load(tmp_path / "history.npy")
    assert histories[0].tolist() == [1, 3, 4, 5, 6]
