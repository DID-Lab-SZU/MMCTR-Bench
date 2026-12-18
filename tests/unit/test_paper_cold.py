import numpy as np
import torch

from mmctr.analysis.cold_start.prepare import build_cold_populations


def write_arrays(root):
    for split, users, items in (
        ("train", [1, 1, 1, 1, 1, 2], [11, 11, 11, 11, 11, 12]),
        ("val", [1, 3, 1, 4], [13, 11, 14, 14]),
        ("test", [1, 3, 1, 4], [13, 11, 14, 14]),
    ):
        path = root / "splits" / split
        path.mkdir(parents=True)
        for field, value in {
            "user_ids": users,
            "item_ids": items,
            "labels": [0, 1, 0, 1][: len(users)] if split != "train" else [0, 0, 0, 0, 1, 1],
            "history_item_ids": [[13, 0]] * len(users),
        }.items():
            np.save(path / (field + ".npy"), np.array(value, dtype=np.int64))


def test_zero_shot_excludes_items_seen_in_train_history(tmp_path):
    write_arrays(tmp_path)
    masks, _ = build_cold_populations(tmp_path, "union", "zero")
    assert masks["test"].tolist() == [False, True, True, True]
    few, _ = build_cold_populations(tmp_path, "union", "few")
    assert few["test"].tolist() == [False, False, False, False]


def test_paper_loader_keeps_full_validation_and_maps_shared_oov_after_selection(tmp_path):
    from mmctr.analysis.cold_start.data import PaperColdStartLoader, reserve_oov_embeddings
    from mmctr.analysis.cold_start.prepare import training_exposure
    from mmctr.models.common.registry import create_model
    from tests.unit.test_canonical_complex_sequence import configs, make_batch

    write_arrays(tmp_path)
    _, seen, offset = training_exposure(tmp_path)
    batch = make_batch()
    # User 1 seen, user 3 unseen; target 13 seen via history, 14 unseen.
    from dataclasses import replace

    batch = replace(
        batch,
        user_features={"id": torch.tensor([[1], [3]])},
        item_features={**batch.item_features, "id": torch.tensor([[13], [14]])},
        history_features={**batch.history_features, "id": torch.tensor([[13, 0], [14, 11]])},
    )

    class Source:
        def iter_batches(self, split):
            yield batch

    model_config, data_config = configs()
    model = create_model("dmf", model_config, data_config)
    original_size = model.embedding.embedding.shape[0]
    oov = reserve_oov_embeddings(model)
    assert oov == (original_size, original_size + 1)
    loader = PaperColdStartLoader(Source(), np.array([True, True]), seen, offset, oov)
    assert next(loader.iter_batches("train")) is batch
    assert next(loader.iter_batches("val")) is batch
    result = next(loader.iter_batches("test"))
    assert result.user_features["id"].tolist() == [[1], [oov[0]]]
    assert result.item_features["id"].tolist() == [[13], [oov[1]]]
    assert result.history_features["id"].tolist() == [[13, 0], [oov[1], 11]]
    assert torch.equal(result.item_features["text"], batch.item_features["text"])
    assert torch.equal(result.history_mask, batch.history_mask)
    assert torch.isfinite(model(result).logits).all()
    assert batch.item_features["id"].tolist() == [[13], [14]]


def test_sampled_negatives_do_not_change_cold_populations(tmp_path):
    import json

    from mmctr.analysis.cold_start.prepare import support_basis, training_exposure

    # Item 12 and user 2 occur only as sampled negatives; item 13 is history-only.
    for name in ("tiktok", "microlens", "antm2c", "ebnerd"):
        root = tmp_path / name
        write_arrays(root)
        (root / "manifest.json").write_text(json.dumps({"name": name}))
        train = root / "splits/train"
        np.save(train / "labels.npy", np.array([1, 0, 0, 0, 0, 0]))
        for split in ("val", "test"):
            target = root / "splits" / split
            np.save(target / "user_ids.npy", np.array([1, 1, 2, 1]))
            np.save(target / "item_ids.npy", np.array([11, 12, 11, 13]))
        counts, seen, _ = training_exposure(root)
        few, _ = build_cold_populations(root, "union", "few")
        zero, _ = build_cold_populations(root, "union", "zero")
        sampled = name in ("tiktok", "microlens")
        assert support_basis(root) == ("train_positive_rows" if sampled else "train_candidate_rows")
        assert counts["user_ids"][1] == (1 if sampled else 5)
        assert bool(seen["item_ids"][12]) is (not sampled)
        assert seen["item_ids"][13]  # Actual history remains part of the graph.
        assert few["test"].tolist() == (
            [True, False, False, False] if sampled else [False, True, True, False]
        )
        assert zero["test"].tolist() == ([False, True, True, False] if sampled else [False] * 4)
        if sampled:
            for field in ("user_ids", "item_ids", "labels", "history_item_ids"):
                path = train / (field + ".npy")
                values = np.load(path)
                np.save(path, np.concatenate([values, np.repeat(values[1:2], 20, axis=0)]))
            after, _ = build_cold_populations(root, "union", "few")
            after_zero, _ = build_cold_populations(root, "union", "zero")
            assert np.array_equal(after["test"], few["test"])
            assert np.array_equal(after_zero["test"], zero["test"])


def test_positive_split_user_is_zero_shot_and_few_can_be_single_class(tmp_path):
    import json

    root = tmp_path
    write_arrays(root)
    (root / "manifest.json").write_text(json.dumps({"name": "microlens"}))
    train = root / "splits/train"
    np.save(train / "user_ids.npy", np.array([1, 2]))
    np.save(train / "item_ids.npy", np.array([11, 12]))
    np.save(train / "labels.npy", np.array([1, 0]))
    np.save(train / "history_item_ids.npy", np.zeros((2, 2), dtype=int))
    for split in ("val", "test"):
        target = root / "splits" / split
        np.save(target / "user_ids.npy", np.array([1, 2]))
        np.save(target / "item_ids.npy", np.array([11, 11]))
        np.save(target / "labels.npy", np.array([0, 1]))
    _, few = build_cold_populations(root, "union", "few")
    assert few["test"]["reason"] == "single_class"
    assert not few["test"]["auc_evaluable"]
    assert few["test"]["positives"] == 0
    _, zero = build_cold_populations(root, "union", "zero")
    assert zero["test"]["positives"] == 1


def test_cold_experiment_dataset_scope(monkeypatch, capsys):
    from types import SimpleNamespace

    import pytest

    from mmctr.analysis.cold_start import run
    from mmctr.analysis.common import parser_for
    from mmctr.core import ContractError

    dispatched = []
    monkeypatch.setattr(run, "execute", lambda args, *a, **kw: dispatched.append(args.dataset))
    for name in ("tiktok", "microlens"):
        with pytest.raises(SystemExit) as error:
            run.main(["--model", "dmf", "--dataset", name])
        assert error.value.code == 2
        assert not dispatched
        assert "invalid choice" in capsys.readouterr().err
        trainer = SimpleNamespace(dataset_name=name)
        with pytest.raises(ContractError, match="only support antm2c/ebnerd"):
            run.evaluate(trainer, 0, ("few", "zero"))
        assert not hasattr(trainer, "_test_evaluated")
        # Other analysis families retain the default four-dataset parser.
        assert parser_for("other").parse_args(["--model", "dmf", "--dataset", name]).dataset == name
    for name in ("antm2c", "ebnerd"):
        assert run.main(["--model", "dmf", "--dataset", name]) == 0
    assert dispatched == ["antm2c", "ebnerd"]
