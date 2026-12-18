"""Small dataset manifests for configuration and mocked-loader tests."""

import json

from mmctr.data.manifest import DatasetManifest


def write_manifest(directory, name="tiktok", **overrides):
    fields = dict(
        name=name,
        storage_format="named-npy",
        sequence_length=3,
        padding_id=0,
        feature_dimensions={"text": 2, "image": 3},
    )
    fields.update(overrides)
    manifest = DatasetManifest(**fields)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manifest.json").write_text(json.dumps(manifest.to_dict()))
    return manifest
