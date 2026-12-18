import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "src"


class CliIntegrationTest(unittest.TestCase):
    def _run(self, *arguments):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(SOURCE_ROOT)
        with tempfile.TemporaryDirectory() as temporary_directory:
            return subprocess.run(
                [sys.executable, "-m", "mmctr.cli"] + list(arguments),
                cwd=temporary_directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
            )

    def test_root_and_train_help_are_available(self):
        root = self._run("--help")
        train = self._run("train", "--help")

        self.assertEqual(root.returncode, 0, msg=root.stderr)
        self.assertIn("validate-config", root.stdout)
        self.assertIn("list-models", root.stdout)
        self.assertIn("list-quantizers", root.stdout)
        self.assertEqual(train.returncode, 0, msg=train.stderr)
        self.assertIn("--dataset-config", train.stdout)
        self.assertNotIn("tensorflow", (root.stderr + train.stderr).lower())

    def test_list_commands_are_deterministic(self):
        models = self._run("list-models")
        datasets = self._run("list-datasets")
        quantizers = self._run("list-quantizers")

        self.assertEqual(models.returncode, 0, msg=models.stderr)
        self.assertEqual(datasets.returncode, 0, msg=datasets.stderr)
        self.assertEqual(quantizers.returncode, 0, msg=quantizers.stderr)
        model_names = models.stdout.splitlines()
        dataset_names = datasets.stdout.splitlines()
        quantizer_names = quantizers.stdout.splitlines()
        self.assertEqual(model_names, sorted(model_names))
        self.assertIn("dnn", model_names)
        self.assertIn("psrq", model_names)
        self.assertNotIn("mcca", model_names)
        self.assertEqual(dataset_names, ["antm2c", "ebnerd", "microlens", "tiktok"])
        self.assertEqual(quantizer_names, ["psrq", "rq"])
        self.assertNotIn(
            "tensorflow", (models.stderr + datasets.stderr + quantizers.stderr).lower()
        )

    def test_validate_config_outputs_resolved_json(self):
        result = self._run(
            "validate-config",
            "--config",
            str(REPOSITORY_ROOT / "configs/models/antm2c/dnn.yaml"),
        )

        self.assertEqual(result.returncode, 0, msg=result.stderr)
        resolved = json.loads(result.stdout)
        self.assertEqual(resolved["optim"], "adam")
        self.assertTrue(Path(resolved["output_root"]).is_absolute())

    def test_cli_and_catalog_imports_do_not_load_training_frameworks(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(SOURCE_ROOT)
        source = (
            "import sys\n"
            "import mmctr.cli\n"
            "import mmctr.models\n"
            "import mmctr.data\n"
            "import mmctr.quantization\n"
            "assert 'torch' not in sys.modules\n"
            "assert 'tensorflow' not in sys.modules\n"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = subprocess.run(
                [sys.executable, "-c", source],
                cwd=temporary_directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)

    def test_trainer_imports_do_not_parse_process_arguments(self):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(SOURCE_ROOT)
        source = (
            "import sys\n"
            "sys.argv = ['host-process', '--unrelated-host-argument']\n"
            "from mmctr.training.entrypoint import Trainer\n"
            "from mmctr.quantization.rq_entrypoint import train as train_rq\n"
            "from mmctr.quantization.psrq_entrypoint import train as train_psrq\n"
            "assert Trainer.__name__ == 'Trainer'\n"
            "assert train_rq.__name__ == 'train'\n"
            "assert train_psrq.__name__ == 'train'\n"
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            result = subprocess.run(
                [sys.executable, "-c", source],
                cwd=temporary_directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()


def test_public_train_cli_forwards_seed():
    from unittest.mock import patch

    from mmctr.cli.app import main

    with patch("mmctr.training.entrypoint.Trainer") as trainer, patch(
        "mmctr.cli.app._configure_threads"
    ):
        assert main(["train", "--seed", "2029"]) == 0
    assert trainer.call_args.kwargs["seed"] == 2029
    trainer.return_value.run.assert_called_once()


def test_training_entrypoints_share_parameters_and_validation_mode():
    from unittest.mock import patch

    from mmctr.cli.app import main
    from mmctr.training.entrypoint import main as train

    options = ["--seed", "7", "--lr", "0.002", "--validation-only", "--no-checkpoints"]
    with patch("mmctr.training.entrypoint.Trainer") as trainer, patch(
        "mmctr.cli.app._configure_threads"
    ):
        assert main(["train", "--dataset-name", "tiktok", "--model-name", "dmf", *options]) == 0
        expected = trainer.call_args
        trainer.return_value.run.assert_called_once_with(evaluate_test=False)
        trainer.reset_mock()
        assert train(["--dataset_name", "tiktok", "--model_name", "dmf", *options]) == 0
        assert trainer.call_args == expected
        trainer.return_value.run.assert_called_once_with(evaluate_test=False)
