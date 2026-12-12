import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torch.utils.data import TensorDataset

from bin.predict import predict
from bin.train import train
from pipeline.config_base import ConfigBase
from pipeline.models.classification import ClassificationModuleLinear


def configuration(folder):
    model = ClassificationModuleLinear(2, 2)
    return ConfigBase(
        model=model,
        train_dataset=TensorDataset(torch.eye(2), torch.tensor([0, 1])),
        batch_size=2,
        loss=nn.CrossEntropyLoss(),
        model_save_path=folder,
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
    )


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.weights = self.folder / "weights.pt"
        self.config = configuration(self.folder)
        self.config.model.save(self.weights)
        self.original = self.weights.read_bytes()
        logger = patch("bin.train.setup_logger")
        logger.start()
        self.addCleanup(logger.stop)

    def assert_previous_intact(self):
        self.assertEqual(self.weights.read_bytes(), self.original)
        self.assertEqual(list(self.folder.iterdir()), [self.weights])

    def test_nonfinite_loss_stops_before_updating_or_overwriting_weights(self):
        self.config.loss = lambda out, target: out.mean() * float("nan")
        with patch.object(self.config.optimizer, "step") as update:
            with self.assertRaises(FloatingPointError):
                train(self.config)
            update.assert_not_called()
        self.assert_previous_intact()

    def test_nonfinite_optimizer_result_cannot_replace_the_last_checkpoint(self):
        def corrupt():
            with torch.no_grad():
                self.config.model.out.weight[0, 0] = float("inf")

        with (
            patch.object(self.config.optimizer, "step", side_effect=corrupt),
            self.assertRaises(FloatingPointError),
        ):
            train(self.config)
        self.assert_previous_intact()

    def test_model_save_failure_keeps_previous_checkpoint_and_no_leftover(self):
        def fail(state, output):
            if hasattr(output, "write"):
                output.write(b"incomplete")
            else:
                Path(output).write_bytes(b"incomplete")
            raise OSError("no space left")

        with patch("torch.save", side_effect=fail), self.assertRaises(OSError):
            self.config.model.save(self.weights)
        self.assert_previous_intact()

    def test_load_rejects_nonfinite_weights_before_changing_model(self):
        model = self.config.model
        previous = model.out.weight.detach().clone()
        invalid = torch.load(self.weights, weights_only=True)
        invalid["out.weight"][0, 0] = float("nan")
        path = self.folder / "bad.pt"
        torch.save(invalid, path)
        with self.assertRaises(FloatingPointError):
            model.load(path)
        self.assertTrue(torch.equal(model.out.weight, previous))

    def test_prediction_refuses_nonfinite_scores_instead_of_guessing(self):
        class BrokenClassifier(nn.Module):
            def forward(self, inputs):
                return torch.full((len(inputs), 10), float("nan"))

        image = self.folder / "digit.png"
        Image.new("L", (28, 28), color=0).save(image)
        torch.save({}, self.weights)
        with (
            patch("bin.predict.build_model", return_value=BrokenClassifier()),
            self.assertRaises(FloatingPointError),
        ):
            predict(self.weights, image)

    def test_non_dictionary_checkpoint_rejected_before_application(self):
        path = self.folder / "wrong.pt"
        torch.save(torch.ones(3), path)
        with self.assertRaisesRegex(TypeError, "state dictionary"):
            self.config.model.load(path)

    def test_in_memory_model_roundtrip_still_supported(self):
        buffer = io.BytesIO()
        model = self.config.model
        model.save(buffer)
        buffer.seek(0)
        restored = ClassificationModuleLinear(2, 2)
        restored.load(buffer)
        self.assertTrue(torch.equal(model.out.weight, restored.out.weight))
