import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image
from torch import nn
from torch.utils.data import TensorDataset

from bin.predict import predict
from bin.train import train
from pipeline.config_base import ConfigBase
from pipeline.metrics.accuracy import MetricsCalculatorAccuracy
from pipeline.utils import load_config


class TrainingTests(unittest.TestCase):
    @patch("bin.train.setup_logger")
    def test_training_saves_reloadable_weights_without_validation(self, _logger):
        model = nn.Linear(2, 2)
        original = model.weight.detach().clone()
        dataset = TensorDataset(torch.eye(2), torch.tensor([0, 1]))
        scheduler = Mock()
        with tempfile.TemporaryDirectory() as folder:
            config = ConfigBase(
                model=model, train_dataset=dataset, loss=nn.CrossEntropyLoss(),
                optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                metrics_calculator=MetricsCalculatorAccuracy(), scheduler=scheduler,
                model_save_path=folder, epoch_count=2
            )
            train(config)
            saved = torch.load(Path(folder) / "weights.pt", weights_only=True)
            self.assertFalse(torch.equal(original, saved["weight"]))
            self.assertTrue(torch.equal(model.weight, saved["weight"]))
            self.assertEqual(scheduler.step.call_count, 2)
            self.assertIn("accuracy", scheduler.step.call_args.args[1])

    @patch("bin.train.setup_logger")
    def test_mnist_resnet_cpu_train_and_eval_without_downloading(self, _logger):
        dataset = TensorDataset(torch.zeros(2, 1, 28, 28), torch.tensor([3, 5]))
        with patch("torchvision.datasets.MNIST", return_value=dataset) as mnist:
            config = load_config("mnist.configs.resnet18")
        mnist.assert_called_once()
        self.assertTrue(mnist.call_args.kwargs["train"])
        self.assertFalse(set(config.train_dataset.indices) & set(config.val_dataset.indices))
        with tempfile.TemporaryDirectory() as folder:
            config.model_save_path = folder
            train(config)
            self.assertFalse(config.model.training)
            with torch.no_grad():
                logits = config.model(dataset.tensors[0])
            self.assertEqual(tuple(logits.shape), (2, 10))
            self.assertTrue(torch.isfinite(logits).all())
            weights = Path(folder) / "weights.pt"
            image = Path(folder) / "digit.png"
            Image.new("L", (28, 28), color=0).save(image)
            self.assertIn(predict(weights, image), range(10))
