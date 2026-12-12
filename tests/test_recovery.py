import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import TensorDataset

from bin.train import train
from pipeline.config_base import ConfigBase
from pipeline.metrics.accuracy import MetricsCalculatorAccuracy
from pipeline.schedulers.reduce_on_plateau import SchedulerWrapperLossOnPlateau


def config(folder, epochs):
    model = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(3, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    data = TensorDataset(
        torch.arange(24, dtype=torch.float32).reshape(8, 3) / 24,
        torch.tensor([0, 0, 0, 1, 0, 1, 1, 1]),
    )
    return ConfigBase(
        model=model, optimizer=optimizer, train_dataset=data, val_dataset=data,
        model_save_path=folder, batch_size=3, epoch_count=epochs,
        loss=nn.CrossEntropyLoss(), metrics_calculator=MetricsCalculatorAccuracy(),
        scheduler=SchedulerWrapperLossOnPlateau(optimizer, patience=0),
    )


@patch("bin.train.setup_logger")
class RecoveryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)

    def test_interrupted_training_resumes_at_the_last_completed_epoch(self, _logger):
        torch.manual_seed(101)
        continuous = config(self.folder / "continuous", 4)
        train(continuous)
        torch.manual_seed(101)
        interrupted = config(self.folder, 4)
        original_step = interrupted.scheduler.step

        def step(loss, metrics, epoch):
            if epoch == 3:
                raise KeyboardInterrupt
            original_step(loss, metrics, epoch)

        interrupted.scheduler.step = step
        with self.assertRaises(KeyboardInterrupt):
            train(interrupted, checkpoint=True)
        progress = torch.load(self.folder / "training.pt", weights_only=True)
        self.assertEqual(progress["epoch"], 2)
        self.assertFalse((self.folder / "weights.pt").exists())

        torch.manual_seed(900)
        resumed = config(self.folder, 4)
        with patch.object(resumed.scheduler, "step", wraps=resumed.scheduler.step) as schedule:
            train(resumed, resume=True)
        self.assertEqual([call.args[-1] for call in schedule.call_args_list], [3, 4])
        weights = torch.load(self.folder / "weights.pt", weights_only=True)
        for key, value in continuous.model.state_dict().items():
            self.assertTrue(torch.equal(value, weights[key]), key)
        self.assertEqual(resumed.scheduler.state_dict(), continuous.scheduler.state_dict())

    def test_changed_batch_size_is_rejected_without_overwriting_saved_state(self, _logger):
        train(config(self.folder, 1), checkpoint=True)
        path = self.folder / "training.pt"
        weights = self.folder / "weights.pt"
        saved = path.read_bytes(), weights.read_bytes()
        new = config(self.folder, 2)
        new.batch_size = 4
        with self.assertRaisesRegex(ValueError, "configuration"):
            train(new, resume=True)
        self.assertEqual(saved, (path.read_bytes(), weights.read_bytes()))

    def test_progress_requires_explicit_opt_in_and_does_not_read_weights_as_state(self, _logger):
        train(config(self.folder, 1))
        self.assertFalse((self.folder / "training.pt").exists())
        with self.assertRaises(FileNotFoundError):
            train(config(self.folder, 2), resume=True)
        self.assertTrue((self.folder / "weights.pt").exists())
