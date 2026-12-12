import logging
import math

import torch

from .base import TrainerBase

logger = logging.getLogger(__name__)


class TrainerClassification(TrainerBase):
    """Train a classifier whose loss returns a mean over each batch."""

    @staticmethod
    def _loss_value(loss):
        if loss.ndim != 0:
            raise ValueError("Expected a scalar mean loss")
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError("Non-finite loss")
        return value

    def train_step(self, input_data, target):
        self.optimizer.zero_grad(set_to_none=True)
        predictions = self.model(input_data)
        loss = self.loss_calculator(predictions, target)
        value = self._loss_value(loss)
        loss.backward()
        self.optimizer.step()
        return predictions.detach(), value

    @torch.no_grad()
    def predict_step(self, input_data):
        return self.model(input_data)

    def _epoch(self, loader, training):
        self.model.train(training)
        self.metric_calculator.zero_cache()
        total_loss = 0.0
        count = 0
        for step, (inputs, targets) in enumerate(loader, start=1):
            if training:
                predictions, loss = self.train_step(inputs, targets)
            else:
                predictions = self.predict_step(inputs)
                loss = self._loss_value(self.loss_calculator(predictions, targets))
            self.metric_calculator.add(predictions, targets)
            total_loss += loss * len(targets)
            count += len(targets)
            if self.print_frequency and step % self.print_frequency == 0:
                logger.info("Batch %d, mean loss %.5f", step, total_loss / count)
        if not count:
            if training:
                raise ValueError("Training requires at least one sample")
            return None
        return total_loss / count, self.metric_calculator.calculate()

    def run_train_epoch(self):
        return self._epoch(self.train_data_loader, training=True)

    def run_val_epoch(self):
        return self._epoch(self.val_data_loader, training=False)

    def run(self, *, start_epoch=1, on_epoch_end=None):
        for epoch in range(start_epoch, self.epoch_count + 1):
            train = self.run_train_epoch()
            validation = self.run_val_epoch()
            logger.info("Epoch %d, train %s, validation %s", epoch, train, validation)
            loss, metrics = validation if validation is not None else train
            self.scheduler.step(loss, metrics, epoch)
            if on_epoch_end is not None:
                on_epoch_end(epoch)
