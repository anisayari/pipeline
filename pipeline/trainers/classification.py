import logging

import torch

from .base import TrainerBase


class TrainerClassification(TrainerBase):
    """Train a classifier whose loss returns a mean over each batch."""

    def train_step(self, input_data, target):
        self.optimizer.zero_grad(set_to_none=True)
        predictions = self.model(input_data)
        loss = self.loss_calculator(predictions, target)
        loss.backward()
        self.optimizer.step()
        return predictions.detach(), loss.item()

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
                loss = self.loss_calculator(predictions, targets).item()
            self.metric_calculator.add(predictions, targets)
            total_loss += loss * len(targets)
            count += len(targets)
            if self.print_frequency and step % self.print_frequency == 0:
                logging.info("Batch %d, mean loss %.5f", step, total_loss / count)
        if not count:
            if training:
                raise ValueError("Training requires at least one sample")
            return None
        return total_loss / count, self.metric_calculator.calculate()

    def run_train_epoch(self):
        return self._epoch(self.train_data_loader, training=True)

    def run_val_epoch(self):
        return self._epoch(self.val_data_loader, training=False)

    def run(self):
        for epoch in range(1, self.epoch_count + 1):
            train = self.run_train_epoch()
            validation = self.run_val_epoch()
            logging.info("Epoch %d, train %s, validation %s", epoch, train, validation)
            loss, metrics = validation if validation is not None else train
            self.scheduler.step(loss, metrics, epoch)
