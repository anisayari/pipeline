from .datasets.base import EmptyDataset
from .metrics.base import MetricsCalculatorEmpty
from .schedulers.base import SchedulerWrapperIdentity
from .trainers.classification import TrainerClassification


class ConfigBase:
    def __init__(self, model=None, train_dataset=None, val_dataset=None,
                 optimizer=None, scheduler=None, loss=None, metrics_calculator=None,
                 batch_size=1, num_workers=0, epoch_count=1, print_frequency=100,
                 model_save_path="runs", trainer_cls=TrainerClassification):
        for name, value in (("model", model), ("train_dataset", train_dataset),
                            ("optimizer", optimizer), ("loss", loss)):
            if value is None:
                raise ValueError(f"Configure {name} before training")
        if batch_size < 1 or epoch_count < 1 or num_workers < 0 or print_frequency < 0:
            raise ValueError("Invalid training settings")

        self.model = model
        self.trainer_cls = trainer_cls
        self.epoch_count = epoch_count
        self.print_frequency = print_frequency
        self.model_save_path = model_save_path
        if val_dataset is None:
            val_dataset = EmptyDataset()

        if scheduler is None:
            scheduler = SchedulerWrapperIdentity()

        if metrics_calculator is None:
            metrics_calculator = MetricsCalculatorEmpty()

        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.scheduler = scheduler
        self.metrics_calculator = metrics_calculator
        self.loss = loss
        self.optimizer = optimizer

