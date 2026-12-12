import abc


class SchedulerWrapperBase(abc.ABC):
    def __init__(self, scheduler):
        self._scheduler = scheduler

    def state_dict(self):
        return {} if self._scheduler is None else self._scheduler.state_dict()

    def load_state_dict(self, state):
        if self._scheduler is not None:
            self._scheduler.load_state_dict(state)
        elif state:
            raise ValueError("Unexpected scheduler state")

    @abc.abstractmethod
    def step(self, loss, metrics, epoch_id):
        pass


class SchedulerWrapperIdentity(SchedulerWrapperBase):
    def __init__(self, *args, **kwargs):
        super().__init__(None)

    def step(self, loss, metrics, epoch_id):
        pass


class SchedulerWrapperLossBase(SchedulerWrapperBase):
    def __init__(self, scheduler):
        super().__init__(scheduler)

    def step(self, loss, metrics, epoch_id):
        return self._scheduler.step(loss)


class SchedulerWrapperMetricsMeanBase(SchedulerWrapperBase):
    def __init__(self, scheduler):
        super().__init__(scheduler)

    def step(self, loss, metrics, epoch_id):
        values = list(metrics.values())
        if not values:
            raise ValueError("A metric scheduler requires at least one metric")
        mean_metrics = sum(values) / len(values)
        return self._scheduler.step(mean_metrics)
