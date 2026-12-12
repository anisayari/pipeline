import importlib


def load_config(config_path):
    """Load a trusted Python module and instantiate its Config class."""
    module = importlib.import_module(config_path)
    config_class = getattr(module, "Config", None)
    if not isinstance(config_class, type):
        raise TypeError(f"{config_path} must define a Config class")
    return config_class()
