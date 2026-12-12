# Classification pipeline

The bundled example trains a grayscale ResNet-18 on MNIST, writes the final
weights to `runs/mnist-resnet18/weights.pt` and logs the loss and accuracy
for each epoch. It uses a fixed 90/10 split of the training set for training
and validation. The official test set stays separate.

Run these commands from the repository root in an isolated Python environment.
The example was tested with Python 3.12 and the CPU builds of PyTorch 2.8 and
torchvision 0.23.

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
```

The tests use synthetic samples and do not download data. To use real MNIST
data, point `MNIST_ROOT` at a directory containing `MNIST/raw` or download
the training data once into the default `data` directory.

```sh
python -c "from torchvision.datasets import MNIST; MNIST('data', train=True, download=True)"
python -m bin.train mnist.configs.resnet18
python -m bin.predict runs/mnist-resnet18/weights.pt digit.png
```

Use a centered light digit on a dark background. Prediction takes an image
and a trusted state dictionary, then prints one class from 0 to 9.
Training defaults to one epoch and replaces the last checkpoint after
saving successfully.

## Recover an interrupted CPU run

To keep a recovery file, start training with `--checkpoint`. After an
interruption, use `--resume` in the same output directory. The epoch count
is the total target for the run, including completed epochs.

```sh
python -m bin.train mnist.configs.resnet18 --epochs 4 --checkpoint
python -m bin.train mnist.configs.resnet18 --epochs 4 --resume
```

The optional `training.pt` is replaced after each completed epoch, including
the scheduler update. A partially completed epoch is repeated. The checkpoint
stores the model, optimizer, scheduler and PyTorch CPU random state. It takes
additional disk space, particularly with Adam. Normal training still writes
only the final model weights to `weights.pt` alongside the training log.
Use that weights file for prediction and load only trusted local files.

Keep a separate output directory per experiment. Use the same input data,
configuration and library versions to resume. The loader checks component
types, sample counts, batch size and worker count. It cannot detect changes
to data of the same size. A new run with `--checkpoint` replaces any existing
recovery file after its first epoch. Independent Python, NumPy and GPU
random generators are outside the saved state.

Training stops on non-finite loss. A failed save or non-finite model state
leaves the previous weights file intact. Prediction rejects non-finite
weights and scores. Class indices start at zero
and must be smaller than the class count. Binary targets must contain only
zeros and ones.

## Custom configurations

Pass a trusted importable Python module containing a no-argument `Config`
class derived from `pipeline.config_base.ConfigBase`. Provide a model, a
nonempty training dataset of input and target pairs, an optimizer and a loss
that returns the mean per batch. If no validation data is configured, the
scheduler uses the training loss and metrics. The accuracy calculator
accepts multiclass logits and class indices, or matching binary or multilabel
scores and targets.

To support optional recovery, a custom trainer must accept the keyword
arguments `start_epoch` and `on_epoch_end` in `run` and call the callback
after each completed epoch. A custom scheduler must implement `state_dict`
and `load_state_dict` using values supported by the PyTorch weights-only
loader.
