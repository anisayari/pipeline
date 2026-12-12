"""Classify a light digit on a dark background with a trained MNIST model."""

import argparse

import torch
from PIL import Image, ImageOps

from mnist.configs.base import mnist_transform
from mnist.configs.resnet18 import build_model
from pipeline.checkpoint import load_weights


@torch.inference_mode()
def predict(weights, image):
    model = build_model()
    model.load_state_dict(load_weights(weights))
    model.eval()
    with Image.open(image) as source:
        digit = ImageOps.pad(ImageOps.exif_transpose(source).convert("L"), (28, 28), color=0)
        inputs = mnist_transform()(digit).unsqueeze(0)
    scores = model(inputs)
    if not torch.isfinite(scores).all().item():
        raise FloatingPointError("Non-finite digit scores")
    return scores.argmax(dim=1).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("image")
    args = parser.parse_args()
    print(predict(args.weights, args.image))


if __name__ == "__main__":
    main()
