"""Classify a light digit on a dark background with a trained MNIST model."""

import argparse

import torch
from PIL import Image, ImageOps

from mnist.configs.base import mnist_transform
from mnist.configs.resnet18 import build_model


@torch.inference_mode()
def predict(weights, image):
    model = build_model()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    with Image.open(image) as source:
        digit = ImageOps.pad(ImageOps.exif_transpose(source).convert("L"), (28, 28), color=0)
        inputs = mnist_transform()(digit).unsqueeze(0)
    return model(inputs).argmax(dim=1).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("image")
    args = parser.parse_args()
    print(predict(args.weights, args.image))


if __name__ == "__main__":
    main()
