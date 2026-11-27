"""Prepare one NPC-compatible dataset from existing torchvision data."""
import argparse
import os
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

import numpy as np
from torchvision import datasets


DATASETS = {
    "MNIST": (datasets.MNIST, (0, 1, 7, 8, 4, 6, 5, 7, 8, 9)),
    "FMNIST": (datasets.FashionMNIST, (6, 1, 4, 3, 4, 7, 6, 7, 8, 9)),
    "CIFAR10": (datasets.CIFAR10, (0, 1, 0, 5, 7, 3, 6, 7, 8, 1)),
}


def prepare_data(dataset_name, root, noise_type, ratio):
    dataset_class, asym_mapping = DATASETS[dataset_name]
    rng = np.random.RandomState(0)
    data = {}

    for train in (True, False):
        dataset = dataset_class(str(root), train=train, download=False)
        images = np.asarray(dataset.data)
        if dataset_name == "CIFAR10":
            images = images.transpose(0, 3, 1, 2)
        else:
            images = images[:, None]

        images = images.astype(np.float32)
        images /= 255.0
        if dataset_name == "CIFAR10":
            images -= 0.5
            images /= 0.5

        clean = np.asarray(dataset.targets, dtype=np.int64)
        labels = clean.copy()
        noisy = np.zeros(len(clean), dtype=bool)
        if train and noise_type == "sym":
            noisy = rng.rand(len(clean)) < ratio * (10 / 9)
            labels[noisy] = rng.randint(0, 10, size=noisy.sum())
        elif train and noise_type == "asym":
            noisy = rng.rand(len(clean)) < ratio
            labels[noisy] = np.asarray(asym_mapping)[clean[noisy]]

        if train:
            valid = np.arange(len(clean)) < len(clean) // 10
            groups = {
                "Train_Clean": ~valid & ~noisy, "Train_Noisy": ~valid & noisy,
                "Val_Clean": valid & ~noisy, "Val_Noisy": valid & noisy,
            }
        else:
            groups = {"Test_Clean": slice(None)}

        for name, selected in groups.items():
            data[name] = {
                "image": images[selected], "label": labels[selected, None],
                "class": clean[selected, None],
            }

        split = "Train source" if train else "Test"
        print(f"{split}: {len(clean)} images, {np.count_nonzero(labels != clean)} changed labels")

    return data


def save_data(data, output):
    # Publish only a complete pickle and retain any output created by another run.
    handle = NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            pickle.dump(data, handle, protocol=4)
        try:
            os.link(temporary, output)
        except FileExistsError:
            print(f"Reusing existing file: {output}")
        else:
            print(f"Saved: {output}")
    finally:
        temporary.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="CIFAR10")
    parser.add_argument("--data_dir", type=Path, required=True, help="local torchvision dataset root")
    parser.add_argument("--output_dir", type=Path, help="output directory (default: data_dir)")
    parser.add_argument("--noise_type", choices=("sym", "asym", "clean"), default="sym")
    parser.add_argument("--noisy_ratio", type=float, help="default: 0.2 for noise, 0 for clean")
    args = parser.parse_args()

    ratio = args.noisy_ratio
    if args.noise_type == "clean":
        if ratio is not None and ratio != 0:
            parser.error("clean requires --noisy_ratio 0 or omission of the flag")
        ratio, tag = 0.0, "00.0"
    else:
        ratio = 0.2 if ratio is None else ratio
        maximum = 0.9 if args.noise_type == "sym" else 1.0
        if not 0.01 < ratio <= maximum:
            parser.error(f"{args.noise_type} requires 0.01 < --noisy_ratio <= {maximum}")
        tag = str(100 * ratio)  # Match the official training entry points.

    output_dir = args.output_dir or args.data_dir
    output = output_dir / f"{args.dataset}_{tag}_{args.noise_type}.pk"
    if output.is_file():
        print(f"Reusing existing file: {output}")
        return

    data = prepare_data(args.dataset, args.data_dir, args.noise_type, ratio)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_data(data, output)


if __name__ == "__main__":
    main()
