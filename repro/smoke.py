"""Run the official NPC CIFAR-10 stages on a small local subset."""
import argparse
import csv
import os
from pathlib import Path
import pickle
import random
import shlex
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from library.util.noise_generator import generate_dict_sym

DATA_NAME = "CIFAR10_20.0_sym.pk"
RUN_NAME = "CIFAR10_CNN_CIFAR_sym_20.0"
TRAIN_SIZE = 400
TEST_SIZE = 100
BATCH_SIZE = 32
SEED = 0


def balanced_subset(dataset, samples_per_class, rng):
    targets = np.asarray(dataset.targets)
    indices = np.concatenate([
        rng.choice(np.flatnonzero(targets == label), samples_per_class, replace=False)
        for label in range(10)
    ])
    rng.shuffle(indices)
    return Subset(dataset, indices.tolist())


def prepare(dataset_root, run_dir):
    rng = np.random.RandomState(SEED)
    random.seed(SEED)
    torch.manual_seed(SEED)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    train = datasets.CIFAR10(dataset_root, train=True, transform=transform, download=False)
    test = datasets.CIFAR10(dataset_root, train=False, transform=transform, download=False)
    print(f"Local CIFAR-10 verified: {len(train)} train, {len(test)} test")
    train = balanced_subset(train, TRAIN_SIZE // 10, rng)
    test = balanced_subset(test, TEST_SIZE // 10, rng)
    np.savez_compressed(run_dir / "subset_indices.npz", train=train.indices, test=test.indices)
    data = {f"{split}_{kind}": {} for split in ("Train", "Val", "Test")
            for kind in ("Clean", "Noisy")}
    generate_dict_sym(DataLoader(train), 0.2, data)
    generate_dict_sym(DataLoader(test), 0.2, data, is_Train=False)
    for split, arrays in data.items():
        if arrays:
            count = len(arrays["image"])
            assert arrays["image"].shape == (count, 3, 32, 32)
            assert arrays["label"].shape == arrays["class"].shape == (count, 1)
            assert np.isfinite(arrays["image"]).all()
            flipped = int(np.sum(arrays["class"] != arrays["label"]))
            print(f"{split}: {count} images, {flipped} labels changed")
    data_dir = run_dir / "data"
    data_dir.mkdir()
    with (data_dir / DATA_NAME).open("xb") as handle:
        pickle.dump(data, handle)


def run_stage(script, arguments, run_dir, env, log_name):
    command = [sys.executable, "-u", str(ROOT / script), *arguments]
    printable = subprocess.list2cmdline(command) if os.name == "nt" else shlex.join(command)
    print(f"\n$ {printable}", flush=True)
    with (run_dir / log_name).open("w", encoding="utf-8") as log:
        print(f"$ {printable}", file=log)
        with subprocess.Popen(command, cwd=run_dir, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            status = process.wait()
        print(f"Exit code: {status}", file=log)
    if status:
        raise subprocess.CalledProcessError(status, command)


def verify(run_dir):
    classifier = run_dir / "classifier_model"
    cls_dir = classifier / "result" / RUN_NAME / "no_stop_pre_epoch_10_epoch_1_seed_0"
    with (cls_dir / DATA_NAME).open("rb") as handle:
        classified = pickle.load(handle)
    with (cls_dir / f"onehot_{DATA_NAME}").open("rb") as handle:
        onehot = pickle.load(handle)["class"]
    with (cls_dir / f"proba_{DATA_NAME}").open("rb") as handle:
        prior_proba = pickle.load(handle)["proba"]

    def check_labels(values, count):
        assert values.shape == (count,) and values.dtype.kind in "ui"
        assert ((0 <= values) & (values < 10)).all()

    def check_proba(values, count):
        assert values.shape == (count, 10)
        assert np.isfinite(values).all() and (values >= 0).all()
        np.testing.assert_allclose(values.sum(axis=1), 1, atol=1e-6, rtol=0)

    check_labels(classified["Train"]["label"], TRAIN_SIZE)
    check_labels(classified["Val_Clean"]["label"], TRAIN_SIZE // 10)
    check_labels(onehot, TRAIN_SIZE)
    check_proba(prior_proba, TRAIN_SIZE)
    print(f"Classifier and KNN outputs verified: {TRAIN_SIZE} rows, 10 prior columns")

    weights = [
        next((classifier / "result_model").rglob("*classifier.pk")),
        next((run_dir / "result_model").rglob("*_AE.pk")),
    ]
    for path in weights:
        state = torch.load(path, map_location="cpu")
        assert state and all(torch.isfinite(tensor).all().item() for tensor in state.values())
        print(f"Finite checkpoint tensors: {len(state)} in {path.relative_to(run_dir)}")

    paths = sorted(cls_dir.glob("*.csv")) + sorted((run_dir / "result").rglob("*.csv"))
    assert len(paths) == 7
    for path in paths:
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle))
        assert len(rows) == len(rows[0]) == 1 and np.isfinite(float(rows[0][0]))
        print(f"Finite scalar: {path.relative_to(run_dir)} = {rows[0][0]}")

    with np.load(run_dir / "test_predictions.npz") as results:
        np.testing.assert_array_equal(results["index"], np.arange(TEST_SIZE))
        target = results["true_label"]
        check_labels(target, TEST_SIZE)
        with (run_dir / "data" / DATA_NAME).open("rb") as handle:
            expected = pickle.load(handle)["Test_Clean"]["class"][:, 0]
        np.testing.assert_array_equal(target, expected)
        for key in ("baseline", "corrected"):
            proba, label = results[f"{key}_proba"], results[f"{key}_label"]
            check_proba(proba, TEST_SIZE)
            check_labels(label, TEST_SIZE)
            np.testing.assert_array_equal(label, proba.argmax(axis=1))
            print(f"{key} test accuracy: {np.mean(label == target):.4f}")
        configs, = (run_dir / "result").rglob("Configs.txt")
        reported = float(configs.read_text(encoding="utf-8").split("test acc : ")[-1].strip())
        np.testing.assert_allclose(reported, np.mean(results["corrected_label"] == target))
        print(f"Test labels changed by NPC: {np.sum(results['baseline_label'] != results['corrected_label'])}")
    print("PASS: all four NPC stages and generated artifacts verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True,
                        help="directory containing cifar-10-batches-py")
    parser.add_argument("--run-dir", type=Path, required=True, help="new output directory")
    parser.add_argument("--gpu", type=int, default=0, help="GPU index, or -1 to run on CPU")
    args = parser.parse_args()
    if args.gpu >= 0 and not torch.cuda.is_available():
        parser.error("PyTorch CUDA is unavailable. Check the GPU build or pass --gpu -1.")

    dataset_root = args.dataset_root.resolve()
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=False)
    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, CUDA build {torch.version.cuda}")
    print(f"Data {dataset_root} | run {run_dir} | GPU option {args.gpu}")
    prepare(dataset_root, run_dir)
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join(map(str, (ROOT / "library", ROOT / "library/util"))),
               NPC_NUM_WORKERS="0", PYTHONUTF8="1", MPLBACKEND="Agg", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
    for name in ("PYTHONPATH", "NPC_NUM_WORKERS", "PYTHONUTF8", "MPLBACKEND", "OMP_NUM_THREADS",
                 "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        print(f"{name}={env[name]}")
    common = ["--dataset", "CIFAR10", "--noise_type", "sym", "--noisy_ratio", "0.2",
              "--class_method", "no_stop", "--seed", str(SEED), "--data_dir", "data/",
              "--classifier_epochs", "1", "--batch_size", str(BATCH_SIZE), "--set_gpu", str(args.gpu)]
    run_stage("train_classifier.py", common, run_dir, env, "01-classifier.log")
    run_stage("main_prior.py", common, run_dir, env, "02-knn-prior.log")
    run_stage("main_npc.py", common + ["--post_method", "npc", "--knn_mode", "onehot",
              "--prior_norm", "5", "--total_iter", "1", "--predictions_path", "test_predictions.npz"],
              run_dir, env, "03-04-cvae-and-test.log")
    verify(run_dir)


if __name__ == "__main__":
    main()

