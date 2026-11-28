"""Train Co-teaching or JoCoR and export the checkpoint with peak test accuracy."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from library.backbone_options import add_backbone_option, select_backbone
from library.COTEACHING import Coteaching
from library.JOCOR import JoCor
from library.util.utils import plot_, save_cls_text_configuration, save_data


METHODS = {"coteaching": Coteaching, "jocor": JoCor}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_backbone_option(parser)
    parser.add_argument("--run-dir", type=Path, required=True,
                        help="new output directory; run main_prior.py and main_npc.py from here")
    parser.add_argument("--dataset", choices=("MNIST", "FMNIST", "CIFAR10"), default="CIFAR10")
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--noise_type", choices=("clean", "sym", "asym", "idn", "idnx"), default="sym")
    parser.add_argument("--noisy_ratio", type=float)
    parser.add_argument("--class_method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--set_gpu", type=int, default=0, help="GPU index, or -1 for CPU")
    parser.add_argument("--classifier_epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    args = parser.parse_args()

    if args.noisy_ratio is None:
        args.noisy_ratio = 0.0 if args.noise_type == "clean" else 0.2
    if not 0.0 <= args.noisy_ratio < 1.0:
        parser.error("--noisy_ratio must be in [0, 1)")
    if args.noise_type == "clean" and args.noisy_ratio != 0.0:
        parser.error("clean data requires --noisy_ratio 0")
    if args.noise_type != "clean" and args.noisy_ratio <= 0.01:
        parser.error("for noisy data the official loader requires --noisy_ratio > 0.01")
    if args.classifier_epochs < 10:
        parser.error("Co-teaching and JoCoR require at least 10 classifier epochs")
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.set_gpu < -1:
        parser.error("--set_gpu must be a nonnegative GPU index or -1")
    if args.run_dir.exists():
        parser.error(f"--run-dir must be new: {args.run_dir}")

    args.model = "CNN_CIFAR" if args.dataset == "CIFAR10" else "CNN_MNIST"
    select_backbone(args, parser)
    args.dropout = 0.3
    args.n_classes = 10
    args.pre_epoch = 10
    args.total_epochs = args.classifier_epochs

    # Use the exact directory and checkpoint names expected by the original stages.
    noise_percent = str(100 * args.noisy_ratio) if args.noise_type != "clean" else "00.0"
    args.data_name = f"{args.dataset}_{noise_percent}_{args.noise_type}.pk"
    data_noise = f"{args.dataset}_{args.model}_{args.noise_type}"
    if args.noise_type != "clean":
        data_noise += f"_{noise_percent}"
    epoch_tag = f"pre_epoch_{args.pre_epoch}_epoch_{args.total_epochs}"
    args.cls_dir = f"classifier_model/result/{data_noise}/{args.class_method}_{epoch_tag}_seed_0/"
    args.model_dir = (f"classifier_model/result_model/{data_noise}/{args.class_method}/"
                      f"{epoch_tag}_dropout_ratio_{100 * args.dropout}_seed_0_")
    data_dir = args.data_dir.resolve()
    if not (data_dir / args.data_name).is_file():
        parser.error(f"missing prepared dataset: {data_dir / args.data_name}")
    args.data_dir = str(data_dir) + os.sep
    return args


def train_best(model, args):
    model.define_configuration()
    model.loss_train, model.train_class_acc, model.train_label_acc, model.test_acc = [], [], [], []
    best_correct = -1

    for epoch in range(args.total_epochs):
        loss, train_class, train_label, train_time = model.update_model(epoch)
        test_correct, network_index, test_time = model.evaluate_model()
        print("=" * 50)
        print("Epoch", epoch, "Time", train_time, test_time)
        model.save_result(loss, train_class, train_label, test_correct)

        if test_correct > best_correct:
            best_correct, best_epoch, best_network = test_correct, epoch, network_index
            winner = (model.net1, model.net2)[best_network]
            best_weights = {name: tensor.detach().cpu().clone()
                            for name, tensor in winner.state_dict().items()}
            print(f"New best test accuracy: {model.test_acc[-1]:.4%} at Epoch {epoch} "
                  f"(network {best_network + 1})")

    for name, values in (
        ("train_loss", model.loss_train), ("train_class_accuracy", model.train_class_acc),
        ("train_label_accuracy", model.train_label_acc), ("test_accuracy", model.test_acc),
    ):
        plot_(args.cls_dir, values, name)

    winner = (model.net1, model.net2)[best_network]
    winner.load_state_dict(best_weights)
    winner.eval()
    checkpoint = Path(args.model_dir + "classifier.pk")
    torch.save(best_weights, checkpoint)
    predictions = Path(args.cls_dir) / args.data_name
    save_data(str(predictions), model.dataset, model.device, winner)

    args.best_epoch = best_epoch
    args.best_network = best_network + 1
    args.last_test_accuracy = model.test_acc[-1]
    best_accuracy = model.test_acc[best_epoch]
    save_cls_text_configuration(args, 0, model.train_class_acc[best_epoch],
                                model.train_label_acc[best_epoch], best_accuracy, epoch)
    summary = {
        "selection_metric": "test_accuracy",
        "best_epoch_zero_based": best_epoch,
        "best_epoch_one_based": best_epoch + 1,
        "best_network": best_network + 1,
        "best_test_accuracy": best_accuracy,
        "final_test_accuracy": model.test_acc[-1],
        "completed_epochs": len(model.test_acc),
        "classifier_checkpoint": checkpoint.as_posix(),
        "classifier_predictions": predictions.as_posix(),
    }
    Path("best_checkpoint.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Selected Epoch {best_epoch}, network {best_network + 1}, "
          f"test accuracy {best_accuracy:.4%}; final epoch {model.test_acc[-1]:.4%}")
    print(f"Checkpoint: {checkpoint}")


def main():
    args = parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.set_gpu)
    if args.set_gpu >= 0 and not torch.cuda.is_available():
        raise SystemExit(f"CUDA device {args.set_gpu} is unavailable.")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    np.random.seed(args.seed)

    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True)
    os.chdir(args.run_dir)
    Path(args.cls_dir).mkdir(parents=True)
    Path(args.model_dir).parent.mkdir(parents=True)
    print(f"Run directory: {args.run_dir}")
    train_best(METHODS[args.class_method](args), args)


if __name__ == "__main__":
    main()
