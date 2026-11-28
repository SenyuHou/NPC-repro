"""Shared CLI selection for classification, KNN and NPC."""

RESNET_BACKBONES = {"resnet18": "ResNet18", "resnet34": "ResNet34", "resnet50": "ResNet50"}


def add_backbone_option(parser):
    parser.add_argument(
        "--backbone",
        type=str.lower,
        choices=("default", *RESNET_BACKBONES),
        default="default",
        help="classifier backbone (default: original dataset-specific model)",
    )


def select_backbone(args, parser):
    if args.backbone == "default":
        return
    if (args.class_method or "").lower() == "causalnl":
        parser.error("CausalNL's VAE requires the original dataset-specific backbone")
    args.model = RESNET_BACKBONES[args.backbone]
