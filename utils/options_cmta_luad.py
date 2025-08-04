import argparse
import os

def parse_args():
    # Training settings
    parser = argparse.ArgumentParser(description="Configurations for Survival Analysis on TCGA Data.")
    # Checkpoint + Misc. Pathing Parameters
    parser.add_argument(
        "--data_root_dir", type=str, default=r"data root of wsi bags", help="Data directory to WSI features (extracted via CLAM"
    )
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for reproducible experiment (default: 1)")
    parser.add_argument(
        "--which_splits", type=str, default="5foldcv", help="Which splits folder to use in ./splits/ (Default: ./splits/5foldcv"
    )
    parser.add_argument(
        "--prototype_dir", type=str, default="prototype_libss", help="dir for prototypes"
    )
    parser.add_argument(
        "--writer_dir", type=str, default="log_cmta_luad", help="dir for logs"
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="tcga_luad",
        help='Which cancer type within ./splits/<which_dataset> to use for training. Used synonymously for "task" (Default: tcga_luad_100)',
    )
    parser.add_argument(
        "--visualize_prototypes", action='store_true', default=False,
    )
    parser.add_argument("--log_data", action="store_true", default=True, help="Log data using tensorboard")
    parser.add_argument("--evaluate", action="store_true", dest="evaluate", help="Evaluate model on test set")
    parser.add_argument("--resume", type=str, default="expirements\model_cmta_luad.pth.tar", metavar="PATH", help="Path to latest checkpoint (default: none)")

    parser.add_argument("--OOM", type=int, default=0, help="Ramdomly sampling some patches to avoid OOM error")

    # Model Parameters.
    parser.add_argument(
        "--model",
        type=str,
        default="cmta",
        help="Type of model (Default: cmta)",
    )
    parser.add_argument(
        "--model_size",
        type=str,
        choices=[
            "small",
            "large",
        ],
        default="large",
        help="Size of some models (Transformer)",
    )
    parser.add_argument(
        "--modal",
        type=str,
        choices=["omic", "path", "pathomic", "cluster", "coattn"],
        default="coattn",
        help="Specifies which modalities to use / collate function in dataloader.",
    )
    parser.add_argument(
        "--fusion",
        type=str,
        choices=["concat", "bilinear"],
        default="concat",
        help="Modality fuison strategy",
    )
    parser.add_argument("--alpha", type=float, default=0.5, help="hyper-parameter of loss function")
    parser.add_argument("--beta", type=float, default=0.5, help="hyper-parameter of loss function")
    parser.add_argument('--warm_epoch',      type=int, default=5)
    # Optimizer Parameters + Survival Loss Function
    parser.add_argument("--optimizer", type=str, choices=["SGD", "Adam",
                        "AdamW", "RAdam", "PlainRAdam", "Lookahead"], default="AdamW")
    parser.add_argument("--scheduler", type=str, choices=["None", "exp", "step", "plateau", "cosine"], default="None")
    parser.add_argument("--num_epoch", type=int, default=30, help="Maximum number of epochs to train (default: 30)")
    parser.add_argument("--n_classes", type=int, default=4, help="n_classes number")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch Size (Default: 1, due to varying bag sizes)")
    parser.add_argument('--generator',		 action='store_true', default=False, help='Use generator.')
    parser.add_argument("--lr", type=float, default=0.0001, help="Learning rate (default: 0.0001)")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay")
    parser.add_argument(
        "--loss",
        type=str,
        default="nll_surv_l1_fp",
        help="slide-level classification loss function (default: nll_surv_l1_fp)",
    )
    parser.add_argument("--weighted_sample", action="store_true", default=True, help="Enable weighted sampling")
    parser.add_argument('--prototypes_per_class', 			     type=int, default=40,
                        help='Number of prototypes_per_class (default: 30)')
    parser.add_argument('--prototypes_enhance',       action='store_true', default=False,
                        help='Whether or not to enhance prototypes')
    
    parser.add_argument('--incremental_decay', type=float, default=0.6, help='EMA decay coefficient')
    parser.add_argument('--version_weight', type=float, default=0.3, help='history version weight')
    parser.add_argument('--version_similarity_threshold', type=float, default=0.7, help='similarity threshold of multi_version')
    parser.add_argument('--update_threshold', type=float, default=0.7, help='similarity threshold')
    parser.add_argument('--update_strategy', type=str, default="replace", help='update stage,add/replace ')
    parser.add_argument('--update_method', type=str, default='basic', 
                        choices=['create','basic', 'incremental', 'alignment', 'multi_version'], 
                        help='Feature prototype library update method')
    args = parser.parse_args()
    print(args.update_method)
    return args

