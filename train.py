import os
import numpy as np
import itertools
import argparse
import torch
import torch.distributed as dist
import torchvision.transforms as transforms

from base import create_base_net
from pihead import PIHead
from friction_net import FrictionPredictionNet

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def train(params_path, train_path, val_path, test_path = None, save_path = None, name = None):
    # function for training the friction prediction model
    
    # establish training transforms for image preprocessing
    train_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.1, 0.1, 0.1, 0.1),
        transforms.RandomRotation((-4, 4)),
        transforms.Resize((324, 324)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    ])
    
    # initialise base net (feature backbone + point estimate head)
    base_net = create_base_net()
    # initialise prediction interval head
    pi_head = PIHead(input_size=base_net.feature_dim + 1)
    # initialise the full model
    model = FrictionPredictionNet(base_net, pi_head, save_path, name)

    # if no path to test file provided, train on training data and evaluate on validation data
    if test_path is None:
        model.train(params_path, [train_path], [val_path], train_transforms)
    # if a test path is provided, train on combined training and validation data, evaluate on
    # test data
    else:
        model.train(params_path, [train_path, val_path], [test_path], train_transforms)


if __name__ == "__main__":
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1) if torch.cuda.is_available() else None
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1 and torch.cuda.is_available():
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--params", help="path to params file", required = True)
    ap.add_argument("-tr", "--train", help="path to training file", required = True)
    ap.add_argument("-v", "--val", help="path to validation file", required = True)
    ap.add_argument("-te", "--test", help="path to test file")
    ap.add_argument("-s", "--save", help="path to directory for saving models and results")
    ap.add_argument("-n", "--name", help="name of the trained model")
    args = vars(ap.parse_args())
    print(args)
    train(args["params"], args["train"], args["val"], args["test"], args["save"], args["name"])
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
