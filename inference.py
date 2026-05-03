import numpy as np
import itertools
import argparse
import torch
import torchvision.transforms as transforms
from PIL import Image
import os

from base import create_base_net
from pihead import PIHead
from friction_net import FrictionPredictionNet
from friction_dataset import denormalize_friction, FRICTION_MIN, FRICTION_MAX
from utils import plot_trunc_norm

def inference(path_wb, path_pi, img_path, save_path):
    # function to perform inference with the friction prediction model
    
    # initialise base network, PI head, and full model
    base_net = create_base_net()
    pi_head = PIHead(input_size=base_net.feature_dim + 1)
    model = FrictionPredictionNet(base_net, pi_head)
    
    # load weights from provided paths
    model.load_weights(path_wb, path_pi)
    if save_path:
        os.makedirs(save_path, exist_ok=True)
    # define path for displaying result
    result_path = os.path.join(save_path, os.path.basename(img_path).split('.')[0] + ".pdf")

    # read provided image
    img = Image.open(img_path).convert("RGB")
    # perform inference
    pred, std = model.inference(img)
    # acquire values from tensor output
    pred = pred.item()
    std = std.item()
    # convert back to actual friction scale for display
    pred_real = denormalize_friction(pred)
    std_real = std * (FRICTION_MAX - FRICTION_MIN)
    # plot prediction and define prediction interval
    pi = plot_trunc_norm(pred_real, std_real, a=FRICTION_MIN, b=FRICTION_MAX, name = result_path) 
    # print results
    print("Predicted friction factor:", pred_real)
    print("Predicted standard deviation:", std_real)
    print("Predicted 90% interval:", (pi[0], pi[1]))
    print("Result plotted to: " + result_path)

if __name__ == "__main__":
    torch.manual_seed(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("-wb", "--weights_base", help="path to weights of base net", required = True)
    ap.add_argument("-wp", "--weights_pi", help="path to weights of PI head", required = True)
    ap.add_argument("-i", "--image", help="path to image", required = True)
    ap.add_argument("-s", "--save", help="path to save directory", default = "")
    args = vars(ap.parse_args())
    print(args)
    inference(args["weights_base"], args["weights_pi"], args["image"], args["save"])
