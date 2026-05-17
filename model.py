import torch
import torch.distributed as dist
import torchvision.transforms as transforms
import torch.nn as nn

_original_ddp = nn.parallel.DistributedDataParallel


def _distributed_data_parallel_without_buffer_broadcast(*args, **kwargs):
    kwargs.setdefault("broadcast_buffers", False)
    return _original_ddp(*args, **kwargs)


nn.parallel.DistributedDataParallel = _distributed_data_parallel_without_buffer_broadcast
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import time
import json
import os
from tqdm import tqdm
from scipy.stats import truncnorm

from friction_dataset import FrictionDataset
from loss import trunc_gauss_log_loss

class SIWNet:
    # implementation of the SIWNet model
    def __init__(self, base_net, pi_head, save_path = None, name = None):

        self.base_net = base_net
        self.pi_head = pi_head
        self.is_distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.is_distributed else 0
        self.world_size = dist.get_world_size() if self.is_distributed else 1
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0)) if self.is_distributed else 0
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(self.device)
        self.base_net.to(self.device)
        self.pi_head.to(self.device)
        if self.is_distributed:
            self.base_net = nn.parallel.DistributedDataParallel(self.base_net, device_ids = [self.local_rank])
            self.pi_head = nn.parallel.DistributedDataParallel(self.pi_head, device_ids = [self.local_rank])

        self.save_path = save_path

        if name is None:
            self.name = str(int(time.time()))
        else:
            self.name = name

        self.test_transforms = transforms.Compose([
            transforms.Resize((324, 324)),
            transforms.ToTensor(),
            transforms.Normalize((0.545316, 0.549894, 0.529659),
                (0.181537, 0.180682, 0.18358))
        ])

        self.params = None
        self.train_transforms = None

    def load_weights(self, path_base, path_pi):
        # function for loading pretrained weights to the model
        self._load_state_dict(self.base_net, torch.load(path_base, map_location = self.device, weights_only = True))
        self._load_state_dict(self.pi_head, torch.load(path_pi, map_location = self.device, weights_only = True))
        print("Loaded weights")

    @staticmethod
    def _unwrap(module):
        return module.module if hasattr(module, "module") else module

    @classmethod
    def _state_dict(cls, module):
        return cls._unwrap(module).state_dict()

    @classmethod
    def _load_state_dict(cls, module, state_dict):
        cls._unwrap(module).load_state_dict(state_dict)

    def _progress_bar(self, loader, epoch, stage):
        if self.rank != 0:
            return loader
        return tqdm(
            loader,
            desc = f"{stage} epoch {epoch + 1}/{self.params['epochs']}",
            leave = False,
            dynamic_ncols = True
        )

    @staticmethod
    def _prediction_interval_metrics(predictions, stds, labels, interval_width = 0.90):
        predictions = np.asarray(predictions).reshape(-1)
        stds = np.clip(np.asarray(stds).reshape(-1), 1e-4, None)
        labels = np.asarray(labels).reshape(-1)

        a = (0.0 - predictions) / stds
        b = (1.0 - predictions) / stds
        q = interval_width / 2.0
        mode_p = truncnorm.cdf(predictions, a, b, loc = predictions, scale = stds)

        lower_q = mode_p - q
        upper_q = mode_p + q
        lower_q = np.where(lower_q < 0.0, 0.0, lower_q)
        upper_q = np.where(mode_p - q < 0.0, interval_width, upper_q)
        upper_q = np.where(upper_q > 1.0, 1.0, upper_q)
        lower_q = np.where(mode_p + q > 1.0, 1.0 - interval_width, lower_q)

        lows = truncnorm.ppf(lower_q, a, b, loc = predictions, scale = stds)
        highs = truncnorm.ppf(upper_q, a, b, loc = predictions, scale = stds)
        covered = (labels >= lows) & (labels <= highs)

        return {
            "picp": float(np.mean(covered)),
            "mpiw": float(np.mean(highs - lows)),
            "mean_std": float(np.mean(stds)),
            "median_std": float(np.median(stds))
        }

    @classmethod
    def _select_std_scale(cls, predictions, stds, labels, target_coverage = 0.90):
        scales = np.concatenate([
            np.linspace(0.25, 1.0, 16),
            np.linspace(1.1, 4.0, 30),
            np.linspace(4.25, 8.0, 16)
        ])
        candidates = []
        for scale in scales:
            metrics = cls._prediction_interval_metrics(
                predictions,
                stds * scale,
                labels,
                interval_width = target_coverage
            )
            candidates.append((scale, metrics))

        valid = [(scale, metrics) for scale, metrics in candidates if metrics["picp"] >= target_coverage]
        if valid:
            return min(valid, key = lambda item: item[1]["mpiw"])
        return min(candidates, key = lambda item: abs(item[1]["picp"] - target_coverage))

    def train(self, params_path, train_path, test_path, train_transforms):
        # function for training the model

        # read parameters from file
        with open(params_path) as params_json:
            self.params = json.load(params_json)

        # initialise dataloaders
        batch_size = self.params["batch_size"]
        num_workers = self.params["num_workers"]
        self.trainset = FrictionDataset(train_path, train_transforms)
        self.train_sampler = None
        if self.is_distributed:
            self.train_sampler = torch.utils.data.distributed.DistributedSampler(
                self.trainset,
                num_replicas = self.world_size,
                rank = self.rank,
                shuffle = True
            )
        self.trainloader = torch.utils.data.DataLoader(dataset = self.trainset, 
            batch_size = batch_size, shuffle = self.train_sampler is None,
            sampler = self.train_sampler, num_workers = num_workers, pin_memory = torch.cuda.is_available())
        self.testset = FrictionDataset(test_path, self.test_transforms)
        self.testloader = torch.utils.data.DataLoader(dataset = self.testset, 
            batch_size = batch_size, shuffle = False, num_workers = num_workers, pin_memory = torch.cuda.is_available())
        # store provided image augmentation routine
        self.train_transforms = train_transforms 
        
        # train base net, and then train PI head
        if self.rank == 0:
            print("Training: " + self.name)
        self._train_base_net()
        self._train_pi_head()

    def _train_base_net(self):
        # function for training the base net

        # check that required initialisations have been made
        if self.params is None or self.train_transforms is None:
            print("Parameters or training image transforms not initialised")
            return
        
        criterion = nn.MSELoss()
        optimizer = optim.SGD(self.base_net.parameters(), lr = self.params["base_lr"], 
                momentum = 0.9, weight_decay = self.params["base_wd"])
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size = self.params["lr_step_size"],
            gamma = self.params["lr_gamma"]
        )
        
        # perform training on provided data
        if self.rank == 0:
            print("Training base net")
        self.base_net.train()
        for epoch in range(self.params["epochs"]):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)
            # loop through training data  
            progress = self._progress_bar(self.trainloader, epoch, "base")
            for i, (img, label) in enumerate(progress):
                optimizer.zero_grad()
                img, label = img.to(self.device), label.to(self.device) 
                # base net outputs the point estimate as well as the features
                prediction, features = self.base_net(img)                 
                label = torch.unsqueeze(label, 1)
                loss = criterion(prediction, label)
                loss.backward()
                optimizer.step()
                if self.rank == 0:
                    progress.set_postfix(loss = f"{loss.item():.4f}", lr = f"{optimizer.param_groups[0]['lr']:.2e}")

            scheduler.step()

        # test on provided data
        if self.rank == 0:
            self.base_net.eval()
            with torch.no_grad():
                # list for saving errors
                test_error = []
                # loop through testing data
                for i, (img, label) in enumerate(self.testloader):
                    img, label = img.to(self.device), label.to(self.device) 
                    prediction, _ = self.base_net(img)
                    label = torch.unsqueeze(label, 1)

                    prediction_np = prediction.cpu().numpy()
                    label_np = label.cpu().numpy()
                    abs_error = np.abs(prediction_np - label_np)
                    for j in range(len(abs_error)):
                        test_error.append(abs_error[j])
                
                # compute error metrics from stored errors
                test_error = np.array(test_error)
                mae = np.mean(test_error)
                mse = np.mean(test_error**2)
                rmse = np.sqrt(mse)
                
                # if a path is provided, save the base net weights and result
                print("MAE:", mae, "MSE:", mse, "RMSE:", rmse)
                if self.save_path is None:
                    print("Not saving base model, no path provided")
                else:
                    # save model
                    torch.save(self._state_dict(self.base_net), self.save_path + self.name + "_base.pth")
                    # save results
                    with open(self.save_path + "results_base.csv", 'a') as f:
                        f.write(self.name + "(MAE, MSE, RMSE),")
                        f.write(str(mae) + ',')
                        f.write(str(mse) + ',')
                        f.write(str(rmse) + '\n')
        if self.is_distributed:
            dist.barrier()

    def _train_pi_head(self):
        # function for training the PI head
        
        # check necessary initialisations
        if self.params is None or self.train_transforms is None:
            print("Parameters or training image transforms not initialised")
            return

        criterion = trunc_gauss_log_loss
        optimizer = optim.SGD(self.pi_head.parameters(), lr = self.params["pi_lr"], 
                momentum = 0.9, weight_decay = self.params["pi_wd"])
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size = self.params["lr_step_size"],
            gamma = self.params["lr_gamma"]
        )
        
        # set PI head to training mode and base net to evaluation mode
        self.pi_head.train()
        self.base_net.eval()
        
        # train on provided data
        if self.rank == 0:
            print("Training PI head")
        for epoch in range(self.params["epochs"]):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)
            # loop through training data 
            progress = self._progress_bar(self.trainloader, epoch, "pi")
            for i, (img, label) in enumerate(progress):
                img, label = img.to(self.device), label.to(self.device) 
                # run prediction for friction, disable gradients as base net is frozen
                with torch.no_grad():
                    prediction, features = self.base_net(img)                
     
                optimizer.zero_grad()
                # dropout on features
                features = F.dropout(features, self.params["pi_drp"], training = self.pi_head.training)
                # concatenate features and point estimate for PI head input
                pi_input = torch.cat((features, prediction), 1)
                # predict standard deviation with PI head
                std = self.pi_head(pi_input)

                label = torch.unsqueeze(label, 1)
                residual_target = torch.abs(prediction.detach() - label)
                loss = criterion(prediction, std, label, residual_target = residual_target)
                loss.backward()
                optimizer.step()
                if self.rank == 0:
                    progress.set_postfix(loss = f"{loss.item():.4f}", lr = f"{optimizer.param_groups[0]['lr']:.2e}")

            scheduler.step()

        # test on provided data
        if self.rank == 0:
            self.pi_head.eval()
            self.base_net.eval()
            with torch.no_grad():
                # initialise loss accumulator
                loss_val = 0
                loss_batches = 0
                predictions_all = []
                stds_all = []
                labels_all = []
                # loop through testing data
                for i, (img, label) in enumerate(self.testloader):
                    img, label = img.to(self.device), label.to(self.device) 
                    # point estimate and features from base net
                    prediction, features = self.base_net(img)
                    # concatenate as PI head input
                    pi_input = torch.cat((features, prediction), 1)
                    # PI head predicts standard deviation
                    std = self.pi_head(pi_input)
                    
                    label = torch.unsqueeze(label, 1) 
                    residual_target = torch.abs(prediction.detach() - label)
                    loss = criterion(prediction, std, label, residual_target = residual_target)
                    loss_val += loss.item()
                    loss_batches += 1
                    predictions_all.append(prediction.cpu().numpy())
                    stds_all.append(std.cpu().numpy())
                    labels_all.append(label.cpu().numpy())
                
                # if path provided, save model and result
                loss_mean = loss_val / max(loss_batches, 1)
                predictions_all = np.concatenate(predictions_all, axis = 0)
                stds_all = np.concatenate(stds_all, axis = 0)
                labels_all = np.concatenate(labels_all, axis = 0)
                pre_metrics_90 = self._prediction_interval_metrics(
                    predictions_all,
                    stds_all,
                    labels_all,
                    interval_width = 0.90
                )
                scale, selected_metrics_90 = self._select_std_scale(
                    predictions_all,
                    stds_all,
                    labels_all,
                    target_coverage = 0.90
                )
                self._unwrap(self.pi_head).std_scale.fill_(float(scale))
                stds_all = stds_all * float(scale)
                metrics_90 = self._prediction_interval_metrics(
                    predictions_all,
                    stds_all,
                    labels_all,
                    interval_width = 0.90
                )
                print("PI loss:", loss_mean)
                print("Selected std scale:", float(scale), "pre-calibration PICP:", pre_metrics_90["picp"])
                print(
                    "90% interval PICP:",
                    metrics_90["picp"],
                    "MPIW:",
                    metrics_90["mpiw"],
                    "mean std:",
                    metrics_90["mean_std"]
                )
                if self.save_path is None:
                    print("Not saving PI head, no path provided")
                else:
                    # save model
                    torch.save(self._state_dict(self.pi_head), self.save_path + self.name + "_pi.pth")
                    # save results
                    with open(self.save_path + "results_pi.csv", 'a') as f:
                        f.write(self.name + ',')
                        f.write(str(loss_mean) + ',')
                        f.write(str(metrics_90["picp"]) + ',')
                        f.write(str(metrics_90["mpiw"]) + ',')
                        f.write(str(metrics_90["mean_std"]) + ',')
                        f.write(str(metrics_90["median_std"]) + ',')
                        f.write(str(scale) + '\n')
        if self.is_distributed:
            dist.barrier()
    
    def inference(self, img):
        # function for performing inference on provided image

        # base net and PI head to evaluation mode
        self.base_net.eval()
        self.pi_head.eval()
        with torch.no_grad():
            # apply transforms to rescale and normalise image
            img = self.test_transforms(img)
            # add a dimension for poper format (batch size)
            img = torch.unsqueeze(img, 0)
            img = img.to(self.device)
            # point estimate and features from base net
            prediction, features = self.base_net(img)
            # concatenate to create PI head input
            pi_input = torch.cat((features, prediction), 1)
            # predict standard deviation with PI head
            std = self.pi_head(pi_input)

        return prediction, std
