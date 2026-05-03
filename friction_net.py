import os
import sys
import torch
import torchvision.transforms as transforms
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import time
import json
import torch.distributed as dist

from friction_dataset import FrictionDataset
from loss import trunc_gauss_log_loss

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class FrictionPredictionNet:
    # model wrapper for friction prediction and uncertainty estimation
    def __init__(self, base_net, pi_head, save_path=None, name=None):
        self.base_net = base_net
        self.pi_head = pi_head
        self.is_distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.is_distributed else 0
        self.world_size = dist.get_world_size() if self.is_distributed else 1
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0)) if torch.cuda.is_available() else 0
        self.device = torch.device(f"cuda:{self.local_rank}" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(self.device)
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.use_amp = torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.base_net = self._move_and_wrap(self.base_net)
        self.pi_head = self._move_and_wrap(self.pi_head)

        self.save_path = save_path

        if name is None:
            self.name = str(int(time.time()))
        else:
            self.name = name

        self.test_transforms = transforms.Compose([
            transforms.Resize((324, 324)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        ])

        self.params = None
        self.train_transforms = None

    def _move_and_wrap(self, module):
        module = module.to(self.device)
        if self.is_distributed:
            module = nn.parallel.DistributedDataParallel(
                module,
                device_ids=[self.local_rank] if torch.cuda.is_available() else None,
                output_device=self.local_rank if torch.cuda.is_available() else None,
                find_unused_parameters=False,
            )
        return module

    @staticmethod
    def _state_dict(module):
        return module.module.state_dict() if hasattr(module, "module") else module.state_dict()

    @staticmethod
    def _load_state_dict(module, state_dict):
        target = module.module if hasattr(module, "module") else module
        target.load_state_dict(state_dict)

    @staticmethod
    def _unwrap(module):
        return module.module if hasattr(module, "module") else module

    def _set_base_trainable(self, train_backbone):
        base = self._unwrap(self.base_net)
        for param in base.backbone.features.parameters():
            param.requires_grad = train_backbone
        for param in base.regressor.parameters():
            param.requires_grad = True

    def _base_parameters(self, train_backbone):
        base = self._unwrap(self.base_net)
        if train_backbone:
            return [p for p in base.parameters() if p.requires_grad]
        return [p for p in base.regressor.parameters() if p.requires_grad]

    def _progress_iter(self, loader, epoch, stage):
        if self.rank != 0:
            for batch in loader:
                yield batch
            return

        total = len(loader)
        width = 28
        for idx, batch in enumerate(loader, start=1):
            filled = int(width * idx / max(total, 1))
            bar = "=" * filled + "." * (width - filled)
            msg = f"\r{stage} | epoch {epoch + 1}/{self.params['epochs']} [{bar}] {idx}/{total}"
            sys.stdout.write(msg)
            sys.stdout.flush()
            yield batch
        sys.stdout.write("\n")
        sys.stdout.flush()

    def load_weights(self, path_base, path_pi):
        try:
            base_state = torch.load(path_base, map_location=self.device, weights_only=True)
            pi_state = torch.load(path_pi, map_location=self.device, weights_only=True)
        except TypeError:
            base_state = torch.load(path_base, map_location=self.device)
            pi_state = torch.load(path_pi, map_location=self.device)
        self._load_state_dict(self.base_net, base_state)
        self._load_state_dict(self.pi_head, pi_state)
        print("Loaded weights")

    def train(self, params_path, train_path, test_path, train_transforms):
        # function for training the friction prediction model
        with open(params_path) as params_json:
            self.params = json.load(params_json)
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)
        batch_size = self.params.get("batch_size", 64)
        num_workers = self.params.get("num_workers", 8)
        if self.is_distributed:
            batch_size = max(1, batch_size // self.world_size)
            num_workers = max(2, num_workers // self.world_size)
        self.trainset = FrictionDataset(train_path, train_transforms)
        train_sampler = None
        if self.is_distributed:
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                self.trainset,
                num_replicas=self.world_size,
                rank=self.rank,
                shuffle=True,
                drop_last=True,
            )
        self.trainloader = torch.utils.data.DataLoader(
            dataset=self.trainset,
            batch_size=batch_size,
            shuffle=train_sampler is None,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            drop_last=self.is_distributed,
        )
        self.testset = FrictionDataset(test_path, self.test_transforms)
        self.testloader = torch.utils.data.DataLoader(
            dataset=self.testset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
        )
        self.train_transforms = train_transforms
        self.train_sampler = train_sampler

        if self.rank == 0:
            print("Training: " + self.name)
        self._train_base_net()
        self._train_pi_head()

    def _train_base_net(self):
        if self.params is None or self.train_transforms is None:
            print("Parameters or training image transforms not initialised")
            return

        criterion = nn.MSELoss()
        freeze_epochs = int(self.params.get("freeze_epochs", 10))
        total_epochs = int(self.params["epochs"])
        stage1_epochs = max(0, min(freeze_epochs, total_epochs))
        stage2_epochs = max(0, total_epochs - stage1_epochs)

        if self.rank == 0:
            print("Training base net")
        if stage1_epochs > 0:
            if self.rank == 0:
                print(f"Stage 1: training regressor only for {stage1_epochs} epochs")
            self._set_base_trainable(train_backbone=False)
            optimizer = optim.SGD(
                self._base_parameters(train_backbone=False),
                lr=self.params["base_lr"],
                momentum=0.9,
                weight_decay=self.params["base_wd"],
            )
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, stage1_epochs // 2), gamma=0.1)
            self._run_base_epochs(criterion, optimizer, scheduler, 0, stage1_epochs, "base-stage1")

        if stage2_epochs > 0:
            if self.rank == 0:
                print(f"Stage 2: fine-tuning backbone for {stage2_epochs} epochs")
            self._set_base_trainable(train_backbone=True)
            optimizer = optim.SGD(
                self._base_parameters(train_backbone=True),
                lr=self.params["base_lr"] * float(self.params.get("finetune_lr_scale", 0.1)),
                momentum=0.9,
                weight_decay=self.params["base_wd"],
            )
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, stage2_epochs // 2), gamma=0.1)
            self._run_base_epochs(criterion, optimizer, scheduler, stage1_epochs, total_epochs, "base-stage2")

        self.base_net.eval()
        if self.is_distributed and self.rank != 0:
            return
        with torch.no_grad():
            test_error = []
            for i, (img, label) in enumerate(self.testloader):
                img, label = img.to(self.device, non_blocking=True), label.to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    prediction, _ = self.base_net(img)
                label = torch.unsqueeze(label, 1)

                prediction_np = prediction.cpu().numpy()
                label_np = label.cpu().numpy()
                abs_error = np.abs(prediction_np - label_np)
                for j in range(len(abs_error)):
                    test_error.append(abs_error[j])

            test_error = np.array(test_error)
            mae = np.mean(test_error)
            mse = np.mean(test_error**2)
            rmse = np.sqrt(mse)

            print("MAE:", mae, "MSE:", mse, "RMSE:", rmse)
            if self.save_path is None:
                print("Not saving base model, no path provided")
            else:
                torch.save(self._state_dict(self.base_net), os.path.join(self.save_path, self.name + "_base.pth"))
                with open(os.path.join(self.save_path, "results_base.csv"), "a") as f:
                    f.write(self.name + "(MAE, MSE, RMSE),")
                    f.write(str(mae) + ",")
                    f.write(str(mse) + ",")
                    f.write(str(rmse) + "\n")

    def _run_base_epochs(self, criterion, optimizer, scheduler, epoch_start, epoch_end, stage_name):
        self.base_net.train()
        for epoch in range(epoch_start, epoch_end):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)
            if self.rank == 0:
                print(f"Epoch {epoch + 1}/{self.params['epochs']}")
            for i, (img, label) in enumerate(self._progress_iter(self.trainloader, epoch, stage_name)):
                optimizer.zero_grad(set_to_none=True)
                img, label = img.to(self.device, non_blocking=True), label.to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    prediction, features = self.base_net(img)
                    label = torch.unsqueeze(label, 1)
                    loss = criterion(prediction.float(), label.float())
                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
            scheduler.step()

    def _train_pi_head(self):
        if self.params is None or self.train_transforms is None:
            print("Parameters or training image transforms not initialised")
            return

        criterion = trunc_gauss_log_loss
        optimizer = optim.SGD(
            self.pi_head.parameters(),
            lr=self.params["pi_lr"],
            momentum=0.9,
            weight_decay=self.params["pi_wd"],
        )
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)

        self.pi_head.train()
        self.base_net.eval()

        if self.rank == 0:
            print("Training PI head")
        for epoch in range(self.params["epochs"]):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)
            if self.rank == 0:
                print(f"Epoch {epoch + 1}/{self.params['epochs']}")
            for i, (img, label) in enumerate(self._progress_iter(self.trainloader, epoch, "pi")):
                img, label = img.to(self.device, non_blocking=True), label.to(self.device, non_blocking=True)
                with torch.no_grad():
                    with torch.amp.autocast("cuda", enabled=self.use_amp):
                        prediction, features = self.base_net(img)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    features = F.dropout(features, self.params["pi_drp"])
                    pi_input = torch.cat((features, prediction), 1)
                    std = self.pi_head(pi_input)

                label = torch.unsqueeze(label, 1)
                loss = criterion(prediction.float(), std.float(), label.float())
                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()

            scheduler.step()

        self.pi_head.eval()
        self.base_net.eval()
        if self.is_distributed and self.rank != 0:
            return
        with torch.no_grad():
            loss_val = 0
            for i, (img, label) in enumerate(self.testloader):
                img, label = img.to(self.device, non_blocking=True), label.to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    prediction, features = self.base_net(img)
                    pi_input = torch.cat((features, prediction), 1)
                    std = self.pi_head(pi_input)

                label = torch.unsqueeze(label, 1)
                loss = criterion(prediction.float(), std.float(), label.float())
                loss_val += loss.item()

            print("PI loss:", loss_val)
            if self.save_path is None:
                print("Not saving PI head, no path provided")
            else:
                torch.save(self._state_dict(self.pi_head), os.path.join(self.save_path, self.name + "_pi.pth"))
                with open(os.path.join(self.save_path, "results_pi.csv"), "a") as f:
                    f.write(self.name + ",")
                    f.write(str(loss_val) + "\n")

    def inference(self, img):
        self.base_net.eval()
        self.pi_head.eval()
        with torch.no_grad():
            img = self.test_transforms(img)
            img = torch.unsqueeze(img, 0)
            img = img.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                prediction, features = self.base_net(img)
                pi_input = torch.cat((features, prediction), 1)
                std = self.pi_head(pi_input)

        return prediction, std
