from torch.utils.data.dataset import Dataset
import csv


def _load_friction_csv_files(csv_files):
    image_paths = []
    friction_values = []

    for csv_file in csv_files:
        with open(csv_file, newline="") as file:
            reader = csv.reader(file)
            for row in reader:
                if len(row) < 2:
                    continue

                try:
                    friction = float(row[1])
                except ValueError:
                    continue

                image_paths.append(row[0])
                friction_values.append(friction)

    return image_paths, friction_values
import numpy as np
from PIL import Image
import torch


class FrictionDataset(Dataset):
    # implementation of the dataset used in the study.
    def __init__(self, data_paths, transform):
        # Load large CSV files without pandas to avoid parser failures when
        # multiple DDP ranks read the same file concurrently.
        img_paths, grip_values = _load_friction_csv_files(data_paths)
        self.data_len = len(img_paths)
        self.img_path = np.asarray(img_paths)
        self.grip = np.asarray(grip_values, dtype=np.float32)
        self.friction_factor = self.grip
 
        self.transform = transform
    
    def __getitem__(self, index):
        img_path = self.img_path[index]
        img = Image.open(img_path).convert("RGB")
        # get friction factor
        ff = self.friction_factor[index]
        ff = np.float32(ff)
        # transform image 
        img = self.transform(img)
        
        return (img, ff)

    def __len__(self):
        return self.data_len
