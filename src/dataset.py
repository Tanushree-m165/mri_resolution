
import os
import cv2
import torch
from torch.utils.data import Dataset


class MRIDataset(Dataset):

    def __init__(self, folder, scale=4):
        self.scale = scale

        self.images = [
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):

        image = cv2.imread(
            self.images[index],
            cv2.IMREAD_GRAYSCALE
        )

        image = cv2.resize(image, (256, 256))
        image = image.astype("float32") / 255.0

        low_res = cv2.resize(
            image,
            (256 // self.scale, 256 // self.scale),
            interpolation=cv2.INTER_CUBIC
        )

        high_res = torch.from_numpy(image).unsqueeze(0)
        low_res = torch.from_numpy(low_res).unsqueeze(0)

        return low_res, high_res
