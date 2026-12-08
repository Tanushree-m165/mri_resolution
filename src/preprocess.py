
import os
import cv2
import torchio as tio
import numpy as np


dataset = tio.datasets.IXITiny(root="data/IXITiny")

folders = ["data/train", "data/valid", "data/test"]

for folder in folders:
    os.makedirs(folder, exist_ok=True)


count = 0

for index, subject in enumerate(dataset):

    image = subject["image"].data

    # Select first MRI volume
    volume = image[0].numpy()

    # Normalize MRI intensity
    volume = volume - volume.min()
    volume = volume / (volume.max() + 1e-8)

    # Extract middle slices
    depth = volume.shape[2]

    for z in range(depth // 2 - 5, depth // 2 + 6):

        slice_img = volume[:, :, z]

        slice_img = (slice_img * 255).astype(np.uint8)

        # Resize image
        slice_img = cv2.resize(slice_img, (256, 256))

        # Split subjects into train, validation and test
        if index < 450:
            folder = "data/train"
        elif index < 510:
            folder = "data/valid"
        else:
            folder = "data/test"

        filename = os.path.join(
            folder, f"mri_{index}_{z}.png"
        )

        cv2.imwrite(filename, slice_img)
        count += 1


print("Preprocessing completed!")
print("Total PNG images:", count)
