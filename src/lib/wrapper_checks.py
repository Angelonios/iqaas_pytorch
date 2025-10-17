import os

import cv2
from lib.model import REQUIRES_SAME_SHAPE


def images_have_same_sizes(input_path: str, reference_path: str) -> bool:
    input_image = cv2.imread(input_path)
    reference_image = cv2.imread(reference_path)
    return input_image.shape[:2] == reference_image.shape[:2]


def is_folder(path: str) -> bool:
    return os.path.isdir(path)


def need_same_sized_images(model_name: str) -> bool:
    return model_name in REQUIRES_SAME_SHAPE
