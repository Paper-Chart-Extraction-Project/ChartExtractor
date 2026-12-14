"""A module containing functions that transform images."""

import cv2
import numpy as np


def letterbox(
    img_data: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    fill_value: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, tuple[float, float]]:
    """Resizes and reshapes images while maintaining aspect ratio by adding padding.

    Args:
        img_data (np.ndarray):
            An image read by cv2.imread().
        new_shape (Tuple):
            The new shape to letterbox the image to.
        fill_value (Tuple):
            A tuple encoding the rgb value for the pad to use.

    Returns:
        A new image that is has been resized and padded on the top and bottom to
        match the new_shape.
    """
    shape = img_data.shape[:2]  # current shape [height, width]

    # Scale ratio (new / old)
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

    # Compute padding
    new_unpad = round(shape[1] * ratio), round(shape[0] * ratio)
    dw, dh = (
        (new_shape[1] - new_unpad[0]) / 2,
        (new_shape[0] - new_unpad[1]) / 2,
    )  # wh padding

    if shape[::-1] != new_unpad:  # resize
        img_data = cv2.resize(img_data, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = round(dh - 0.1), round(dh + 0.1)
    left, right = round(dw - 0.1), round(dw + 0.1)
    image = cv2.copyMakeBorder(
        img_data, top, bottom, left, right, cv2.BORDER_CONSTANT, value=fill_value
    )

    return image, (top, left)
