"""A wrapper class for onnx yolov11 models."""

import ast
import itertools
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import onnxruntime as ort
from core.detections import (
    BoundingBoxDetection,
    BoundingBoxWithKeypointsDetection,
    KeypointDetection,
)
from core.geometry import Point, Rectangle
from image import Image, letterbox
from pydantic import BaseModel, ConfigDict


class _OnnxYolov11PoseMetadata(BaseModel):
    """A class that handles the parsing and validation of the model metadata."""

    model_config = ConfigDict(frozen=True)

    input_image_width: int
    input_image_height: int
    class_names: dict[int, str]
    keypoint_names: dict[int, list[str]]
    keypoint_dimensions: Literal[2, 3]

    @classmethod
    def from_model_metadata_dictionary(
        cls, model_metadata: dict[str, str]
    ) -> _OnnxYolov11PoseMetadata:
        """Parses and validates pose model metadata.

        Args:
            model_metadata (dict[str, str]):
                The model metadata.
                If using ultralytics, get this by calling
                {model_name}.get_modelmeta().custom_metadata_map.

        Returns:
            An _OnnxYolov11PoseMetadata object containing validated model metadata.
        """
        cls._ensure_model_metadata_exists_and_has_all_keys(model_metadata)
        cls._ensure_batch_is_1(model_metadata)
        cls._ensure_task_is_pose(model_metadata)

        input_image_width, input_image_height = cls._parse_image_width_and_image_height(
            model_metadata
        )
        class_names: dict[int, str] = cls._parse_class_names(model_metadata)
        keypoint_names: dict[int, list[str]] = cls._parse_keypoint_names(model_metadata)
        keypoint_dimensions: Literal[2, 3] = cls._parse_keypoint_dimensions(
            model_metadata
        )

        return _OnnxYolov11PoseMetadata(
            input_image_width=input_image_width,
            input_image_height=input_image_height,
            class_names=class_names,
            keypoint_names=keypoint_names,
            keypoint_dimensions=keypoint_dimensions,
        )

    @staticmethod
    def _ensure_model_metadata_exists_and_has_all_keys(
        metadata: dict[str, str],
    ) -> None:
        """Makes sure the model metadata exists and has all the necessary keys."""
        required_keys: set[str] = {"batch", "imgsz", "kpt_names", "names", "task"}
        existing_keys: set[str] = set(metadata.keys())
        missing_keys: set[str] = required_keys - existing_keys

        if missing_keys:
            raise ValueError(
                "Metadata dictionary for OnnxYolov11PoseModel requires the keys "
                f"{required_keys}, but {missing_keys} were missing."
                f"Keys in model metadata: {existing_keys}."
            )

    @staticmethod
    def _ensure_batch_is_1(metadata: dict[str, str]) -> dict[str, str]:
        """Makes sure that the 'batch' model metadata parameter is set to 1."""
        batch_size: int = int(metadata["batch"])
        if batch_size != 1:
            raise ValueError(
                f"Batch size of OnnxYolov11PoseModel was {batch_size}, "
                "but only a batch size of 1 is supported."
            )
        return metadata

    @staticmethod
    def _ensure_task_is_pose(metadata: dict[str, str]) -> dict[str, str]:
        """Makes sure that the 'task' model metadata parameter is set to 'pose'."""
        task: str = metadata["task"]
        if task != "pose":
            raise ValueError(
                "OnnxYolov11PoseModel operates on 'pose' models, but the task of the "
                f"model supplied was {task}."
            )
        return metadata

    @staticmethod
    def _parse_image_width_and_image_height(
        metadata: dict[str, str],
    ) -> tuple[int, int]:
        """Parses the model input image size from the metadata into image width and height."""
        input_image_size: list[str] = ast.literal_eval(metadata["imgsz"])
        input_image_width: int = int(input_image_size[0])
        input_image_height: int = int(input_image_size[1])

        return (input_image_width, input_image_height)

    @staticmethod
    def _parse_class_names(metadata: dict[str, str]) -> dict[int, str]:
        """Parses the model class names from the model metadata.

        Returns a dictionary mapping the class' index to its name.
        """
        raw_class_names: Any = ast.literal_eval(metadata["names"])
        if not isinstance(raw_class_names, dict):
            raise TypeError(
                "An exception occured while parsing the class names from the model metadata "
                "dictionary.\nExpected the type of the 'names' entry in the model metadata to be "
                f"of type 'dict', but got type {type(raw_class_names)}."
            )

        class_names: dict[int, str] = {
            int(k): str(v) for (k, v) in raw_class_names.items()
        }
        return class_names

    @staticmethod
    def _parse_keypoint_names(metadata: dict[str, str]) -> dict[int, list[str]]:
        """Parses the model keypoint names from the model metadata.

        Returns a dictionary mapping the class' index to an ordered list of strings encoding the
        name of the keypoint for each index.
        """
        raw_keypoint_names: Any = ast.literal_eval(metadata["kpt_names"])
        if not isinstance(raw_keypoint_names, dict):
            raise TypeError(
                "An exception occured while parsing the keypoint names from the model metadata "
                "dictionary.\nExpected the type of the 'kpt_names' entry in the model metadata to "
                f"be of type 'dict', but got type {type(raw_keypoint_names)}."
            )

        keypoint_names: dict[int, list[str]] = {
            int(k): v for (k, v) in raw_keypoint_names.items()
        }
        return keypoint_names

    @staticmethod
    def _parse_keypoint_dimensions(metadata: dict[str, str]) -> Literal[2, 3]:
        """Parses the number of visibility dimensions (2 or 3) from the model metadata."""
        keypoint_shape: tuple[int, int] = ast.literal_eval(metadata["kpt_shape"])

        match keypoint_shape[1]:
            case 2:
                return 2
            case 3:
                return 3
            case _:
                raise ValueError(
                    f"Number of visibility dimensions for onnx model is {keypoint_shape[1]}. "
                    "Valid values are 2 or 3."
                )


class OnnxYolov11PoseModel(BaseModel):
    """Provides a wrapper for a yolov11 ONNX model.

    Currently, this class only supports Yolov11 models that have a batch size of 1.

    Attributes:
        model:
            The underlying onnx model.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: ort.InferenceSession
    metadata: _OnnxYolov11PoseMetadata

    @classmethod
    def from_path(cls, model_weights_filepath: Path) -> OnnxYolov11PoseModel:
        """Initializes the onnx model.

        Args:
            model_weights_filepath (Path):
                The filepath to the model's weights.
        """
        model: ort.InferenceSession = ort.InferenceSession(model_weights_filepath)
        metadata: _OnnxYolov11PoseMetadata = (
            _OnnxYolov11PoseMetadata.from_model_metadata_dictionary(
                model.get_modelmeta().custom_metadata_map
            )
        )

        return OnnxYolov11PoseModel(model=model, metadata=metadata)

    @property
    def size(self) -> tuple[int, int]:
        """The (width, height) of the images that the model runs inference on."""
        return (self.metadata.input_image_width, self.metadata.input_image_height)

    @property
    def input_image_width(self) -> int:
        """The input width of images the model runs inference on."""
        return self.metadata.input_image_width

    @property
    def input_image_height(self) -> int:
        """The input width of images the model runs inference on."""
        return self.metadata.input_image_height

    @property
    def class_names(self) -> dict[int, str]:
        """A dictionary mapping the index of classes to their names."""
        return self.metadata.class_names

    @property
    def keypoint_names(self) -> dict[int, list[str]]:
        """A dictionary mapping the index of classes to an ordered list of keypoint names."""
        return self.metadata.keypoint_names

    @property
    def keypoint_dimensions(self) -> Literal[2, 3]:
        """The number of keypoint visibility dimensions for this onnx model."""
        return self.metadata.keypoint_dimensions

    def __call__(
        self,
        images: Image | list[Image],
        confidence: float = 0.5,
        iou_threshold: float = 0.1,
    ) -> list[list[BoundingBoxWithKeypointsDetection]]:
        """Runs the model on a list of images.

        Args:
            images (Image | list[Image]):
                Either an image or list of images.
            confidence (float):
                The level of confidence below which all detections are culled.
                Default of 0.5.
            iou_threshold (float):
                The intersection over union threshold under which to remove
                detections via non-maximum suppression.

        Returns:
            A list of detections for each image.
        """
        if not isinstance(images, list):
            images = [images]
        detections: list[list[BoundingBoxWithKeypointsDetection]] = [
            self.detect(im, confidence, iou_threshold) for im in images
        ]
        return detections

    def detect(
        self,
        img: Image,
        confidence: float,
        iou_threshold: float,
    ) -> list[BoundingBoxWithKeypointsDetection]:
        """Runs the model on a single image.

        Args:
            img (Image):
                The image to detect on.
            confidence (float):
                The level of confidence below which all detections are culled.
                Default of 0.5.
            iou_threshold (float):
                The intersection over union threshold under which to remove
                detections via non-maximum suppression.

        Returns:
            A list of detections on the image.
        """
        original_im_width: int = img.width
        original_im_height: int = img.height
        img_data: np.ndarray = img.to_ndarray()
        preprocessed_img: np.ndarray = self._preprocess_image(img_data)
        preprocessed_img: np.ndarray = preprocessed_img.transpose((2, 0, 1))
        preprocessed_img: np.ndarray = np.expand_dims(preprocessed_img, axis=0)

        pred_results: np.ndarray = self.model.run(  # pyright: ignore
            None, {"images": preprocessed_img}
        )
        raw_detections: np.ndarray = self._cull_detections(
            pred_results, confidence, iou_threshold
        )
        raw_detections: np.ndarray = self._scale_detections_back_to_input_size(
            raw_detections, original_im_width, original_im_height
        )
        detections: list[BoundingBoxWithKeypointsDetection] = (
            self._parse_detections_array_into_detection_objects(raw_detections)
        )
        return detections

    def _preprocess_image(
        self,
        raw_img_data: np.ndarray,
        resize_method: Literal["resize", "letterbox"] = "resize",
    ) -> np.ndarray:
        """Preprocesses an image for running in a yolov11 model.

        Args:
            img_data (np.ndarray):
                The data from the image we wish to process.
            resize_method (Literal):
                Determines the method of resizing the image.
                One of ("resize", "letterbox").

        Returns:
            A preprocessed image.
        """
        if resize_method == "letterbox":
            img_data, _ = letterbox(
                raw_img_data, (self.input_image_width, self.input_image_height)
            )
        else:
            img_data: np.ndarray = cv2.resize(
                raw_img_data,
                (self.input_image_width, self.input_image_height),
                interpolation=cv2.INTER_LINEAR,
            )
        img_data: np.ndarray = cv2.cvtColor(img_data, cv2.COLOR_BGR2RGB)
        img_data = img_data.astype(np.float32)
        img_data /= 255.0
        return img_data

    def _cull_detections(
        self,
        pred_results: np.ndarray,
        confidence_threshold: float,
        iou_threshold: float,
    ) -> np.ndarray:
        """Removes low confidence detections and performs non-maximum supporession.

        Args:
            pred_results (np.ndarray):
                The raw predictions from the onnx model.
            confidence (float):
                The level of confidence below which all detections are culled.
                Default of 0.5.
            iou_threshold (float):
                The intersection over union threshold under which to remove
                detections via non-maximum suppression.

        Returns:
            A list of Detection objects.
        """
        # Assuming raw_output has shape (1, 84, 8400)
        predictions = np.squeeze(pred_results).T  # Shape becomes (8400, 84)

        # Validate that the number of values expected is the number we got.
        num_classes: int = len(self.class_names)
        num_keypoints: int = len(self.keypoint_names[0])
        num_keypoint_dims: int = self.keypoint_dimensions

        expected_num_values_per_line: int = (
            4 + num_classes + num_keypoint_dims * num_keypoints
        )

        if predictions.shape[1] != expected_num_values_per_line:
            raise ValueError(
                f"Shape of predictions ({predictions.shape}) did not match the expected number of "
                f"values computed from the metadata ({expected_num_values_per_line})."
            )

        # Parse the boxes, scores, and keypoints.
        # The box is the first four items, followed by a float for every bounding box class
        # Then either 2 floats per keypoint for keypoints without visibility and 3 floats per
        # keypoint for keypoints with visibility (x, y, confidence of visibility).
        # For the purposes of culling, the keypoints are not mapped here.
        boxes = predictions[:, :4]  # cx, cy, w, h
        scores = predictions[:, 4 : num_classes + 4]  # Class probabilities

        # Get highest class score and index for each of the 8400 candidates
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)

        # Filter out low-confidence predictions
        mask = confidences > confidence_threshold
        boxes = boxes[mask]
        confidences = confidences[mask]
        class_ids = class_ids[mask]

        # Convert (cx, cy, w, h) to (x_min, y_min, w, h) for OpenCV NMS
        boxes_xywh = boxes.copy()
        boxes_xywh[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        boxes_xywh[:, 1] = boxes[:, 1] - boxes[:, 3] / 2

        indices = cv2.dnn.NMSBoxes(
            boxes_xywh.tolist(),
            confidences.tolist(),
            score_threshold=0.25,
            nms_threshold=0.45,
        )

        return predictions[mask][indices]

    def _scale_detections_back_to_input_size(
        self,
        detections: np.ndarray,
        original_im_width: int,
        original_im_height: int,
    ) -> np.ndarray:
        """Scales the detections back to the original image's size.

        Currently only works with when scale_method is "resize".

        Args:
            detections (np.ndarray):
                The predictions as a numpy ndarray.
            original_im_width (int):
                The width of the image.
            original_im_height (int):
                The height of the image.
        Returns:
            The detections which have been rescaled to their original image.
        """
        width_scalar: float = original_im_width / self.input_image_width
        height_scalar: float = original_im_height / self.input_image_height

        detections[:, 0] *= width_scalar
        detections[:, 1] *= height_scalar
        detections[:, 2] *= width_scalar
        detections[:, 3] *= height_scalar

        return detections

    def _parse_detections_array_into_detection_objects(
        self, detections_array: np.ndarray
    ) -> list[BoundingBoxWithKeypointsDetection]:
        """Parses the numpy array of detections into BoundingBoxDetection objects."""
        num_classes: int = len(self.class_names)

        bbox_w_kpts_detections: list[BoundingBoxWithKeypointsDetection] = []

        for det in detections_array:
            box = det[:4]
            class_scores = det[4 : num_classes + 4]
            kpts = det[num_classes + 4 :]

            bbox_detection: BoundingBoxDetection = BoundingBoxDetection(
                rectangle=Rectangle.from_center_xywh(
                    x_center=box[0],
                    y_center=box[1],
                    width=box[2],
                    height=box[3],
                ),
                category_scores=class_scores,
            )

            keypoint_names: list[str] = self.keypoint_names[
                bbox_detection.top_category_id
            ]
            match self.keypoint_dimensions:
                case 2:
                    kpt_detections: list[KeypointDetection] = [
                        KeypointDetection(
                            point=Point(x=kptd[0], y=kptd[1]), confidence=1.0
                        )
                        for kptd in itertools.batched(kpts, 2)
                    ]
                case 3:
                    kpt_detections: list[KeypointDetection] = [
                        KeypointDetection(
                            point=Point(x=kptd[0], y=kptd[1]),
                            confidence=kptd[2],
                            classification=keypoint_names[kpt_ix],
                        )
                        for (kpt_ix, kptd) in enumerate(itertools.batched(kpts, 3))
                    ]
            bbox_w_kpts_detection = BoundingBoxWithKeypointsDetection(
                bounding_box_detection=bbox_detection,
                keypoint_detections=kpt_detections,
            )
            bbox_w_kpts_detections.append(bbox_w_kpts_detection)

        return bbox_w_kpts_detections
