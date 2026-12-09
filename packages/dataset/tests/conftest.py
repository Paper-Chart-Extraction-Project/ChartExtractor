"""A module with test fixtures shared between files."""

import pytest
from core.annotations import (
    BoundingBox,
    BoundingBoxWithKeypoints,
    Keypoint,
    VisibilityStatus,
)
from core.geometry import Point, Rectangle
from image import ImageMetadata

from dataset import AnnotatedImage, DetectVisionDataset, Splits
from dataset.pose_vision_dataset import PoseVisionDataset
from tests.helpers import generate_annotated_image


@pytest.fixture
def dummy_image_metadata() -> ImageMetadata:
    """An ImageMetadata object for testing."""
    return ImageMetadata(path=None)


@pytest.fixture
def detect_vision_dataset(dummy_image_metadata: ImageMetadata) -> DetectVisionDataset:
    """A detect vision dataset for testing."""
    bbox_data: list[tuple[float, float, float, float, str]] = [
        (0.5, 0.5, 0.1, 0.1, "a"),
        (0.2, 0.8, 0.05, 0.07, "b"),
        (0.7, 0.1, 0.02, 0.08, "a"),
    ]
    bboxes: list[BoundingBox] = [
        BoundingBox(rectangle=Rectangle.from_center_xywh(x, y, w, h), category=s)
        for (x, y, w, h, s) in bbox_data
    ]

    ann_ims: list[AnnotatedImage[BoundingBox]] = [
        generate_annotated_image("1", [bboxes[0], bboxes[1]], dummy_image_metadata),
        generate_annotated_image("2", [bboxes[1], bboxes[2]], dummy_image_metadata),
        generate_annotated_image("3", [bboxes[0], bboxes[2]], dummy_image_metadata),
    ]
    splits: Splits = {"train": {"1", "2"}, "val": {"3"}}

    return DetectVisionDataset(annotated_images=ann_ims, splits=splits)


@pytest.fixture
def pose_vision_dataset_no_vis(
    dummy_image_metadata: ImageMetadata,
) -> PoseVisionDataset:
    """A pose vision dataset for testing."""
    bbox_data: list[tuple[float, float, float, float, str]] = [
        (0.5, 0.5, 0.1, 0.1, "a"),
        (0.2, 0.8, 0.05, 0.07, "b"),
        (0.7, 0.1, 0.02, 0.08, "a"),
    ]
    bboxes: list[BoundingBox] = [
        BoundingBox(rectangle=Rectangle.from_center_xywh(x, y, w, h), category=s)
        for (x, y, w, h, s) in bbox_data
    ]
    kpts: list[list[Keypoint]] = [
        [
            Keypoint(
                point=Point(x=0.5, y=0.5),
                category="alpha",
                visibility=VisibilityStatus.VISIBLE,
            ),
            Keypoint(
                point=Point(x=0.49, y=0.51),
                category="beta",
                visibility=VisibilityStatus.VISIBLE,
            ),
        ],
        [
            Keypoint(
                point=Point(x=0.2, y=0.8),
                category="gamma",
                visibility=VisibilityStatus.VISIBLE,
            ),
            Keypoint(
                point=Point(x=0.22, y=0.81),
                category="theta",
                visibility=VisibilityStatus.VISIBLE,
            ),
        ],
        [
            Keypoint(
                point=Point(x=0.7, y=0.1),
                category="alpha",
                visibility=VisibilityStatus.VISIBLE,
            ),
            Keypoint(
                point=Point(x=0.7, y=0.101),
                category="beta",
                visibility=VisibilityStatus.VISIBLE,
            ),
        ],
    ]
    bboxes_with_keypoints: list[BoundingBoxWithKeypoints] = [
        BoundingBoxWithKeypoints(bounding_box=bboxes[0], keypoints=kpts[0]),
        BoundingBoxWithKeypoints(bounding_box=bboxes[1], keypoints=kpts[1]),
        BoundingBoxWithKeypoints(bounding_box=bboxes[2], keypoints=kpts[2]),
    ]

    ann_ims: list[AnnotatedImage[BoundingBoxWithKeypoints]] = [
        generate_annotated_image(
            "1",
            [bboxes_with_keypoints[0], bboxes_with_keypoints[1]],
            dummy_image_metadata,
        ),
        generate_annotated_image(
            "2",
            [bboxes_with_keypoints[1], bboxes_with_keypoints[2]],
            dummy_image_metadata,
        ),
        generate_annotated_image(
            "3",
            [bboxes_with_keypoints[0], bboxes_with_keypoints[2]],
            dummy_image_metadata,
        ),
    ]
    splits: Splits = {"train": {"1", "2"}, "val": {"3"}}

    return PoseVisionDataset(annotated_images=ann_ims, splits=splits)


@pytest.fixture
def pose_vision_dataset_with_vis(
    dummy_image_metadata: ImageMetadata,
) -> PoseVisionDataset:
    """A pose vision dataset for testing."""
    bbox_data: list[tuple[float, float, float, float, str]] = [
        (0.5, 0.5, 0.1, 0.1, "a"),
        (0.2, 0.8, 0.05, 0.07, "b"),
        (0.7, 0.1, 0.02, 0.08, "a"),
    ]
    bboxes: list[BoundingBox] = [
        BoundingBox(rectangle=Rectangle.from_center_xywh(x, y, w, h), category=s)
        for (x, y, w, h, s) in bbox_data
    ]
    kpts: list[list[Keypoint]] = [
        [
            Keypoint(
                point=Point(x=0.5, y=0.5),
                category="alpha",
                visibility=VisibilityStatus.VISIBLE,
            ),
            Keypoint(
                point=Point(x=0.49, y=0.51),
                category="beta",
                visibility=VisibilityStatus.MISSING,
            ),
        ],
        [
            Keypoint(
                point=Point(x=0.2, y=0.8),
                category="gamma",
                visibility=VisibilityStatus.VISIBLE,
            ),
            Keypoint(
                point=Point(x=0.22, y=0.81),
                category="theta",
                visibility=VisibilityStatus.VISIBLE,
            ),
        ],
        [
            Keypoint(
                point=Point(x=0.7, y=0.1),
                category="alpha",
                visibility=VisibilityStatus.OCCLUDED,
            ),
            Keypoint(
                point=Point(x=0.7, y=0.101),
                category="beta",
                visibility=VisibilityStatus.VISIBLE,
            ),
        ],
    ]
    bboxes_with_keypoints: list[BoundingBoxWithKeypoints] = [
        BoundingBoxWithKeypoints(bounding_box=bboxes[0], keypoints=kpts[0]),
        BoundingBoxWithKeypoints(bounding_box=bboxes[1], keypoints=kpts[1]),
        BoundingBoxWithKeypoints(bounding_box=bboxes[2], keypoints=kpts[2]),
    ]

    ann_ims: list[AnnotatedImage[BoundingBoxWithKeypoints]] = [
        generate_annotated_image(
            "1",
            [bboxes_with_keypoints[0], bboxes_with_keypoints[1]],
            dummy_image_metadata,
        ),
        generate_annotated_image(
            "2",
            [bboxes_with_keypoints[1], bboxes_with_keypoints[2]],
            dummy_image_metadata,
        ),
        generate_annotated_image(
            "3",
            [bboxes_with_keypoints[0], bboxes_with_keypoints[2]],
            dummy_image_metadata,
        ),
    ]
    splits: Splits = {"train": {"1", "2"}, "val": {"3"}}

    return PoseVisionDataset(annotated_images=ann_ims, splits=splits)


@pytest.fixture
def pose_vision_dataset_uneven_kpts(dummy_image_metadata: ImageMetadata):
    """A pose vision dataset for testing."""
    bbox_data: list[tuple[float, float, float, float, str]] = [
        (0.5, 0.5, 0.1, 0.1, "a"),
        (0.2, 0.8, 0.05, 0.07, "b"),
        (0.7, 0.1, 0.02, 0.08, "a"),
    ]
    bboxes: list[BoundingBox] = [
        BoundingBox(rectangle=Rectangle.from_center_xywh(x, y, w, h), category=s)
        for (x, y, w, h, s) in bbox_data
    ]
    kpts: list[list[Keypoint]] = [
        [
            Keypoint(
                point=Point(x=0.5, y=0.5),
                category="alpha",
                visibility=VisibilityStatus.VISIBLE,
            ),
            Keypoint(
                point=Point(x=0.49, y=0.51),
                category="beta",
                visibility=VisibilityStatus.MISSING,
            ),
        ],
        [
            Keypoint(
                point=Point(x=0.2, y=0.8),
                category="gamma",
                visibility=VisibilityStatus.VISIBLE,
            ),
            Keypoint(
                point=Point(x=0.22, y=0.81),
                category="theta",
                visibility=VisibilityStatus.VISIBLE,
            ),
            Keypoint(
                point=Point(x=0.2, y=0.8),
                category="omega",
                visibility=VisibilityStatus.VISIBLE,
            ),
        ],
        [
            Keypoint(
                point=Point(x=0.7, y=0.1),
                category="alpha",
                visibility=VisibilityStatus.OCCLUDED,
            ),
            Keypoint(
                point=Point(x=0.7, y=0.101),
                category="beta",
                visibility=VisibilityStatus.VISIBLE,
            ),
        ],
    ]
    bboxes_with_keypoints: list[BoundingBoxWithKeypoints] = [
        BoundingBoxWithKeypoints(bounding_box=bboxes[0], keypoints=kpts[0]),
        BoundingBoxWithKeypoints(bounding_box=bboxes[1], keypoints=kpts[1]),
        BoundingBoxWithKeypoints(bounding_box=bboxes[2], keypoints=kpts[2]),
    ]

    ann_ims: list[AnnotatedImage[BoundingBoxWithKeypoints]] = [
        generate_annotated_image(
            "1",
            [bboxes_with_keypoints[0], bboxes_with_keypoints[1]],
            dummy_image_metadata,
        ),
        generate_annotated_image(
            "2",
            [bboxes_with_keypoints[1], bboxes_with_keypoints[2]],
            dummy_image_metadata,
        ),
        generate_annotated_image(
            "3",
            [bboxes_with_keypoints[0], bboxes_with_keypoints[2]],
            dummy_image_metadata,
        ),
    ]
    splits: Splits = {"train": {"1", "2"}, "val": {"3"}}

    return PoseVisionDataset(annotated_images=ann_ims, splits=splits)
