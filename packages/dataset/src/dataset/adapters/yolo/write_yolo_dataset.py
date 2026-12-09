"""A module containing the write_yolo_dataset function."""

from pathlib import Path

from image import Image, ImageMetadata

from dataset import (
    AnnotatedImage,
    DetectVisionDataset,
    ImageId,
    PoseVisionDataset,
    Splits,
    VisionDataset,
)

from .yolo_detect_dataset import _YoloDetectDataset
from .yolo_pose_dataset import _YoloPoseDataset


def write_vision_dataset_to_yolo_dataset_on_disk(
    vision_dataset: VisionDataset,
    folderpath: Path,
    exists: bool = True,
    must_be_empty: bool = True,
    extension: str = "png",
) -> None:
    """Writes a vision dataset to disk as a yolo dataset.

    Args:
        vision_dataset (VisionDataset):
            The vision dataset to write to disk as a yolo dataset
        folderpath (Path):
            The path to the folder to write the vision dataset to.
        exists (bool):
            Whether or not the folder must exist first.
            Defaults to True.
        must_be_empty (bool):
            Whether or not the folder must be empty before writing.
            Defaults to True.
        extension (str):
            The file extension to save the images as.
    """
    _validate_folderpath(folderpath, exists, must_be_empty)

    folderpath.mkdir(exist_ok=exists)

    _create_folder_structure(
        folderpath, vision_dataset.splits, vision_dataset.evaluation_sets
    )

    _write_images(vision_dataset, folderpath, extension)

    match vision_dataset:
        case DetectVisionDataset():
            _YoloDetectDataset.write_detect_vision_dataset_annotations_to_disk(
                vision_dataset, folderpath
            )
        case PoseVisionDataset():
            _YoloPoseDataset.write_pose_vision_dataset_annotations_to_disk(
                vision_dataset, folderpath
            )


def _validate_folderpath(folderpath: Path, exists: bool, must_be_empty: bool) -> None:
    """Validates the folderpath to write the vision dataset to.

    Args:
        folderpath (Path):
            The path to the folder to write the vision dataset to.
        exists (bool):
            Whether or not the folder must exist first.
            Defaults to True.
        must_be_empty (bool):
            Whether or not the folder must be empty before writing.
            Defaults to True.
    """
    if not folderpath.is_dir():
        raise FileNotFoundError(
            f"Folderpath supplied is a file.\nFolderpath supplied: {folderpath}"
        )

    if exists and not folderpath.exists():
        raise FileNotFoundError(
            "Folderpath should exist (exists=True), but doesn't.\n"
            f"Folderpath supplied: {folderpath}"
        )

    folder_is_not_empty: bool = any(folderpath.iterdir())
    if must_be_empty and folder_is_not_empty:
        raise ValueError(
            "Folder should be empty (must_be_empty=True), but the folder contains files."
        )


def _create_folder_structure(
    folderpath: Path, splits: Splits, extra_val_sets: dict[str, set[ImageId]]
) -> None:
    """Creates the folder structure of the dataset.

    Args:
        folderpath (Path):
            The base path to the folder where the yolo dataset is going to be written.
        splits (Splits):
            The splits dictionary of the vision dataset.
        extra_val_sets (dict[str, set[ImageId]]):
            The extra validation set dictionary of the vision dataset.
    """
    image_folderpath: Path = folderpath / "images"
    image_folderpath.mkdir(exist_ok=True)

    label_folderpath: Path = folderpath / "labels"
    label_folderpath.mkdir(exist_ok=True)

    for split in splits:
        split_image_folderpath: Path = folderpath / "images" / split
        split_labels_folderpath: Path = folderpath / "labels" / split

        split_image_folderpath.mkdir(exist_ok=True)
        split_labels_folderpath.mkdir(exist_ok=True)

    for val_set in extra_val_sets:
        val_set_image_folderpath: Path = folderpath / "images" / val_set
        val_set_labels_folderpath: Path = folderpath / "labels" / val_set

        val_set_image_folderpath.mkdir(exist_ok=True)
        val_set_labels_folderpath.mkdir(exist_ok=True)


def _write_images(
    vision_dataset: VisionDataset, folderpath: Path, extension: str = "png"
) -> None:
    """Writes all the image data to the proper folder.

    Args:
        vision_dataset (VisionDataset):
            The vision dataset containing the images, which split those images belong to, and the
            image ids for each image which will be used as their filename.
        folderpath (Path):
            The base path to where the yolo dataset is being written.
        extension (str):
            The file type to use for the image.
            Defaults to 'png'.
    """
    im_id_to_ann_im_map: dict[ImageId, AnnotatedImage] = {
        ann_im.image_id: ann_im for ann_im in vision_dataset.annotated_images
    }

    for split_name, image_ids_in_split in vision_dataset.splits.items():
        for image_id in image_ids_in_split:  # pyright: ignore
            ann_im: AnnotatedImage = im_id_to_ann_im_map[image_id]
            image_output_path: Path = (
                folderpath / "images" / split_name / f"{image_id}.{extension}"
            )
            match ann_im.image:
                case Image():
                    ann_im.image.save(image_output_path)
                case ImageMetadata():
                    ann_im.image.load().save(image_output_path)

    for eval_set_name, image_ids_in_eval_set in vision_dataset.evaluation_sets.items():
        for image_id in image_ids_in_eval_set:
            ann_im: AnnotatedImage = im_id_to_ann_im_map[image_id]
            image_output_path: Path = (
                folderpath / "images" / eval_set_name / f"{image_id}.{extension}"
            )
            match ann_im.image:
                case Image():
                    ann_im.image.save(image_output_path)
                case ImageMetadata():
                    ann_im.image.load().save(image_output_path)
