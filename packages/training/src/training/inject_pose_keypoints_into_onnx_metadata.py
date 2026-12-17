"""Injects keypoint names from a YOLO dataset YAML into an ONNX pose model.

Ultralytics ONNX exports for pose models include class names and task metadata,
but omit keypoint names. This script bridges that gap by reading ``kpt_names``
from the training ``dataset.yaml`` and embedding it as a JSON-serialized
``kpt_names`` entry in the ONNX model's ``metadata_props`` in place.

Before modifying the model, the script validates that:
  * Both input files exist and have the expected extensions (``.onnx``, ``.yaml``).
  * The ONNX model's ``task`` metadata is ``"pose"``.
  * The class ``names`` in the ONNX model match those in ``dataset.yaml``.
  * Existing ``kpt_names`` metadata is not overwritten unless ``--overwrite`` is set.

Usage:
    python inject_pose_keypoints_into_onnx_metadata.py <path_to_onnx_model> <path_to_dataset_yaml> [--overwrite]

Example:
    python inject_pose_keypoints_into_onnx_metadata.py models/systolic.onnx data/systolic/dataset.yaml --overwrite
"""

import argparse
import ast
import json
import warnings
from pathlib import Path
from typing import Any

import onnx
import yaml


def parse_and_validate_filepath(path_string: str, extension: str) -> Path:
    """Parses the string path from the cl arguments into a path object and performs validation.

    Args:
        path_string (str):
            The raw input from the command line.
        extension (str):
            The extension that the file should have.

    Returns:
        The validated filepath as a pathlib.Path object.

    Raises:
        ValueError:
            If the supplied path string does not exist, is a directory, or has the wrong extension.
    """
    parsed_path: Path = Path(path_string).resolve()

    if not parsed_path.exists():
        raise ValueError(f"Path supplied does not exist ({parsed_path}).")
    if parsed_path.is_dir():
        raise ValueError(
            f"Path supplied is a directory path, not a file path ({parsed_path})."
        )
    if parsed_path.suffix != extension:
        raise ValueError(
            f"Path supplied should have extension '{extension}', but instead had "
            f"'{parsed_path.suffix}'."
        )

    return Path(path_string)


def validate_onnx_model_and_dataset_yaml(
    onnx_model,
    dataset_yaml: dict[str, Any],
    overwrite: bool,
) -> None:
    """Ensures that the dataset yaml is for the onnx model.

    Checks:
      1. The names of the onnx model's bounding boxes against the dataset yaml's names.
         If they are different, then we don't insert the keypoint names into the metadata.
      2. The model is a pose model.
      3. The dataset yaml file has keypoint names to begin with.

    Args:
        onnx_model:
            The onnx model whose metadata we wish to update.
        dataset_yaml (dict[str, Any]):
            The dataset yaml file whose keypoint names need to be inserted into the onnx model's
            metadata.
        overwrite (bool):
            Whether or not we want to overwrite the existing keypoint names.
    """
    # Check if the names and keypoint names are in the dataset.yaml file.
    required_dataset_yaml_keys: set[str] = {"names", "kpt_names"}
    missing_required_keys: set[str] = required_dataset_yaml_keys - set(
        dataset_yaml.keys()
    )
    if missing_required_keys:
        raise ValueError(
            f"Dataset yaml file is missing the following keys: {list(missing_required_keys)}."
        )

    # Check if the model's task is 'pose'.
    model_task: str | None = next(
        (prop.value for prop in onnx_model.metadata_props if prop.key == "task"), None
    )
    if model_task is None:
        raise ValueError("Could not find the onnx model's task in its metadata.")
    if model_task != "pose":
        raise ValueError(
            f"Expected the onnx model's task to be 'pose', but got {model_task}."
        )

    # Check if the onnx model metadata's names matches the dataset yaml's names.
    model_names_str: str | None = next(
        (prop.value for prop in onnx_model.metadata_props if prop.key == "names"), None
    )
    if model_names_str is None:
        raise ValueError("Could not find the class names in the onnx model metadata.")
    model_names: dict[int, str] = {
        int(k): str(v) for (k, v) in ast.literal_eval(model_names_str).items()
    }
    if dataset_yaml["names"] != model_names:
        raise ValueError(
            "Dataset yaml names are not equal to the onnx model metadata's names.\n"
            f"Dataset yaml names: {dataset_yaml['names']}.\n"
            f"Onnx yaml names: {model_names}.\n"
        )

    # Check if the onnx model has keypoint names already.
    keypoint_names: str | None = next(
        (prop.value for prop in onnx_model.metadata_props if prop.key == "kpt_names"), None
    )
    print("Keypoint names:", keypoint_names)
    if keypoint_names is not None:
        if overwrite:
            warnings.warn("Keypoint names found, overwriting.")
        if not overwrite:
            raise ValueError(
                "The onnx model's metadata already contains keypoint names.\n"
                f"Keypoint names from model metadata: {keypoint_names}.\n"
                "To overwrite these, run the program again with '--overwrite'."
            )

def main() -> None:
    """Parses CLI arguments and injects keypoint names into the ONNX model."""
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="Inject keypoint names from a YOLO dataset YAML into an ONNX pose model."
    )
    parser.add_argument(
        "path_to_onnx_model",
        help="The file path to the yolo11 pose onnx model.",
    )
    parser.add_argument(
        "path_to_dataset_yaml",
        help="The file path to the dataset.yaml file containing the keypoint names.",
    )
    parser.add_argument(
        "--overwrite",
        help="Whether or not to overwrite the existing onnx model's keypoint names.",
        action="store_true",
    )
    args = parser.parse_args()

    # Parse arguments into paths.
    path_to_onnx_model: Path = parse_and_validate_filepath(
        args.path_to_onnx_model, ".onnx"
    )
    path_to_dataset_yaml: Path = parse_and_validate_filepath(
        args.path_to_dataset_yaml, ".yaml"
    )

    # Read the files into objects.
    with open(path_to_dataset_yaml, "r") as f:
        yaml_data: dict[str, Any] = yaml.safe_load(f)
    model = onnx.load(path_to_onnx_model)

    # Validate
    validate_onnx_model_and_dataset_yaml(model, yaml_data, args.overwrite)

    # Insert metadata
    yaml_kpt_names: dict[int, list[str]] = yaml_data["kpt_names"]

    existing_meta = next(
        (prop for prop in model.metadata_props if prop.key == "kpt_names"), None
    )
    if existing_meta is not None and args.overwrite:
        existing_meta.value = json.dumps(yaml_kpt_names)
    else:
        meta = model.metadata_props.add()
        meta.key = "kpt_names"
        meta.value = json.dumps(yaml_kpt_names)

    print(model.metadata_props)

    # Save model.
    onnx.save(model, path_to_onnx_model)


if __name__ == "__main__":
    main()
