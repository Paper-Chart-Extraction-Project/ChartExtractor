"""A module with functions that write a VisionDataset into a Yolo formatted dataset on disk."""

from pathlib import Path

from dataset import ImageId, Splits
from dataset.adapters.yolo.write_yolo_dataset import _create_folder_structure


class TestCreateFolderStructure:
    """A collection of tests for the _create_folder_structure function."""

    def test_no_eval_sets(self, tmp_path: Path):
        """Tests the function with a dataset that has no optional evaluation sets."""
        splits: Splits = Splits(train=set(), val=set())
        _create_folder_structure(tmp_path, splits, {})

        assert (tmp_path / "images").exists()
        assert (tmp_path / "labels").exists()
        assert (tmp_path / "images" / "train").exists()
        assert (tmp_path / "labels" / "train").exists()
        assert (tmp_path / "images" / "val").exists()
        assert (tmp_path / "labels" / "val").exists()

    def test_with_eval_sets(self, tmp_path: Path):
        """Tests the function with a dataset that has optional evaluation sets."""
        splits: Splits = Splits(train=set(), val=set())
        extra_val_sets: dict[str, set[ImageId]] = {
            "test_2": set(),
            "backgrounds": set(),
        }
        _create_folder_structure(tmp_path, splits, extra_val_sets)

        assert (tmp_path / "images" / "test_2").exists()
        assert (tmp_path / "labels" / "test_2").exists()
        assert (tmp_path / "images" / "backgrounds").exists()
        assert (tmp_path / "labels" / "backgrounds").exists()
