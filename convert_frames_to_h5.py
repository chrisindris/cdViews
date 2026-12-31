#!/usr/bin/env python3
"""Convert ScanNet frame image directories to HDF5 files with JSON indexes."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import torch

IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
DEFAULT_ROOT = Path(__file__).resolve().parent / "data/scannetv2/frames_square"


def numeric_filename_sort_key(path: Path) -> tuple[int, int | str, str]:
    stem = path.stem
    if stem.isdecimal():
        return (0, int(stem), path.name)
    return (1, stem.casefold(), path.name)


def image_files(directory: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=numeric_filename_sort_key,
    )


def pose_files(directory: Path) -> list[Path]:
    return sorted(
        (
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".txt"
        ),
        key=numeric_filename_sort_key,
    )


def image_directories(root: Path) -> list[Path]:
    directories = []
    for scene_directory in sorted(root.iterdir()):
        if not scene_directory.is_dir():
            continue
        for image_directory in sorted(scene_directory.iterdir()):
            if image_directory.is_dir() and image_files(image_directory):
                directories.append(image_directory)
    return directories


def pose_directories(root: Path) -> list[Path]:
    directories = []
    for scene_directory in sorted(root.iterdir()):
        if not scene_directory.is_dir():
            continue
        pose_directory = scene_directory / "pose"
        if pose_directory.is_dir() and pose_files(pose_directory):
            directories.append(pose_directory)
    return directories


def read_image(path: Path) -> tuple[np.ndarray, str]:
    with Image.open(path) as image:
        image.load()
        return np.asarray(image).copy(), image.mode


def read_pose(path: Path) -> np.ndarray:
    matrix = np.loadtxt(path, dtype=np.float32)
    if matrix.shape != (4, 4):
        raise ValueError(f"Pose file {path} has shape {matrix.shape}; expected (4, 4)")
    return matrix


def convert_directory(
    directory: Path, *, delete_originals: bool = False, overwrite: bool = False
) -> tuple[Path, Path, int]:
    files = image_files(directory)
    if not files:
        raise ValueError(f"No supported images found in {directory}")

    h5_path = directory.parent / f"{directory.name}.h5"
    json_path = directory.parent / f"{directory.name}.json"
    existing_outputs = [path for path in (h5_path, json_path) if path.exists()]
    if existing_outputs and not overwrite:
        names = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(f"Output already exists ({names}); pass --overwrite to replace it")

    temporary_paths: list[Path] = []
    try:
        h5_fd, h5_temporary_name = tempfile.mkstemp(
            prefix=f".{directory.name}.", suffix=".h5.tmp", dir=directory.parent
        )
        os.close(h5_fd)
        h5_temporary_path = Path(h5_temporary_name)
        temporary_paths.append(h5_temporary_path)

        first_array, first_mode = read_image(files[0])
        with h5py.File(h5_temporary_path, "w") as h5_file:
            dataset = h5_file.create_dataset(
                "images",
                shape=(len(files), *first_array.shape),
                dtype=first_array.dtype,
                chunks=(1, *first_array.shape),
                compression="lzf",
            )
            dataset.attrs["mode"] = first_mode
            dataset[0] = first_array

            for index, path in enumerate(files[1:], start=1):
                array, mode = read_image(path)
                if array.shape != first_array.shape or array.dtype != first_array.dtype or mode != first_mode:
                    raise ValueError(
                        f"Image {path} has mode/shape/dtype "
                        f"{mode}/{array.shape}/{array.dtype}, expected "
                        f"{first_mode}/{first_array.shape}/{first_array.dtype}"
                    )
                dataset[index] = array

        json_fd, json_temporary_name = tempfile.mkstemp(
            prefix=f".{directory.name}.", suffix=".json.tmp", dir=directory.parent
        )
        os.close(json_fd)
        json_temporary_path = Path(json_temporary_name)
        temporary_paths.append(json_temporary_path)
        with json_temporary_path.open("w", encoding="utf-8") as index_file:
            json.dump({path.name: index for index, path in enumerate(files)}, index_file, indent=2)
            index_file.write("\n")

        os.replace(h5_temporary_path, h5_path)
        os.replace(json_temporary_path, json_path)
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)

    if delete_originals:
        for path in files:
            path.unlink()
        if not any(directory.iterdir()):
            directory.rmdir()

    return h5_path, json_path, len(files)


def convert_pose_directory(
    directory: Path, *, delete_originals: bool = False, overwrite: bool = False
) -> tuple[Path, Path, int]:
    files = pose_files(directory)
    if not files:
        raise ValueError(f"No pose text files found in {directory}")

    tensor_path = directory.parent / "pose.pt"
    json_path = directory.parent / "pose.json"
    existing_outputs = [path for path in (tensor_path, json_path) if path.exists()]
    if existing_outputs and not overwrite:
        names = ", ".join(str(path) for path in existing_outputs)
        raise FileExistsError(f"Output already exists ({names}); pass --overwrite to replace it")

    temporary_paths: list[Path] = []
    try:
        tensor_fd, tensor_temporary_name = tempfile.mkstemp(
            prefix=".pose.", suffix=".pt.tmp", dir=directory.parent
        )
        os.close(tensor_fd)
        tensor_temporary_path = Path(tensor_temporary_name)
        temporary_paths.append(tensor_temporary_path)
        pose_tensor = torch.from_numpy(np.stack([read_pose(path) for path in files]))
        torch.save(pose_tensor, tensor_temporary_path)

        json_fd, json_temporary_name = tempfile.mkstemp(
            prefix=".pose.", suffix=".json.tmp", dir=directory.parent
        )
        os.close(json_fd)
        json_temporary_path = Path(json_temporary_name)
        temporary_paths.append(json_temporary_path)
        with json_temporary_path.open("w", encoding="utf-8") as index_file:
            json.dump({path.name: index for index, path in enumerate(files)}, index_file, indent=2)
            index_file.write("\n")

        os.replace(tensor_temporary_path, tensor_path)
        os.replace(json_temporary_path, json_path)
    finally:
        for temporary_path in temporary_paths:
            temporary_path.unlink(missing_ok=True)

    if delete_originals:
        for path in files:
            path.unlink()
        if not any(directory.iterdir()):
            directory.rmdir()

    return tensor_path, json_path, len(files)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=f"frames_square directory (default: {DEFAULT_ROOT})",
    )
    parser.add_argument(
        "--delete-originals",
        action="store_true",
        help="delete converted image or pose files and remove now-empty input directories",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing H5 and JSON outputs",
    )
    parser.add_argument(
        "--only-pose",
        action="store_true",
        help="convert only pose subdirectories",
    )
    args = parser.parse_args()

    if not args.root.is_dir():
        parser.error(f"frames root is not a directory: {args.root}")

    directories = []
    if not args.only_pose:
        directories.extend(("image", directory) for directory in image_directories(args.root))
    directories.extend(("pose", directory) for directory in pose_directories(args.root))
    if not directories:
        parser.error(f"no matching image or pose subdirectories found under {args.root}")

    for kind, directory in directories:
        convert = convert_directory if kind == "image" else convert_pose_directory
        output_path, json_path, count = convert(
            directory, delete_originals=args.delete_originals, overwrite=args.overwrite
        )
        print(f"{directory}: converted {count} {kind}s -> {output_path} and {json_path}")


if __name__ == "__main__":
    main()
