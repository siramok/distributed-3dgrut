#!/usr/bin/env python3
"""
Prepare multi-resolution dataset directories for GT generation.

Creates 2K variants of base datasets by:
- Symlinking large files (data.vti, random.ply, surface.vtp)
- Copying small files (bbox.json, metadata.json, size.json, tf.json, volume.json, skip.txt)

Usage:
    # Prepare single dataset
    python scripts/prepare_multiresolution.py data/skull

    # Prepare all datasets in data/
    python scripts/prepare_multiresolution.py data/

    # Skip the split datasets
    python scripts/prepare_multiresolution.py data/skull --no-splits

This creates:
    data/skull       -> 1024x1024 (original)
    data/skull2K     -> 2048x2048 (symlinks to skull)

    data/skull-4     -> 1024x1024 split (original)
    data/skull2K-4   -> 2048x2048 split (symlinks to skull-4)

View-count variants (data/skull100/ etc., whose data.vti is a symlink to data/skull/data.vti; see
insitu.naming.views_variant_base) are not base datasets and are skipped.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path
from typing import List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))  # run from a checkout without `pip install -e .`

from insitu.launch import list_domain_dirs
from insitu.naming import split_name, strip_resolution_suffix, views_variant_base

# Files to symlink (large binary files written by scripts/prepare_volume.py / generate_init_points.py)
SYMLINK_FILES = [
    "data.vti",
    "random.ply",
    "surface.vtp",
]

# Files to copy (small JSON/text files; volume.json and skip.txt, the test views the GT renderer skips, are
# optional inputs)
COPY_FILES = [
    "bbox.json",
    "metadata.json",
    "size.json",
    "tf.json",
    "volume.json",
    "skip.txt",
]

# Resolution suffixes
RESOLUTION_SUFFIXES = {
    "2K": 2048,
}


def get_base_name(name: str) -> Tuple[str, Optional[str], Optional[int]]:
    """
    Parse a dataset name into base name, resolution suffix, and split count.

    Examples:
        "skull"      -> ("skull", None, None)
        "skull2K"    -> ("skull", "2K", None)
        "skull-4"    -> ("skull", None, 4)
        "skull2K-4"  -> ("skull", "2K", 4)

    Returns:
        (base_name, resolution_suffix, split_count)
    """
    # Check for split suffix first (e.g., -4, -16)
    prefix, split = split_name(name)
    split_count = int(split) if split is not None else None

    # Check for resolution suffix (e.g., 2K)
    base_name, res_suffix = strip_resolution_suffix(prefix, tuple(RESOLUTION_SUFFIXES))

    return base_name, res_suffix, split_count


def is_base_dataset(path: Path) -> bool:
    """Check if a path is a base dataset (not a resolution variant, a split or a view-count variant)."""
    name = path.name
    base, res_suffix, split_count = get_base_name(name)
    # A view-count variant <base><V>/ shares its data.vti (symlink) with <base>/; its 2K tree would be the base's
    return res_suffix is None and split_count is None and views_variant_base(path) is None


def create_symlink(src: Path, dst: Path, relative: bool = True) -> bool:
    """Create a symlink, optionally using relative path."""
    if dst.exists() or dst.is_symlink():
        # Already exists
        return False

    dst.parent.mkdir(parents=True, exist_ok=True)

    if relative:
        # Compute relative path from dst to src
        rel_src = os.path.relpath(src, dst.parent)
        dst.symlink_to(rel_src)
    else:
        dst.symlink_to(src)

    return True


def prepare_resolution_variant(
    base_path: Path,
    suffix: str,
    dry_run: bool = False,
) -> Optional[Path]:
    """
    Create a resolution variant directory with symlinks and copies.

    Args:
        base_path: Path to base dataset (e.g., data/skull)
        suffix: Resolution suffix (e.g., "2K")
        dry_run: If True, only print what would be done

    Returns:
        Path to created variant, or None if base doesn't exist
    """
    if not base_path.is_dir():
        return None

    base_name = base_path.name
    variant_name = f"{base_name}{suffix}"
    variant_path = base_path.parent / variant_name

    print(f"\n--- Preparing {variant_name} (from {base_name}) ---")

    if dry_run:
        print(f"  [dry-run] Would create: {variant_path}")
    else:
        variant_path.mkdir(parents=True, exist_ok=True)

    # Symlink large files
    for filename in SYMLINK_FILES:
        src = base_path / filename
        dst = variant_path / filename
        if src.is_file():
            if dry_run:
                print(f"  [dry-run] Would symlink: {filename}")
            else:
                if create_symlink(src, dst):
                    print(f"  Symlinked: {filename}")
                else:
                    print(f"  Skipped (exists): {filename}")

    # Copy small files
    for filename in COPY_FILES:
        src = base_path / filename
        dst = variant_path / filename
        if src.is_file():
            if dry_run:
                print(f"  [dry-run] Would copy: {filename}")
            else:
                if not dst.exists():
                    shutil.copy2(src, dst)
                    print(f"  Copied: {filename}")
                else:
                    print(f"  Skipped (exists): {filename}")

    # Handle sparse directory (symlink points3D*.txt files)
    sparse_src = base_path / "sparse" / "0"
    sparse_dst = variant_path / "sparse" / "0"
    if sparse_src.is_dir():
        if dry_run:
            print("  [dry-run] Would create sparse/0/ with symlinks")
        else:
            sparse_dst.mkdir(parents=True, exist_ok=True)
            for points_file in sparse_src.glob("points3D*.txt"):
                dst_file = sparse_dst / points_file.name
                if create_symlink(points_file, dst_file):
                    print(f"  Symlinked: sparse/0/{points_file.name}")
                else:
                    print(f"  Skipped (exists): sparse/0/{points_file.name}")

    return variant_path


def prepare_split_resolution_variant(
    split_path: Path,
    suffix: str,
    dry_run: bool = False,
) -> Optional[Path]:
    """
    Create a resolution variant for a split dataset.

    Split variants inherit the domain structure and the resolution-independent files of
    the split base (e.g., skull-4).

    Args:
        split_path: Path to split dataset (e.g., data/skull-4)
        suffix: Resolution suffix (e.g., "2K")
        dry_run: If True, only print what would be done

    Returns:
        Path to created variant, or None if split doesn't exist
    """
    if not split_path.is_dir():
        return None

    split_name = split_path.name
    # Insert suffix before the split number: skull-4 -> skull2K-4
    base, _, split_count = get_base_name(split_name)
    variant_name = f"{base}{suffix}-{split_count}"
    variant_path = split_path.parent / variant_name

    print(f"\n--- Preparing {variant_name} (from {split_name}) ---")

    if dry_run:
        print(f"  [dry-run] Would create: {variant_path}")
    else:
        variant_path.mkdir(parents=True, exist_ok=True)

    # Top-level files: symlink large files from split base
    for filename in SYMLINK_FILES:
        src = split_path / filename
        dst = variant_path / filename
        if src.is_file():
            if dry_run:
                print(f"  [dry-run] Would symlink: {filename}")
            else:
                if create_symlink(src, dst):
                    print(f"  Symlinked: {filename}")
                else:
                    print(f"  Skipped (exists): {filename}")

    # Top-level files: copy small files from split base
    for filename in COPY_FILES:
        src = split_path / filename
        dst = variant_path / filename
        if src.is_file():
            if dry_run:
                print(f"  [dry-run] Would copy: {filename}")
            else:
                if not dst.exists():
                    shutil.copy2(src, dst)
                    print(f"  Copied: {filename}")
                else:
                    print(f"  Skipped (exists): {filename}")

    # Handle domain_* subdirectories
    for domain_dir in list_domain_dirs(split_path):

        domain_name = domain_dir.name
        variant_domain = variant_path / domain_name

        if dry_run:
            print(f"  [dry-run] Would create {domain_name}/ with symlinks")
        else:
            variant_domain.mkdir(parents=True, exist_ok=True)

        # Symlink large files from domain
        for filename in SYMLINK_FILES:
            src = domain_dir / filename
            dst = variant_domain / filename
            if src.is_file():
                if dry_run:
                    print(f"  [dry-run] Would symlink: {domain_name}/{filename}")
                else:
                    if create_symlink(src, dst):
                        print(f"    Symlinked: {domain_name}/{filename}")
                    else:
                        print(f"    Skipped (exists): {domain_name}/{filename}")

        # Copy small files from domain
        for filename in COPY_FILES:
            src = domain_dir / filename
            dst = variant_domain / filename
            if src.is_file():
                if dry_run:
                    print(f"  [dry-run] Would copy: {domain_name}/{filename}")
                else:
                    if not dst.exists():
                        shutil.copy2(src, dst)
                        print(f"    Copied: {domain_name}/{filename}")
                    else:
                        print(f"    Skipped (exists): {domain_name}/{filename}")

        # Handle sparse directory in domain
        sparse_src = domain_dir / "sparse" / "0"
        sparse_dst = variant_domain / "sparse" / "0"
        if sparse_src.is_dir():
            if not dry_run:
                sparse_dst.mkdir(parents=True, exist_ok=True)
                for points_file in sparse_src.glob("points3D*.txt"):
                    dst_file = sparse_dst / points_file.name
                    if create_symlink(points_file, dst_file):
                        print(f"    Symlinked: {domain_name}/sparse/0/{points_file.name}")

    return variant_path


def discover_base_datasets(data_dir: Path) -> List[Path]:
    """Find all base datasets (not resolution variants or splits) in a directory."""
    bases = []
    for item in sorted(data_dir.iterdir()):
        if item.is_dir() and is_base_dataset(item):
            # Verify it looks like a dataset (has data.vti or metadata.json)
            if (item / "data.vti").is_file() or (item / "metadata.json").is_file():
                bases.append(item)
    return bases


def discover_split_datasets(data_dir: Path, base_name: str) -> List[Path]:
    """Find all split datasets for a given base name."""
    splits = []
    for item in sorted(data_dir.iterdir()):
        if item.is_dir():
            name = item.name
            parsed_base, res_suffix, split_count = get_base_name(name)
            # Match splits of the base (no resolution suffix)
            if parsed_base == base_name and res_suffix is None and split_count is not None:
                splits.append(item)
    return splits


def prepare_dataset(
    path: Path,
    include_splits: bool = True,
    dry_run: bool = False,
) -> None:
    """
    Prepare multi-resolution variants for a single dataset.

    Args:
        path: Path to base dataset or data directory
        include_splits: Also prepare split dataset variants
        dry_run: If True, only print what would be done
    """
    if not path.is_dir():
        print(f"Error: {path} is not a directory")
        return

    if views_variant_base(path) is not None:
        print(f"Skipping {path}: view-count variant of {views_variant_base(path)} (prepare that dataset instead)")
        return

    # Check if this is a data directory or a specific dataset
    if is_base_dataset(path) and ((path / "data.vti").is_file() or (path / "metadata.json").is_file()):
        # It's a specific dataset
        datasets = [path]
        data_dir = path.parent
    else:
        # It's a data directory containing datasets
        data_dir = path
        datasets = discover_base_datasets(data_dir)

    if not datasets:
        print(f"No base datasets found in {path}")
        return

    print(f"Found {len(datasets)} base dataset(s)")

    for base_path in datasets:
        base_name = base_path.name
        print(f"\n{'='*60}")
        print(f"Processing: {base_name}")
        print(f"{'='*60}")

        # Create resolution variants for base dataset
        variants = {}
        for suffix in RESOLUTION_SUFFIXES.keys():
            variant_path = prepare_resolution_variant(base_path, suffix, dry_run)
            if variant_path:
                variants[suffix] = variant_path

        # Handle split datasets
        if include_splits:
            splits = discover_split_datasets(data_dir, base_name)
            if splits:
                print(f"\nFound {len(splits)} split dataset(s) for {base_name}")

                for split_path in splits:
                    for suffix in variants:
                        prepare_split_resolution_variant(split_path, suffix, dry_run)

    print(f"\n{'='*60}")
    print("Done!")
    if dry_run:
        print("(This was a dry run - no changes were made)")


def main():
    parser = argparse.ArgumentParser(
        description="Prepare multi-resolution dataset directories for GT generation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to a base dataset (e.g., data/skull) or data directory (e.g., data/)",
    )
    parser.add_argument(
        "--no-splits",
        action="store_false",
        dest="include_splits",
        help="Don't prepare split dataset variants",
    )
    parser.add_argument(
        "--dry-run", "-n",
        action="store_true",
        help="Only print what would be done, don't make changes",
    )

    args = parser.parse_args()

    prepare_dataset(
        args.path,
        include_splits=args.include_splits,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
