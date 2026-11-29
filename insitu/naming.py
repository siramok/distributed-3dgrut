"""Dataset directory names.

``<base>[<res>][-T<k>][-N]`` where ``<res>`` is a GT resolution suffix (``2K`` = 2048 px,
``4K`` = 4096 px, or the pixel count for other non-1024 resolutions), ``-T<k>`` marks timestep k of a
time series and ``-N`` a decomposition into N domains stored as ``domain_<i>/`` subdirectories.
Examples: ``skull``, ``skull2K``, ``skull-4``, ``skull2K-64``, ``jht-T3-8``.

Only ``2K`` and ``4K`` are recognized as resolution suffixes when a name is parsed (``strip_resolution_suffix``):
a directory such as ``blobs512`` (GT at 512 px) or a view-count variant ``skull100`` (``prepare_datasets.sh
--views-ablation``) cannot be told apart from a base dataset whose name ends in digits. View-count variants are
recognized on disk instead (``views_variant_base``).
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional, Sequence, Tuple

_SPLIT_RE = re.compile(r"^(.+)-(\d+)$")
_DOMAIN_RE = re.compile(r"^domain_(\d+)$")
_TIMESTEP_TAIL_RE = re.compile(r"-T\d+.*$")
_TIMESTEP_END_RE = re.compile(r"-T(\d+)$")
_TRAILING_DIGITS_RE = re.compile(r"^(.*\D)\d+$")


def split_name(name: str) -> Tuple[str, Optional[str]]:
    """``"skull2K-4"`` -> ``("skull2K", "4")``; ``"skull"`` -> ``("skull", None)``.

    The domain count is returned as written (a string of digits).
    """
    m = _SPLIT_RE.match(name)
    if m:
        return m.group(1), m.group(2)
    return name, None


def split_count(name: str, base: str) -> Optional[int]:
    """N if ``name`` is ``f"{base}-{N}"`` (N all digits), else None."""
    prefix = f"{base}-"
    if name.startswith(prefix):
        suffix = name[len(prefix):]
        if suffix.isdigit():
            return int(suffix)
    return None


def strip_resolution_suffix(name: str, suffixes: Sequence[str] = ("2K", "4K")) -> Tuple[str, Optional[str]]:
    """``"skull2K"`` -> ``("skull", "2K")``; the first matching suffix in ``suffixes`` is removed."""
    for suffix in suffixes:
        if name.endswith(suffix):
            return name[:-len(suffix)], suffix
    return name, None


def resolution_suffix(resolution: int) -> str:
    """Directory suffix of a GT resolution: 2048 -> "2K", 4096 -> "4K", other -> str(resolution).

    1024 px GT lives in the base directory (no suffix); callers handle that case.
    """
    return "2K" if resolution == 2048 else "4K" if resolution == 4096 else f"{resolution}"


def gt_base_name(name: str) -> str:
    """Base name used for the GT renderer's resolution-variant directories.

    A trailing ``2K``/``4K`` is removed first, then a ``-N`` split suffix:
    ``"skull2K"`` -> ``"skull"``, ``"skull-4"`` -> ``"skull"``, ``"skull2K-4"`` -> ``"skull2K"``.
    """
    base, _ = strip_resolution_suffix(name)
    return split_name(base)[0]


def domain_index(name: str) -> Optional[int]:
    """``"domain_7"`` -> 7; None if ``name`` is not ``domain_<digits>``."""
    m = _DOMAIN_RE.match(name)
    return int(m.group(1)) if m else None


def is_domain_dir_name(name: str) -> bool:
    return domain_index(name) is not None


def strip_timestep(name: str) -> str:
    """Remove a ``-T<k>`` timestep marker and everything after it: ``"jht-T3-8"`` -> ``"jht"``."""
    return _TIMESTEP_TAIL_RE.sub("", name)


def timestep_index(name: str) -> Optional[int]:
    """k of a ``-T<k>`` marker that ends the name once a ``-N`` split suffix is removed, else None.

    ``"jht-T3"`` -> 3, ``"jht-T03-8"`` -> 3, ``"skull-4"`` -> None (the bash ``ds_timestep`` helper).
    """
    m = _TIMESTEP_END_RE.search(split_name(name)[0])
    return int(m.group(1)) if m else None


def is_domain_path(path) -> bool:
    """True for a domain directory: named ``domain_<i>``, or inside a ``<name>-N`` split directory."""
    p = Path(path)
    return is_domain_dir_name(p.name) or split_name(p.parent.name)[1] is not None


def views_variant_base(path) -> Optional[Path]:
    """The base dataset of a view-count variant ``<base><V>/`` (``prepare_datasets.sh --views-ablation``), else None.

    A variant is a directory whose name is another dataset's name plus digits and whose ``data.vti`` is a symlink to
    that dataset's ``data.vti`` (same test as ``is_views_variant`` in ``experiments/prepare_datasets.sh``). Such a
    directory shares its volume with the base dataset and is not a dataset of its own for discovery purposes.
    """
    p = Path(path)
    m = _TRAILING_DIGITS_RE.match(p.name)
    vti = p / "data.vti"
    if not m or not vti.is_symlink():
        return None
    base = p.parent / m.group(1)
    base_vti = base / "data.vti"
    if base_vti.is_file() and os.path.realpath(vti) == os.path.realpath(base_vti):
        return base
    return None
