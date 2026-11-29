"""Volume input: RAW / NPZ / VTU / VTI loading, volume.json transforms, scalar-array lookup (``find_volume_array``).

All loaders return a ``pyvista.ImageData`` whose cell data ``"scalars"`` holds the volume
(x fastest), one value per voxel; point data is converted to that layout by ``as_cell_scalar_grid``.
pyvista is imported lazily (``insitu._pyvista.import_pyvista``).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Tuple

import numpy as np

from insitu._pyvista import import_pyvista

if TYPE_CHECKING:
    import pyvista as pv


def is_numeric_array(a: np.ndarray) -> bool:
    return np.issubdtype(np.asarray(a).dtype, np.number)


def cleanup_internal_vtk_arrays(mesh: pv.DataSet) -> pv.DataSet:
    for name in list(mesh.point_data.keys()):
        if name.lower().startswith("vtk"):
            del mesh.point_data[name]
    for name in list(mesh.cell_data.keys()):
        if name.lower().startswith("vtk"):
            del mesh.cell_data[name]
    return mesh


def find_volume_array(
    mesh: pv.DataSet, *, point_data: bool = True, active_first: bool = False
) -> Optional[Tuple[str, str]]:
    """The scalar array that holds the volume, as ``(association, name)`` with association ``"cell"`` or
    ``"point"``; None if there is none.

    Only numeric arrays whose name does not start with ``vtk`` (any case: vtkGhostType, vtkValidPointMask)
    qualify. Search order: the active scalars first if ``active_first``; then cell data, then point data
    (skipped with ``point_data=False``), each in the order ``"scalars"``, the active scalars, the first
    qualifying array. A grid written by this pipeline (RAW/NPZ input, any ``data.vti`` after
    ``prepare_volume.py``) has cell ``"scalars"`` only, so every caller finds that array.

    Callers: ``as_cell_scalar_grid`` (input conversion), ``compute_global_metadata`` (value range),
    ``scripts/prepare_volume.py`` (TF-weighted split) and ``insitu.init_points`` (both ``point_data=False``:
    they need one value per voxel), ``insitu.gt_render`` (``active_first=True``: renders what is active).
    """
    active = mesh.active_scalars_name
    collections = [("cell", mesh.cell_data)]
    if point_data:
        collections.append(("point", mesh.point_data))

    def qualifies(data, name) -> bool:
        return bool(name) and name in data and not name.lower().startswith("vtk") and is_numeric_array(data[name])

    if active_first:
        for association, data in collections:
            if qualifies(data, active):
                return association, active
    for association, data in collections:
        for name in ("scalars", active, *data.keys()):
            if qualifies(data, name):
                return association, name
    return None


def volume_array_values(mesh: pv.DataSet, found: Tuple[str, str]) -> np.ndarray:
    """The values of a ``find_volume_array`` result (a view, not a copy)."""
    association, name = found
    data = mesh.cell_data if association == "cell" else mesh.point_data
    return np.asarray(data[name])


def as_cell_scalar_grid(mesh: pv.DataSet) -> pv.ImageData:
    """The volume in the layout the whole pipeline expects: an ImageData whose cell data ``"scalars"`` holds one
    value per voxel (x fastest), as built from RAW/NPZ input. ``vtk*`` arrays (vtkGhostType,
    vtkValidPointMask) are dropped.

    The array is chosen by ``find_volume_array`` (cell data before point data).

    - Cell ``"scalars"`` (RAW/NPZ input, a data.vti written by this pipeline): returned as is (same object).
    - Another numeric cell array (the active one if active, else the first): renamed to ``"scalars"`` (same object).
    - Point data only (a VTI of samples at its grid points, a resampled VTU): every sample becomes one voxel
      centred on it, exactly as every RAW value is one voxel. The result has one more grid point per axis and
      its origin shifted by half a spacing; values are copied, not interpolated or averaged. Its bounds are
      therefore half a spacing larger on every side than the input's point bounds.

    Raises ValueError if there is no numeric non-``vtk*`` array.
    """
    pv = import_pyvista()
    if not isinstance(mesh, pv.ImageData):
        raise ValueError(f"expected an ImageData volume, got {type(mesh).__name__}")
    found = find_volume_array(mesh)
    if found is None:
        raise ValueError(
            "volume has no numeric scalar array (only vtk* arrays or none): "
            f"cell arrays {list(mesh.cell_data.keys())}, point arrays {list(mesh.point_data.keys())}"
        )
    association, name = found
    if association == "cell":
        cleanup_internal_vtk_arrays(mesh)
        if name != "scalars":
            print(f"[info] Using cell array '{name}' as the volume scalars")
            mesh.cell_data["scalars"] = mesh.cell_data.pop(name)
        return mesh

    point_name = name
    values = volume_array_values(mesh, found)
    if values.ndim != 1:
        raise ValueError(f"point array '{point_name}' has {values.shape[1]} components; a scalar volume is needed")
    dims = tuple(int(d) for d in mesh.dimensions)
    spacing = tuple(float(s) for s in mesh.spacing)
    origin = tuple(float(o) - 0.5 * s for o, s in zip(mesh.origin, spacing))
    grid = pv.ImageData(dimensions=tuple(d + 1 for d in dims), spacing=spacing, origin=origin)
    grid.cell_data["scalars"] = values  # point order (x fastest) = cell order of the voxel-centred grid
    print(f"[info] Point array '{point_name}' ({dims[0]}x{dims[1]}x{dims[2]} samples) converted to cell scalars: "
          f"one voxel centred on every sample (values unchanged)")
    return grid


def load_volume_metadata(indir: Path) -> Dict[str, Any]:
    """Load volume.json metadata if present, otherwise return defaults.

    The volume.json file describes dataset-specific orientation and transformations:
    {
      "description": "Optional description",
      "axes": {
        "flip_x": false,
        "flip_y": true,
        "flip_z": false
      },
      "rotations": {
        "rotate_x": 0,   // 0, 90, 180 or 270 degrees (or -90, -180, -270)
        "rotate_y": 0,
        "rotate_z": 0
      },
      "storage_order": "zyx"
    }

    volume.json is applied by the RAW and NPZ loaders only (``apply_volume_transforms``); ``storage_order`` is
    read but not used (RAW files are always x fastest, NPZ arrays are always indexed (x, y, z)).

    Rotation direction, as implemented (+90; -90 = 270 is the inverse). The directions are NOT all
    right-hand-rule rotations; existing volume.json files are written against these directions:

    - rotate_x=90: Y+ -> Z-, Z+ -> Y+  (clockwise seen from +X looking toward the origin)
    - rotate_y=90: Z+ -> X+, X+ -> Z-  (counter-clockwise seen from +Y: the right-hand rule)
    - rotate_z=90: X+ -> Y-, Y+ -> X+  (clockwise seen from +Z looking toward the origin)
    """
    volume_json_path = indir / "volume.json"
    defaults = {
        "description": "",
        "axes": {
            "flip_x": False,
            "flip_y": False,
            "flip_z": False,
        },
        "rotations": {
            "rotate_x": 0,
            "rotate_y": 0,
            "rotate_z": 0,
        },
        "storage_order": "zyx",
    }

    if not volume_json_path.is_file():
        return defaults

    try:
        with open(volume_json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        print(f"Loaded volume metadata from {volume_json_path}")

        # Merge with defaults to handle missing keys
        result = dict(defaults)
        if "description" in meta:
            result["description"] = meta["description"]
        if "storage_order" in meta:
            result["storage_order"] = meta["storage_order"]
        if "axes" in meta:
            result["axes"] = {
                "flip_x": meta["axes"].get("flip_x", False),
                "flip_y": meta["axes"].get("flip_y", False),
                "flip_z": meta["axes"].get("flip_z", False),
            }
        if "rotations" in meta:
            result["rotations"] = {
                "rotate_x": meta["rotations"].get("rotate_x", 0),
                "rotate_y": meta["rotations"].get("rotate_y", 0),
                "rotate_z": meta["rotations"].get("rotate_z", 0),
            }
        return result
    except (json.JSONDecodeError, IOError) as e:
        print(f"[warn] Failed to load volume.json: {e}. Using defaults.")
        return defaults


def rotate_volume_90(data: np.ndarray, axis: int, k: int) -> np.ndarray:
    """Rotate a 3D volume by k*90 degrees around the specified axis.

    Args:
        data: 3D numpy array in (z, y, x) order
        axis: Rotation axis (0=Z, 1=Y, 2=X in array index terms)
        k: Number of 90-degree turns (``np.rot90``, which turns the first axis of the plane toward the second:
            (y, x) for Z, (z, x) for Y, (z, y) for X; see ``load_volume_metadata`` for the resulting directions)

    Returns:
        Rotated 3D array (may have different shape if k is odd)
    """
    if k == 0:
        return data

    k = k % 4  # Normalize to 0-3
    if k == 0:
        return data

    # np.rot90 rotates in the plane of the two specified axes
    # For rotation around axis A, we rotate in the plane of the other two axes
    # Array is in (z, y, x) order = (axis0, axis1, axis2)

    if axis == 0:  # Rotate around Z axis -> rotate in (y, x) plane = axes (1, 2)
        data = np.rot90(data, k=k, axes=(1, 2))
    elif axis == 1:  # Rotate around Y axis -> rotate in (z, x) plane = axes (0, 2)
        data = np.rot90(data, k=k, axes=(0, 2))
    elif axis == 2:  # Rotate around X axis -> rotate in (z, y) plane = axes (0, 1)
        data = np.rot90(data, k=k, axes=(0, 1))

    return data


def apply_volume_transforms(data: np.ndarray, volume_meta: Dict[str, Any],
                           spacing: Optional[Tuple[float, float, float]] = None
                           ) -> Tuple[np.ndarray, Optional[Tuple[float, float, float]]]:
    """Apply rotations and axis flips specified in volume metadata.

    Args:
        data: 3D numpy array in (z, y, x) order (after reshape from raw)
        volume_meta: Dictionary from load_volume_metadata()
        spacing: Optional (sx, sy, sz) spacing tuple to transform along with data

    Returns:
        Tuple of (transformed_data, transformed_spacing).
        If spacing was None, returns (transformed_data, None).

    Transform order: Rotations are applied first (X, then Y, then Z), then flips.
    """
    transforms_applied = []

    # Track axis mapping: which original axis ends up where
    # Start with identity: [z_axis, y_axis, x_axis] = [0, 1, 2]
    # We'll track where each original axis ends up
    # spacing_order tracks which original spacing dimension maps to each output dimension
    # Initially: output (z, y, x) comes from original (z, y, x) = indices (2, 1, 0) for (sx, sy, sz)
    spacing_order = [2, 1, 0]  # sz, sy, sx indices into (sx, sy, sz)

    # Apply rotations first (order: X, Y, Z)
    rotations = volume_meta.get("rotations", {})
    rotate_x = rotations.get("rotate_x", 0)
    rotate_y = rotations.get("rotate_y", 0)
    rotate_z = rotations.get("rotate_z", 0)

    # Validate rotation values
    for name, val in [("rotate_x", rotate_x), ("rotate_y", rotate_y), ("rotate_z", rotate_z)]:
        if val not in (0, 90, 180, 270, -90, -180, -270):
            raise ValueError(f"Invalid {name}={val}. Must be 0, 90, 180, or 270 (or negative equivalents).")

    # Convert to k values for np.rot90 (k = number of quarter turns; negative angles turn the other way).
    # Directions per axis: see load_volume_metadata.
    def angle_to_k(angle: int) -> int:
        angle = angle % 360  # Normalize -90 -> 270, etc.
        return angle // 90

    # Data is in (z, y, x) order = (axis0, axis1, axis2)
    # Rotation around X axis = axis 2 in array terms
    # Rotation around Y axis = axis 1 in array terms
    # Rotation around Z axis = axis 0 in array terms

    k_x = angle_to_k(rotate_x)
    k_y = angle_to_k(rotate_y)
    k_z = angle_to_k(rotate_z)

    if k_x:
        data = rotate_volume_90(data, axis=2, k=k_x)  # X is axis 2
        transforms_applied.append(f"rotate_X({rotate_x}°)")
        # Rotation around X (axis 2) swaps axes 0 and 1 (z and y) when k is odd
        if k_x % 2 == 1:
            spacing_order[0], spacing_order[1] = spacing_order[1], spacing_order[0]
    if k_y:
        data = rotate_volume_90(data, axis=1, k=k_y)  # Y is axis 1
        transforms_applied.append(f"rotate_Y({rotate_y}°)")
        # Rotation around Y (axis 1) swaps axes 0 and 2 (z and x) when k is odd
        if k_y % 2 == 1:
            spacing_order[0], spacing_order[2] = spacing_order[2], spacing_order[0]
    if k_z:
        data = rotate_volume_90(data, axis=0, k=k_z)  # Z is axis 0
        transforms_applied.append(f"rotate_Z({rotate_z}°)")
        # Rotation around Z (axis 0) swaps axes 1 and 2 (y and x) when k is odd
        if k_z % 2 == 1:
            spacing_order[1], spacing_order[2] = spacing_order[2], spacing_order[1]

    # Apply flips after rotations
    axes = volume_meta.get("axes", {})
    flip_x = axes.get("flip_x", False)
    flip_y = axes.get("flip_y", False)
    flip_z = axes.get("flip_z", False)

    # Data is in (z, y, x) order, so:
    # - flip_x affects axis 2
    # - flip_y affects axis 1
    # - flip_z affects axis 0
    if flip_z:
        data = np.flip(data, axis=0)
        transforms_applied.append("flip_Z")
    if flip_y:
        data = np.flip(data, axis=1)
        transforms_applied.append("flip_Y")
    if flip_x:
        data = np.flip(data, axis=2)
        transforms_applied.append("flip_X")

    if transforms_applied:
        print(f"Applied transforms: {', '.join(transforms_applied)}")

    # Transform spacing if provided
    new_spacing = None
    if spacing is not None:
        sx, sy, sz = spacing
        orig_spacing = (sx, sy, sz)
        # spacing_order[i] tells us which original spacing to use for output axis i
        # Output is (z, y, x), so we need (sz_new, sy_new, sx_new)
        new_sz = orig_spacing[spacing_order[0]]
        new_sy = orig_spacing[spacing_order[1]]
        new_sx = orig_spacing[spacing_order[2]]
        new_spacing = (new_sx, new_sy, new_sz)
        if new_spacing != spacing:
            print(f"Transformed spacing from ({sx}, {sy}, {sz}) to ({new_sx}, {new_sy}, {new_sz})")

    return data, new_spacing


def load_raw_volume_as_grid(indir: Path) -> pv.ImageData:
    pv = import_pyvista()
    raw_files = list(indir.glob("*.raw"))
    if not raw_files:
        sys.stderr.write(f"Error: no .raw file found in {indir}\n")
        sys.exit(1)
    if len(raw_files) > 1:
        sys.stderr.write(f"Error: multiple .raw files found in {indir}; not sure which to use.\n")
        for rf in raw_files:
            sys.stderr.write(f"  - {rf.name}\n")
        sys.exit(1)

    raw_path = raw_files[0]
    m = re.search(r"_(\d+)x(\d+)x(\d+)_([A-Za-z0-9]+)\.raw$", raw_path.name)
    if not m:
        sys.stderr.write(
            f"Error: could not parse dimensions/dtype from raw filename '{raw_path.name}'.\n"
            "Expected pattern like '*_NXxNYxNZ_DTYPE.raw'\n"
        )
        sys.exit(1)

    nx = int(m.group(1))
    ny = int(m.group(2))
    nz = int(m.group(3))
    dtype_str = m.group(4).lower()

    dtype_map = {
        "uint8": np.uint8,
        "uchar": np.uint8,
        "uint16": np.uint16,
        "ushort": np.uint16,
        "uint32": np.uint32,
        "int16": np.int16,
        "short": np.int16,
        "int32": np.int32,
        "float32": np.float32,
        "float": np.float32,
        "float64": np.float64,
        "double": np.float64,
    }

    if dtype_str not in dtype_map:
        sys.stderr.write(f"Error: unsupported dtype '{dtype_str}' in filename '{raw_path.name}'.\n")
        sys.exit(1)

    dtype = dtype_map[dtype_str]

    spacing_path = indir / "spacing.txt"
    if not spacing_path.is_file():
        sys.stderr.write(f"Error: spacing.txt not found in {indir}\n")
        sys.exit(1)

    spacing_text = spacing_path.read_text().strip().replace(",", " ")
    parts = [p for p in spacing_text.split() if p]
    if len(parts) != 3:
        sys.stderr.write(
            f"Error: spacing.txt must contain exactly 3 values (sx sy sz), got: '{spacing_text}'\n"
        )
        sys.exit(1)

    sx, sy, sz = map(float, parts)
    print(f"Parsed RAW volume: {nx} x {ny} x {nz}, dtype={dtype_str}")
    print(f"Spacing: ({sx}, {sy}, {sz})")

    nvox = nx * ny * nz
    data = np.fromfile(raw_path, dtype=dtype)
    if data.size != nvox:
        sys.stderr.write(
            f"Error: RAW file size mismatch. Expected {nvox} elements, got {data.size}\n"
        )
        sys.exit(1)

    # Stored as (z, y, x) for convenient C-flattening into x-fastest cell order
    data = data.reshape((nz, ny, nx))

    # Load volume metadata and apply any axis transformations (including spacing)
    volume_meta = load_volume_metadata(indir)
    data, new_spacing = apply_volume_transforms(data, volume_meta, spacing=(sx, sy, sz))

    # After rotation, data shape may have changed - extract new dimensions
    # Data is in (z, y, x) order, so shape is (new_nz, new_ny, new_nx)
    new_nz, new_ny, new_nx = data.shape
    new_sx, new_sy, new_sz = new_spacing if new_spacing else (sx, sy, sz)

    if (new_nx, new_ny, new_nz) != (nx, ny, nz):
        print(f"After rotation: shape changed from ({nx}, {ny}, {nz}) to ({new_nx}, {new_ny}, {new_nz})")

    grid = pv.ImageData(
        dimensions=(new_nx + 1, new_ny + 1, new_nz + 1),
        spacing=(new_sx, new_sy, new_sz),
        origin=(0.0, 0.0, 0.0),
    )

    grid.cell_data["scalars"] = data.ravel(order="C")
    print(f"Created uniform grid from RAW with {grid.n_cells} cells.")
    return grid


def npz_pick_volume_array(npz: np.lib.npyio.NpzFile, prefer_key: Optional[str] = None) -> np.ndarray:
    if prefer_key is not None:
        if prefer_key not in npz.files:
            raise KeyError(f"Requested key '{prefer_key}' not found in npz. Available keys: {npz.files}")
        return np.asarray(npz[prefer_key])

    # Prefer a key named "data" if present
    if "data" in npz.files:
        return np.asarray(npz["data"])

    # Otherwise: first 3D, else largest
    best = None
    for k in npz.files:
        a = np.asarray(npz[k])
        if a.ndim == 3:
            return a
        if best is None or a.size > best.size:
            best = a
    if best is None:
        raise RuntimeError("NPZ contains no arrays.")
    return np.asarray(best)


def parse_npz_shape(spec: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """``"NX,NY,NZ"`` -> (NX, NY, NZ); None/empty -> None."""
    if not spec:
        return None
    parts = [p for p in spec.replace(",", " ").split() if p]
    if len(parts) != 3:
        raise ValueError(f"--npz-shape must be 3 integers like '100,178,100', got {spec!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def coerce_to_3d(vol: np.ndarray, npz_path: Path, shape: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
    """Return a 3D (x, y, z) volume.

    A 4D array loses its singleton axes (or keeps only its first entry along axis 0). A flattened
    1-D array needs ``shape`` = (NX, NY, NZ) and is reshaped in C order, i.e. the flat index is
    ``(ix * NY + iy) * NZ + iz`` (z varies fastest) -- exactly the reshape the original pipeline
    hardcoded for its 100x178x100 NPZ dataset.
    """
    v = np.asarray(vol)
    if v.ndim == 4:
        ones = [i for i, d in enumerate(v.shape) if d == 1]
        if ones:
            v = np.squeeze(v, axis=tuple(ones))
        else:
            v = v[0]
    if v.ndim == 3:
        return v
    if v.ndim == 1:
        if shape is None:
            raise RuntimeError(
                f"NPZ '{npz_path.name}' holds a flattened 1-D array of {v.size} values; pass "
                f"--npz-shape NX,NY,NZ (reshaped in C order: z varies fastest)."
            )
        nx, ny, nz = shape
        if nx * ny * nz != v.size:
            raise RuntimeError(
                f"NPZ '{npz_path.name}' is 1-D with {v.size} values, but --npz-shape {nx},{ny},{nz} "
                f"needs {nx * ny * nz}."
            )
        return v.reshape((nx, ny, nz))
    raise RuntimeError(f"NPZ '{npz_path.name}' has unsupported shape {v.shape} (ndim={v.ndim}).")


def load_npz_volume_as_grid(
    indir: Path,
    prefer_key: Optional[str] = None,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    shape: Optional[Tuple[int, int, int]] = None,
) -> pv.ImageData:
    """``indir``'s single *.npz as ImageData cell scalars (float32; ``shape``: see ``coerce_to_3d``).

    The array is indexed (x, y, z). volume.json flips/rotations and the spacing swaps act exactly as for a RAW
    file holding the same volume.
    """
    pv = import_pyvista()
    npz_files = list(indir.glob("*.npz"))
    if not npz_files:
        sys.stderr.write(f"Error: no .npz file found in {indir}\n")
        sys.exit(1)
    if len(npz_files) > 1:
        sys.stderr.write(f"Error: multiple .npz files found in {indir}; not sure which to use.\n")
        for f in npz_files:
            sys.stderr.write(f"  - {f.name}\n")
        sys.exit(1)

    npz_path = npz_files[0]
    print(f"Loading NPZ volume: {npz_path} ...")

    with np.load(npz_path, allow_pickle=False) as npz:
        raw = npz_pick_volume_array(npz, prefer_key=prefer_key)
        raw = np.asarray(raw)
        print(f"NPZ keys: {list(npz.files)}")
        print(f"Selected array shape: {raw.shape}, dtype={raw.dtype}")

    vol_xyz = coerce_to_3d(raw, npz_path=npz_path, shape=shape)

    # volume.json transforms work on (z, y, x) arrays, the layout of RAW input: transposing first makes them act
    # on the same axes as for a RAW file of the same volume
    vol_zyx = np.transpose(vol_xyz, (2, 1, 0))
    volume_meta = load_volume_metadata(indir)
    vol_zyx, new_spacing = apply_volume_transforms(vol_zyx, volume_meta, spacing=spacing)

    nz, ny, nx = map(int, vol_zyx.shape)
    sx, sy, sz = map(float, new_spacing if new_spacing else spacing)

    grid = pv.ImageData(
        dimensions=(nx + 1, ny + 1, nz + 1),
        spacing=(sx, sy, sz),
        origin=(0.0, 0.0, 0.0),
    )

    # C order of a (z, y, x) array = VTK's x-fastest cell order (as for RAW input); NPZ values are stored as float32
    grid.cell_data["scalars"] = np.asarray(vol_zyx, dtype=np.float32).ravel(order="C")

    print(f"Created uniform grid from NPZ with {grid.n_cells} cells (nx,ny,nz)=({nx},{ny},{nz}).")
    return grid


def build_regular_grid_sample(src: pv.DataSet, grid_n: int) -> pv.ImageData:
    """Resample an unstructured mesh onto ``grid_n`` x ``grid_n`` x ``grid_n`` voxels spanning its bounds.

    The mesh is probed (``vtkProbeFilter``) at the voxel centres, and every probed value becomes one cell scalar
    (``as_cell_scalar_grid``). Points outside the mesh get VTK's probe default, 0.
    """
    pv = import_pyvista()
    if grid_n < 1:
        raise ValueError("--grid-n must be >= 1")
    xmin, xmax, ymin, ymax, zmin, zmax = src.bounds
    n = int(grid_n)
    dx, dy, dz = (xmax - xmin) / n, (ymax - ymin) / n, (zmax - zmin) / n
    print(f"Resampling onto {n} x {n} x {n} voxels (--grid-n {n})")
    print(f"  origin = ({xmin}, {ymin}, {zmin})")
    print(f"  spacing = ({dx}, {dy}, {dz})")

    probe = pv.ImageData(
        dimensions=(n, n, n),
        spacing=(dx, dy, dz),
        origin=(xmin + 0.5 * dx, ymin + 0.5 * dy, zmin + 0.5 * dz),
    )
    sampled = as_cell_scalar_grid(probe.sample(src))
    print("Sampled original mesh onto uniform grid.")
    return sampled


def load_volume_grid(
    indir: Path,
    grid_n: int = 512,
    npz_key: Optional[str] = None,
    npz_spacing: str = "1,1,1",
    npz_shape: Optional[str] = None,
) -> pv.ImageData:
    """Load ``indir``'s volume as cell scalars (``as_cell_scalar_grid``). Priority: data.vti > *.raw > *.npz > data.vtu.

    ``npz_key`` / ``npz_spacing`` ("sx,sy,sz") / ``npz_shape`` ("NX,NY,NZ", required for a
    flattened 1-D array, see ``coerce_to_3d``) apply to NPZ input only. An unstructured VTU is
    resampled onto ``grid_n``^3 voxels (``build_regular_grid_sample``).

    A data.vti holding point data is converted (one voxel per point) and the original is renamed to
    data.points.vti, so that the caller's ``save_vti_cache`` writes the converted grid as data.vti; a
    surface.vtp / metadata.json derived from the point grid by an earlier run is removed (they are rewritten
    from the converted grid). Exits the process if nothing loadable is found.
    """
    pv = import_pyvista()
    vtu_path = indir / "data.vtu"
    vti_path = indir / "data.vti"
    if vti_path.is_file():
        # Structured grid (the cache of an earlier run, or the input itself) - no resampling
        print(f"Loading structured grid (VTI): {vti_path}...")
        loaded = pv.read(str(vti_path))
        sampled = as_cell_scalar_grid(loaded)
        if sampled is not loaded:
            backup = indir / "data.points.vti"
            if backup.exists():
                sys.stderr.write(f"Error: {vti_path} holds point data and {backup} exists already; "
                                 f"remove one of them.\n")
                sys.exit(1)
            vti_path.rename(backup)
            print(f"[info] Kept the point-data input as {backup.name}; data.vti is rewritten with cell scalars")
            for stale in ("surface.vtp", "metadata.json"):
                if (indir / stale).is_file():
                    (indir / stale).unlink()
                    print(f"[info] Removed {stale} (derived from the point grid; rewritten now)")
        print(f"Loaded ImageData with {sampled.n_cells} cells (no resampling needed).")
        return sampled

    # Try RAW first (structured), then NPZ (structured), then VTU (may need resampling)
    raw_files = list(indir.glob("*.raw"))
    npz_files = list(indir.glob("*.npz"))

    if raw_files:
        print("Loading RAW volume (structured)...")
        sampled = load_raw_volume_as_grid(indir)
    elif npz_files:
        print("Loading NPZ volume (structured)...")
        spacing_txt = npz_spacing.replace(",", " ")
        parts = [p for p in spacing_txt.split() if p]
        if len(parts) != 3:
            raise ValueError(f"--npz-spacing must be 3 values like '1,1,1', got {npz_spacing!r}")
        spacing = (float(parts[0]), float(parts[1]), float(parts[2]))
        sampled = load_npz_volume_as_grid(indir, prefer_key=npz_key, spacing=spacing, shape=parse_npz_shape(npz_shape))
    elif vtu_path.is_file():
        print(f"Loading VTU: {vtu_path}...")
        src = pv.read(str(vtu_path))
        # Check if VTU is actually an ImageData (structured) that doesn't need resampling
        if isinstance(src, pv.ImageData):
            print("VTU contains structured ImageData - no resampling needed.")
            sampled = as_cell_scalar_grid(src)
        else:
            print("VTU contains unstructured data - resampling to uniform grid.")
            sampled = build_regular_grid_sample(src, grid_n)
    else:
        sys.stderr.write(
            f"Error: {indir} has no data.vti, no .raw, no .npz, and no data.vtu. Nothing to do.\n"
        )
        sys.exit(1)
    return sampled


def extract_surface(mesh: pv.DataSet) -> pv.PolyData:
    """Boundary surface of a grid (``vtkDataSetSurfaceFilter``): the depth geometry of the GT renderer.

    Used for surface.vtp (prep) and by the GT renderer when surface.vtp is absent, so both give the same mesh.
    """
    try:
        return mesh.extract_surface(algorithm="dataset_surface")  # current default, pinned explicitly
    except TypeError:  # pyvista without ``algorithm``: always vtkDataSetSurfaceFilter
        return mesh.extract_surface()


def save_surface(mesh: pv.DataSet, path: Path, overwrite: bool = True) -> bool:
    """Write ``extract_surface(mesh)`` to ``path`` (surface.vtp); with ``overwrite=False`` keep an existing file.

    Returns True if the file was written.
    """
    if not overwrite and path.is_file():
        return False
    surface = extract_surface(mesh)
    surface.save(str(path))
    print(f"Wrote {path.name} with {surface.n_points} points")
    return True


def save_vti_cache(sampled: pv.DataSet, vti_path: Path) -> None:
    """Write the loaded grid to ``vti_path`` (data.vti) unless it already exists."""
    pv = import_pyvista()
    if not vti_path.is_file():
        print(f"Caching structured grid as VTI at {vti_path} for future runs...")
        # Ensure we save as ImageData format
        if isinstance(sampled, pv.ImageData):
            sampled.save(str(vti_path))
        else:
            # Should not happen, but handle gracefully
            sampled.cast_to_unstructured_grid().save(str(vti_path))
        print("Wrote data.vti (structured grid cache).")
