"""Convert the project's existing window NPZs to DRIFT's six NPY inputs.

The historical archives contain object arrays and can be several gigabytes
when fully unpickled. Reuse the dataset's sequential archive reader and write
float32 memmaps in small batches. No training target or split is changed.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile

import numpy as np


SPLITS = ("train", "val", "test")
KINDS = ("x", "y")


def _archive_loader(field_builder: Path):
    path = field_builder / "build_dynamic_steff_memory.py"
    if not path.is_file():
        raise FileNotFoundError(path)
    sys.path.insert(0, str(field_builder))
    try:
        spec = importlib.util.spec_from_file_location("drift_window_archive_reader", path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.load_window_archive
    finally:
        sys.path.pop(0)


def convert(data_dir: Path, out_dir: Path, field_builder: Path,
            *, expected_nodes: int, batch_size: int = 8) -> None:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    data_dir = data_dir.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    field_builder = field_builder.resolve()
    sources = {split: data_dir / f"{split}.npz" for split in SPLITS}
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    targets = {f"{split}_{kind}.npy": out_dir / f"{split}_{kind}.npy"
               for split in SPLITS for kind in KINDS}
    existing = [str(path) for path in targets.values() if path.exists()]
    if existing:
        raise FileExistsError("refusing to replace existing cache files: " + ", ".join(existing))

    load_window_archive = _archive_loader(field_builder)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Build all six files before publishing any of them to the training path.
    with tempfile.TemporaryDirectory(prefix=".window_cache_build_", dir=out_dir) as temp_name:
        temporary = Path(temp_name)
        for split, source in sources.items():
            archive, x, y = load_window_archive(source)
            try:
                if len(x) != len(y):
                    raise ValueError(f"{source}: x/y sample counts differ")
                for kind, array in (("x", x), ("y", y)):
                    if array.ndim != 4 or array.shape[1:] != (48, expected_nodes, 3):
                        raise ValueError(
                            f"{source}:{kind} has shape {array.shape}; "
                            f"expected [samples, 48, {expected_nodes}, 3]"
                        )
                    destination = temporary / f"{split}_{kind}.npy"
                    output = np.lib.format.open_memmap(
                        destination, mode="w+", dtype=np.float32, shape=array.shape
                    )
                    for start in range(0, len(array), batch_size):
                        stop = min(start + batch_size, len(array))
                        output[start:stop] = np.asarray(array[start:stop], dtype=np.float32)
                    output.flush()
                    del output
                    print(f"built {destination.name}: {tuple(array.shape)}", flush=True)
            finally:
                archive.close()
        for name, target in targets.items():
            (temporary / name).replace(target)
    print(f"ready: {out_dir}", flush=True)
