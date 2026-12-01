"""Build a Dynamic-Direct-RAG memory with no weekly embedding field.

The memory stores keys produced by ``DynamicSTEFFEncoder`` and absolute future
values from the training split.  It deliberately does not reuse the legacy
AlphaTraffic/RAST ``rast_memory.npz`` because that key space is incompatible
with the new STEFF encoder.

Example
-------
python build_dynamic_steff_memory.py \
  --data_dir "01 data/PEMS-BAY" \
  --steff_checkpoint "03 outputs/PEMS-BAY/steff_baseline_fresh/best_baseline_fresh.pt" \
  --embedding_dir "01 data/PEMS-BAY" \
  --out_dir "03 outputs/PEMS-BAY/dynamic_steff_memory"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Optional

import numpy as np
import torch

from model.model import DynamicDirectRAGForecaster
from runtime_utils import current_rss_bytes, peak_gpu_bytes, sha256_file, tree_size


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def load_scaler(path: Path) -> tuple[float, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mean = float(payload["mean"])
    std = max(float(payload["std"]), 1e-6)
    return mean, std


class StreamingObjectArray:
    """Sequential reader for the object-dtype arrays in the supplied NPZs.

    ``np.load(..., allow_pickle=True)`` materializes several GB for PEMS-BAY.
    The files were written by ``np.save`` as one pickle containing scalar
    values, so we decode one [P,N,3] sample at a time and retain no full array.
    Indices must be requested in nondecreasing order.
    """

    def __init__(self, archive: zipfile.ZipFile, member: str, shape):
        self.archive = archive
        self.member = member
        self.shape = tuple(int(v) for v in shape)
        self.ndim = len(self.shape)
        self.dtype = np.dtype(object)
        self._stream = archive.open(member, "r")
        self._skip_npy_header()
        self._find_data_start()
        self._next_sample = 0
        self._items_per_sample = int(np.prod(self.shape[1:]))

    def _skip_npy_header(self):
        magic = self._stream.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{self.member} is not an NPY stream")
        version = self._stream.read(2)
        if version != b"\x01\x00":
            raise ValueError("only NPY v1 object arrays are supported")
        header_len = struct.unpack("<H", self._stream.read(2))[0]
        self._stream.read(header_len)

    def _find_data_start(self):
        # For np.save(object_array), the pickle prefix ends with EMPTY_LIST,
        # BINPUT, MARK.  The first ']' after the NPY header is that list.
        seen_empty = False
        while True:
            byte = self._stream.read(1)
            if not byte:
                raise ValueError("truncated object-array pickle")
            if not seen_empty and byte == b"]":
                seen_empty = True
                continue
            if seen_empty and byte == b"(":
                return

    def _read_scalar(self):
        opcode = self._stream.read(1)
        # Large object arrays are emitted in APPENDS chunks (1000 values in
        # the supplied files): ``e (`` separates two chunks.  Protocol-4
        # writers may also insert MEMOIZE/BINPUT between chunks.
        while opcode in (b"e", b"(", b"\x94", b"q"):
            if opcode == b"q":
                self._stream.read(1)
            opcode = self._stream.read(1)
        if opcode == b"G":
            return struct.unpack(">d", self._stream.read(8))[0]
        if opcode == b"K":
            return self._stream.read(1)[0]
        if opcode == b"M":
            return struct.unpack("<H", self._stream.read(2))[0]
        if opcode == b"J":
            return struct.unpack("<i", self._stream.read(4))[0]
        if opcode == b"I":
            line = bytearray()
            while True:
                byte = self._stream.read(1)
                if byte in (b"\n", b"\r"):
                    break
                line.extend(byte)
            return int(line.decode("ascii"))
        raise ValueError(f"unexpected pickle data opcode {opcode!r}")

    def _read_next_sample(self):
        values = np.empty(self._items_per_sample, dtype=np.float32)
        for pos in range(self._items_per_sample):
            values[pos] = self._read_scalar()
        sample = values.reshape(self.shape[1:])
        self._next_sample += 1
        return sample

    def get_many(self, indices):
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if len(indices) and np.any(indices[1:] < indices[:-1]):
            raise ValueError("streaming object arrays require sorted indices")
        result = []
        for target in indices:
            if target < self._next_sample:
                raise ValueError("streaming object array cannot seek backwards")
            sample = None
            while self._next_sample <= int(target):
                sample = self._read_next_sample()
            result.append(sample)
        return np.asarray(result, dtype=np.float32)

    def __getitem__(self, item):
        if isinstance(item, (int, np.integer)):
            return self.get_many([int(item)])[0]
        if isinstance(item, slice):
            start, stop, step = item.indices(self.shape[0])
            return self.get_many(np.arange(start, stop, step, dtype=np.int64))
        return self.get_many(item)

    def __len__(self):
        return self.shape[0]

    def close(self):
        self._stream.close()


class WindowArchive:
    def __init__(self, path: Path):
        self.path = path
        self._zip = zipfile.ZipFile(path, "r")
        self.files = self._zip.namelist()
        self.arrays = {}
        self._numeric_archive = None
        for name in ("x.npy", "y.npy"):
            with self._zip.open(name, "r") as stream:
                version = np.lib.format.read_magic(stream)
                if version != (1, 0):
                    raise ValueError(f"only NPY v1.0 headers are supported, got {version}")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
            if dtype.hasobject:
                self.arrays[name[:-4]] = StreamingObjectArray(
                    self._zip, name, shape
                )
            else:
                if self._numeric_archive is None:
                    self._numeric_archive = np.load(path, allow_pickle=False)
                self.arrays[name[:-4]] = self._numeric_archive[name[:-4]]
        self.x = self.arrays["x"]
        self.y = self.arrays["y"]

    def close(self):
        for array in self.arrays.values():
            if isinstance(array, StreamingObjectArray):
                array.close()
        if self._numeric_archive is not None:
            self._numeric_archive.close()
        self._zip.close()


def load_window_archive(path: Path):
    """Load an x/y archive while preserving compatibility with object NPZs.

    The project data were historically saved as object arrays.  Slicing is
    converted to float32 at batch time, so callers can use ``max_samples`` for
    a bounded preliminary run before allocating a full training cache.
    """

    archive = WindowArchive(path)
    if "x" not in archive.arrays or "y" not in archive.arrays:
        archive.close()
        raise ValueError(f"{path} must contain x and y")
    x = archive.x
    y = archive.y
    if x.ndim != 4 or x.shape[-1] != 3:
        archive.close()
        raise ValueError(f"{path}: x must be [S,P,N,3], got {x.shape}")
    if y.ndim != 4 or y.shape[-1] != 3:
        archive.close()
        raise ValueError(f"{path}: y must be [S,Q,N,3], got {y.shape}")
    return archive, x, y


def load_query_array(path: Path, split: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as data:
        key = f"{split}_query"
        if key not in data.files:
            raise ValueError(f"{path} is missing {key}")
        query = np.asarray(data[key], dtype=np.float32)
    if query.ndim != 3:
        raise ValueError(f"{key} must be [S,N,D], got {query.shape}")
    return query


def make_context_batch(
    query_sequence: np.ndarray,
    sample_indices: np.ndarray,
    input_len: int,
) -> np.ndarray:
    """Return [B,input_len,N,D], left-padding early query history."""

    sample_indices = np.asarray(sample_indices, dtype=np.int64)
    offsets = np.arange(input_len - 1, -1, -1, dtype=np.int64)
    positions = sample_indices[:, None] - offsets[None, :]
    positions = np.maximum(positions, 0)
    return np.ascontiguousarray(query_sequence[positions])


def make_config(
    *,
    nodes: int,
    d_model: int,
    num_heads: int,
    input_len: int,
    output_len: int,
    slots_per_day: int,
    dropout: float,
    use_day_of_week: bool = True,
) -> SimpleNamespace:
    return SimpleNamespace(
        slots_per_day=slots_per_day,
        nodes=nodes,
        d_model=d_model,
        num_heads=num_heads,
        input_len=input_len,
        output_len=output_len,
        dropout=dropout,
        use_rast=False,
        use_day_of_week=use_day_of_week,
    )


def load_model(
    args: argparse.Namespace,
    *,
    nodes: int,
    mean: float,
    std: float,
    device: torch.device,
    use_day_of_week: bool = True,
) -> DynamicDirectRAGForecaster:
    cfg = make_config(
        nodes=nodes,
        d_model=args.d_model,
        num_heads=args.num_heads,
        input_len=args.input_len,
        output_len=args.output_len,
        slots_per_day=args.slots_per_day,
        dropout=args.dropout,
        use_day_of_week=use_day_of_week,
    )
    model = DynamicDirectRAGForecaster(
        cfg,
        mean=mean,
        std=std,
        dropout=args.dropout,
        retrieval_temperature=args.retrieval_temperature,
    )
    # This is a trusted project checkpoint.  PyTorch 2.6 defaults to
    # weights_only=True, but train_steff_daily.py stores pathlib metadata in
    # the full payload, so the safe project-local load must explicitly keep
    # the complete checkpoint payload.  The fallback preserves compatibility
    # with older PyTorch versions that do not expose weights_only.
    try:
        checkpoint = torch.load(
            args.steff_checkpoint, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(args.steff_checkpoint, map_location="cpu")
    source = checkpoint.get("model", checkpoint.get("state_dict", checkpoint)) if isinstance(checkpoint, dict) else checkpoint.state_dict()
    # P1 branch specialization saves the full forecaster, whose encoder keys
    # are prefixed with ``encoder.``.  The memory builder consumes an encoder
    # checkpoint, so unwrap that namespace before transplanting STEFF core.
    encoder_source = (
        {name.removeprefix("encoder."): value for name, value in source.items() if name.startswith("encoder.")}
        if any(name.startswith("encoder.") for name in source) else source
    )
    report = model.load_steff_core(
        {"state_dict": encoder_source},
        include_dynamic_projection=args.daily_field_dir is not None,
    )
    # A branch-specialization checkpoint may additionally contain the learned
    # query/temporal/spatial retrieval projections.  They are optional so old
    # P0/STEFF checkpoints remain fully compatible.
    optional = {
        name: value for name, value in encoder_source.items()
        if name.startswith(("query_projection.", "temporal_memory_projection.", "spatial_memory_projection."))
    }
    if optional:
        model.encoder.load_state_dict(optional, strict=False)
        report["retrieval_projection_keys"] = len(optional)
    model.to(device)
    model.encoder.eval()
    for parameter in model.encoder.parameters():
        parameter.requires_grad_(False)
    model._core_load_report = report
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build no-weekly-field Dynamic-Direct-RAG memory"
    )
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument(
        "--query_cache",
        type=Path,
        default=None,
        help="Deprecated transitional input; omitted in history-only dynamic-field mode.",
    )
    parser.add_argument("--steff_checkpoint", type=Path, required=True)
    parser.add_argument(
        "--embedding_dir",
        type=Path,
        required=True,
        help="Directory containing scaler.json; dynamic_field itself is not read.",
    )
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument(
        "--daily_field_dir", type=Path, default=None,
        help="Causal daily field directory; when set, fields are keyed by train origins.",
    )
    parser.add_argument("--use_day_of_week", action="store_true")
    parser.add_argument("--input_len", type=int, default=48)
    parser.add_argument("--output_len", type=int, default=48)
    parser.add_argument("--support_len", type=int, default=288)
    parser.add_argument("--slots_per_day", type=int, default=288)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--retrieval_temperature", type=float, default=0.1)
    parser.add_argument("--reuse_cache", action="store_true")
    parser.add_argument("--force_rebuild", action="store_true")
    return parser.parse_args()


def memory_cache_key(args, data_dir: Path, embedding_dir: Path, out_dir: Path) -> str:
    sources = {
        "train": sha256_file(data_dir / "train.npz"),
        "steff_checkpoint": sha256_file(args.steff_checkpoint),
        "scaler": sha256_file(embedding_dir / "scaler.json"),
    }
    if args.daily_field_dir is not None:
        manifest = args.daily_field_dir.expanduser().resolve() / "manifest.json"
        sources["daily_field_manifest"] = sha256_file(manifest) if manifest.is_file() else None
    payload = {
        "format": "daily_memory_cache_key_v1", "sources": sources,
        "input_len": args.input_len, "output_len": args.output_len,
        "support_len": args.support_len, "d_model": args.d_model,
        "num_heads": args.num_heads, "dropout": args.dropout,
        "batch_size": args.batch_size, "max_samples": args.max_samples,
        "seed": args.seed, "use_day_of_week": args.use_day_of_week,
        "out_dir": str(out_dir),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def memory_cache_complete(out_dir: Path) -> bool:
    names = ("manifest.json", "encoder_state.pt", "keys.npy", "temporal_keys.npy",
             "spatial_keys.npy", "values.npy", "quality.npy", "sample_index.npy",
             "key_start.npy", "key_end.npy", "value_start.npy", "value_end.npy",
             "minute_of_day.npy", "node_id.npy")
    return all((out_dir / name).is_file() for name in names)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    data_dir = args.data_dir.expanduser().resolve()
    embedding_dir = args.embedding_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    required_paths = (
        data_dir / "train.npz",
        args.steff_checkpoint.expanduser().resolve(),
        embedding_dir / "scaler.json",
    )
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(f"required memory input is missing: {path}")
    requested_key = memory_cache_key(args, data_dir, embedding_dir, out_dir)
    manifest_path = out_dir / "manifest.json"
    if args.reuse_cache and not args.force_rebuild and memory_cache_complete(out_dir):
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("cache_key") == requested_key:
            runtime_path = out_dir / "runtime.json"
            runtime = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.is_file() else {
                "format": "daily_runtime_v1", "phases": []
            }
            runtime["cache_hits"] = int(runtime.get("cache_hits", 0)) + 1
            runtime["cache_reuses"] = int(runtime.get("cache_reuses", 0)) + 1
            runtime["last_request"] = {"cache_hit": True, "cache_key": requested_key}
            runtime_path.write_text(json.dumps(runtime, ensure_ascii=False, indent=2), encoding="utf-8")
            print(json.dumps({"cache_hit": True, "cache_key": requested_key,
                              "out_dir": str(out_dir)}, ensure_ascii=False, indent=2))
            return

    train_path = data_dir / "train.npz"

    mean, std = load_scaler(embedding_dir / "scaler.json")
    archive, x_obj, y_obj = load_window_archive(train_path)
    raw_sample_count = len(x_obj)
    if len(y_obj) != raw_sample_count:
        archive.close()
        raise ValueError("train x/y sample counts do not match")
    sample_positions = np.arange(raw_sample_count, dtype=np.int64)
    if args.daily_field_dir is not None:
        sample_positions = sample_positions[
            args.input_len + sample_positions >= args.support_len
        ]
    if args.max_samples > 0:
        sample_positions = sample_positions[:args.max_samples]
    sample_count = len(sample_positions)
    nodes = int(x_obj.shape[2])

    device = resolve_device(args.device)
    model = load_model(
        args,
        nodes=nodes,
        mean=mean,
        std=std,
        device=device,
        use_day_of_week=args.use_day_of_week,
    )
    encoder_state_path = out_dir / "encoder_state.pt"
    torch.save(model.encoder.state_dict(), encoder_state_path)

    keys_path = out_dir / "keys.npy"
    temporal_keys_path = out_dir / "temporal_keys.npy"
    spatial_keys_path = out_dir / "spatial_keys.npy"
    values_path = out_dir / "values.npy"
    quality_path = out_dir / "quality.npy"
    sample_index_path = out_dir / "sample_index.npy"
    key_end_path = out_dir / "key_end.npy"
    key_start_path = out_dir / "key_start.npy"
    value_start_path = out_dir / "value_start.npy"
    value_end_path = out_dir / "value_end.npy"
    minute_of_day_path = out_dir / "minute_of_day.npy"
    node_id_path = out_dir / "node_id.npy"
    keys = np.lib.format.open_memmap(
        keys_path,
        mode="w+",
        dtype=np.float32,
        shape=(sample_count, nodes, args.d_model),
    )
    temporal_keys = np.lib.format.open_memmap(
        temporal_keys_path,
        mode="w+",
        dtype=np.float32,
        shape=(sample_count, nodes, args.d_model),
    )
    spatial_keys = np.lib.format.open_memmap(
        spatial_keys_path,
        mode="w+",
        dtype=np.float32,
        shape=(sample_count, nodes, args.d_model),
    )
    values = np.lib.format.open_memmap(
        values_path,
        mode="w+",
        dtype=np.float32,
        shape=(sample_count, nodes, args.output_len),
    )
    quality = np.lib.format.open_memmap(
        quality_path,
        mode="w+",
        dtype=np.float32,
        shape=(sample_count, nodes),
    )
    minute_of_day = np.lib.format.open_memmap(
        minute_of_day_path,
        mode="w+",
        dtype=np.int64,
        shape=(sample_count,),
    )
    sample_indices = sample_positions.copy()
    query_origin = (args.input_len + sample_indices).astype(np.int64)
    key_start = (query_origin - args.support_len).astype(np.int64)
    key_end = query_origin.copy()
    value_start = query_origin.copy()
    value_end = (value_start + args.output_len).astype(np.int64)

    model.eval()
    memory_disk_before = tree_size(out_dir)
    memory_started = time.perf_counter()
    daily_field_map = None
    if args.daily_field_dir is not None:
        daily_field_dir = args.daily_field_dir.expanduser().resolve()
        daily_values = np.load(daily_field_dir / "dynamic_day_field_train.npy", mmap_mode="r")
        daily_origins = np.load(daily_field_dir / "origin_index_train.npy")
        daily_field_map = {int(origin): i for i, origin in enumerate(daily_origins.tolist())}
    with torch.no_grad():
        for start in range(0, sample_count, args.batch_size):
            stop = min(start + args.batch_size, sample_count)
            indices = sample_positions[start:stop]
            x_batch = np.asarray(x_obj[indices], dtype=np.float32)
            minute_of_day[start:stop] = x_batch[:, -1, 0, 1].astype(np.int64)
            x_batch[..., 0] = (x_batch[..., 0] - mean) / std
            x_tensor = torch.from_numpy(x_batch).to(device=device)
            daily_context = None
            if daily_field_map is not None:
                origins = (args.input_len + indices).astype(np.int64)
                missing = [int(origin) for origin in origins if int(origin) not in daily_field_map]
                if missing:
                    archive.close()
                    raise KeyError(f"daily field missing origins: {missing[:5]}")
                daily_context = torch.from_numpy(
                    np.asarray(daily_values[[daily_field_map[int(origin)] for origin in origins]], dtype=np.float32)
                ).to(device=device)
            encoded_banks = model.encode_memory_banks(
                x_tensor, dynamic_context=None, daily_context=daily_context
            )
            batch_keys = encoded_banks["query"].cpu().numpy()
            batch_temporal_keys = encoded_banks["temporal_key"].cpu().numpy()
            batch_spatial_keys = encoded_banks["spatial_key"].cpu().numpy()
            batch_values = np.asarray(
                y_obj[indices], dtype=np.float32
            )[..., 0].transpose(0, 2, 1)
            if batch_values.shape[-1] != args.output_len:
                archive.close()
                raise ValueError(
                    f"train future length {batch_values.shape[-1]} "
                    f"!= output_len={args.output_len}"
                )
            keys[start:stop] = batch_keys
            temporal_keys[start:stop] = batch_temporal_keys
            spatial_keys[start:stop] = batch_spatial_keys
            values[start:stop] = batch_values
            finite = np.isfinite(batch_values).all(axis=-1)
            jumps = np.abs(np.diff(batch_values, axis=-1)).mean(axis=-1)
            level = np.nanmean(np.abs(batch_values), axis=-1)
            quality[start:stop] = np.where(
                finite,
                1.0 / (1.0 + jumps / np.maximum(level, 1.0)),
                0.0,
            ).astype(np.float32)
            if start == 0 or stop == sample_count or stop % (args.batch_size * 32) == 0:
                print(f"encoded {stop}/{sample_count} train windows", flush=True)

    keys.flush()
    temporal_keys.flush()
    spatial_keys.flush()
    values.flush()
    quality.flush()
    minute_of_day.flush()
    np.save(sample_index_path, sample_indices)
    np.save(key_start_path, key_start)
    np.save(key_end_path, key_end)
    np.save(value_start_path, value_start)
    np.save(value_end_path, value_end)
    np.save(node_id_path, np.arange(nodes, dtype=np.int64))
    archive.close()

    manifest = {
        "format": "dynamic_direct_rag_memory_v2",
        "cache_key": requested_key,
        "cache_binding": {
            "train_sha256": sha256_file(train_path),
            "steff_checkpoint_sha256": sha256_file(args.steff_checkpoint),
            "scaler_sha256": sha256_file(embedding_dir / "scaler.json"),
            "daily_field_manifest_sha256": (
                sha256_file(args.daily_field_dir.expanduser().resolve() / "manifest.json")
                if args.daily_field_dir is not None
                and (args.daily_field_dir.expanduser().resolve() / "manifest.json").is_file()
                else None
            ),
        },
        "sample_count": sample_count,
        "nodes": nodes,
        "d_model": args.d_model,
        "output_len": args.output_len,
        "input_len": args.input_len,
        "key_definition": "DynamicSTEFFEncoder(X_history, aligned_daily_context)" if args.daily_field_dir else "DynamicSTEFFEncoder(X_history, causal_dynamic_field(X_history))",
        "temporal_key_definition": "temporal_memory_projection(last_hidden, last_hidden - history_mean)",
        "spatial_key_definition": "spatial_memory_projection(last_hidden, last_hidden - network_mean)",
        "value_definition": "absolute train future traffic, shape [sample,node,horizon]",
        "quality_definition": "finite future and normalized mean absolute one-step change; [sample,node]",
        "query_origin_definition": "input_len + global_sample_index",
        "key_end_definition": "query_origin",
        "key_start_definition": "query_origin - support_len",
        "value_start_definition": "query_origin",
        "value_end_definition": "value_start + output_len",
        "strict_causal_rule": "value_end <= query_origin",
        "encoder_state": str(encoder_state_path),
        "banks": {
            "query": {"keys": str(keys_path), "storage_alias": "keys.npy"},
            "total": {"keys": str(keys_path)},
            "temporal": {"keys": str(temporal_keys_path)},
            "spatial": {"keys": str(spatial_keys_path)},
            "values": str(values_path),
            "quality": str(quality_path),
            "key_start": str(key_start_path),
            "key_end": str(key_end_path),
            "value_start": str(value_start_path),
            "value_end": str(value_end_path),
            "minute_of_day": str(minute_of_day_path),
            "node_id": str(node_id_path),
        },
        "dynamic_field": {
            "mode": "causal_daily_field" if args.daily_field_dir else "causal_history_only",
            "definition": "DailyDayEncoder(X[origin-287:origin])" if args.daily_field_dir else "LayerNorm(FC_1(speed)+STEmbedding(calendar)+causal_prefix_mean)",
            "external_query_cache": False,
        },
        "steff_checkpoint": str(args.steff_checkpoint.expanduser().resolve()),
        "scaler": str((embedding_dir / "scaler.json").resolve()),
        "core_load_report": getattr(model, "_core_load_report", {}),
        "seed": args.seed,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "runtime.json").write_text(
        json.dumps({"format": "daily_runtime_v1", "cache_hits": 0,
                    "cache_reuses": 0, "phases": [{
                        "name": "build_memory", "samples": sample_count,
                        "wall_clock_seconds": time.perf_counter() - memory_started,
                        "samples_per_second": (sample_count / max(time.perf_counter() - memory_started, 1e-9)),
                        "cpu_peak_rss_bytes": current_rss_bytes(),
                        "gpu_peak_memory_bytes": peak_gpu_bytes(device),
                        "disk_bytes_before": memory_disk_before,
                        "disk_bytes_after": tree_size(out_dir),
                        "disk_bytes_delta": tree_size(out_dir) - memory_disk_before,
                    }]}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
