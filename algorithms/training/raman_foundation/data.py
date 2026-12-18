"""拉曼光谱数据管线：读取文本和统一 NPZ，插值归一化，生成多视图并拼接训练批次。

统一容器按全局样本编号定位。较大的未压缩 NPY 成员采用只读内存映射，
随机抽取一条光谱时只访问所需数据页；小数组和压缩容器沿用 NumPy 的读取方式。
"""

from __future__ import annotations

import fnmatch
import json
import math
import random
import re
import struct
import zipfile
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


FLOAT_RE = re.compile(r"[-+]?(?:(?:\d*\.\d+)|(?:\d+\.?))(?:[eE][-+]?\d+)?")


class SpectrumFormatError(ValueError):
    """Raised when a text file does not look like a Raman spectrum."""


@dataclass(frozen=True)
class SpectrumStats:
    path: str
    n_points: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float


@dataclass(frozen=True)
class UnifiedSpectrumRecord:
    source_path: str
    source_kind: str
    output_path: Path
    spectra_count: int
    wavenumber_count: int
    invalid_rows_skipped: int = 0


def _as_path(value: str | Path) -> Path:
    return value if isinstance(value, Path) else Path(value)


def _matches_any(path: Path, patterns: Sequence[str]) -> bool:
    if not patterns:
        return False
    text = str(path).replace("\\", "/").lower()
    name = path.name.lower()
    return any(fnmatch.fnmatch(text, p.lower()) or fnmatch.fnmatch(name, p.lower()) for p in patterns)


def discover_spectrum_files(
    roots: str | Path | Sequence[str | Path],
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[Path]:
    """Find candidate .txt spectra under one or more roots.

    This deliberately only discovers candidate text files. Validation happens
    when a file is read, so non-spectrum text files can be filtered safely.
    """

    include = include or ["*.txt"]
    exclude = exclude or []
    if isinstance(roots, (str, Path)):
        roots = [roots]

    files: list[Path] = []
    for root_like in roots:
        root = _as_path(root_like)
        if root.is_file():
            candidates: Iterable[Path] = [root]
        else:
            candidates = root.rglob("*.txt")
        for path in candidates:
            if _matches_any(path, exclude):
                continue
            if include and not _matches_any(path, include):
                continue
            files.append(path)
            if limit is not None and len(files) >= limit:
                return files
    return files


def load_manifest(path: str | Path) -> list[Path]:
    with open(path, "r", encoding="utf-8") as f:
        return [Path(line.strip()) for line in f if line.strip() and not line.lstrip().startswith("#")]


def write_manifest(path: str | Path, files: Sequence[str | Path]) -> None:
    out = _as_path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for item in files:
            f.write(str(item) + "\n")


def load_unified_index(unified_root: str | Path, limit_containers: int | None = None) -> list[UnifiedSpectrumRecord]:
    root = _as_path(unified_root)
    index_path = root / "index.jsonl"
    if not index_path.exists():
        raise FileNotFoundError(f"unified index not found: {index_path}")

    records: list[UnifiedSpectrumRecord] = []
    with open(index_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item: dict[str, Any] = json.loads(line)
            output_path = Path(item["output_path"])
            if not output_path.is_absolute():
                output_path = root / output_path
            records.append(
                UnifiedSpectrumRecord(
                    source_path=str(item["source_path"]),
                    source_kind=str(item["source_kind"]),
                    output_path=output_path,
                    spectra_count=int(item["spectra_count"]),
                    wavenumber_count=int(item["wavenumber_count"]),
                    invalid_rows_skipped=int(item.get("invalid_rows_skipped", 0)),
                )
            )
            if limit_containers is not None and len(records) >= limit_containers:
                break
    if not records:
        raise ValueError(f"unified index is empty: {index_path}")
    return records


def read_spectrum_txt(
    path: str | Path,
    min_points: int = 64,
    min_wavenumber_span: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Read a two-column Raman spectrum from a text file.

    The parser tolerates headers, tabs, spaces, commas, and extra columns. Files
    are accepted only if the first numeric column spans a plausible wavenumber
    range and contains enough unique finite points.
    """

    xs: list[float] = []
    ys: list[float] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            values = FLOAT_RE.findall(line)
            if len(values) < 2:
                continue
            try:
                x = float(values[0])
                y = float(values[1])
            except ValueError:
                continue
            if math.isfinite(x) and math.isfinite(y):
                xs.append(x)
                ys.append(y)

    if len(xs) < min_points:
        raise SpectrumFormatError(f"too few numeric rows: {len(xs)}")

    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    uniq_x, inverse = np.unique(x, return_inverse=True)
    if len(uniq_x) < min_points:
        raise SpectrumFormatError(f"too few unique wavenumbers: {len(uniq_x)}")

    if len(uniq_x) != len(x):
        sums = np.zeros_like(uniq_x, dtype=np.float64)
        counts = np.zeros_like(uniq_x, dtype=np.float64)
        np.add.at(sums, inverse, y)
        np.add.at(counts, inverse, 1.0)
        x = uniq_x
        y = sums / np.maximum(counts, 1.0)

    if float(x[-1] - x[0]) < min_wavenumber_span:
        raise SpectrumFormatError(f"wavenumber span too small: {x[-1] - x[0]:.3f}")

    return x.astype(np.float32), y.astype(np.float32)


def spectrum_stats(path: str | Path, min_points: int = 64) -> SpectrumStats:
    x, y = read_spectrum_txt(path, min_points=min_points)
    return SpectrumStats(
        path=str(path),
        n_points=int(len(x)),
        x_min=float(x.min()),
        x_max=float(x.max()),
        y_min=float(y.min()),
        y_max=float(y.max()),
    )


#region 固定网格预处理与自监督视图增强
def robust_normalize(y: np.ndarray, mask: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    valid = y[mask > 0.5]
    if valid.size == 0:
        return np.zeros_like(y, dtype=np.float32)
    lo, hi = np.percentile(valid, [1.0, 99.0])
    clipped = np.clip(y, lo, hi)
    valid = clipped[mask > 0.5]
    median = np.median(valid)
    q25, q75 = np.percentile(valid, [25.0, 75.0])
    scale = max(float(q75 - q25), float(np.std(valid)), eps)
    normalized = (clipped - median) / scale
    normalized[mask <= 0.5] = 0.0
    return normalized.astype(np.float32)


def interpolate_to_grid(
    x: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray,
    min_coverage: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    mask = ((grid >= x[0]) & (grid <= x[-1])).astype(np.float32)
    coverage = float(mask.mean())
    if coverage < min_coverage:
        raise SpectrumFormatError(f"coverage too low for configured grid: {coverage:.3f}")
    interp = np.interp(grid, x, y, left=np.nan, right=np.nan).astype(np.float32)
    interp = np.nan_to_num(interp, nan=0.0)
    interp = robust_normalize(interp, mask)
    return interp, mask


class RamanPreprocessor:
    def __init__(
        self,
        grid_min: float = 300.0,
        grid_max: float = 4250.0,
        length: int = 2048,
        min_points: int = 64,
        min_coverage: float = 0.05,
        use_coverage_channel: bool = True,
    ) -> None:
        self.grid = np.linspace(grid_min, grid_max, length, dtype=np.float32)
        self.min_points = min_points
        self.min_coverage = min_coverage
        self.use_coverage_channel = use_coverage_channel

    @property
    def in_chans(self) -> int:
        return 2 if self.use_coverage_channel else 1

    def from_arrays(self, x: np.ndarray, y: np.ndarray) -> torch.Tensor:
        intensity, mask = interpolate_to_grid(
            np.asarray(x, dtype=np.float32),
            np.asarray(y, dtype=np.float32),
            self.grid,
            min_coverage=self.min_coverage,
        )
        if self.use_coverage_channel:
            arr = np.stack([intensity, mask], axis=0)
        else:
            arr = intensity[None, :]
        # 插值结果与覆盖掩码已经是 float32，直接共享本次预处理产生的数组。
        return torch.from_numpy(arr)

    def __call__(self, path: str | Path) -> torch.Tensor:
        x, y = read_spectrum_txt(path, min_points=self.min_points)
        return self.from_arrays(x, y)


class RamanAugmentation:
    """DINO-style multi-view augmentation for fixed-grid 1D spectra."""

    def __init__(
        self,
        global_crops: int = 2,
        local_crops: int = 4,
        local_crop_min: float = 0.22,
        local_crop_max: float = 0.55,
        noise_std: float = 0.03,
        scale_min: float = 0.75,
        scale_max: float = 1.35,
        baseline_std: float = 0.08,
        shift_max: int = 8,
        dropout_prob: float = 0.04,
    ) -> None:
        self.global_crops = global_crops
        self.local_crops = local_crops
        self.local_crop_min = local_crop_min
        self.local_crop_max = local_crop_max
        self.noise_std = noise_std
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.baseline_std = baseline_std
        self.shift_max = shift_max
        self.dropout_prob = dropout_prob

    def __call__(self, spectrum: torch.Tensor) -> list[torch.Tensor]:
        intensity = spectrum[0:1]
        include_coverage = spectrum.shape[0] > 1
        coverage = spectrum[1:2] if include_coverage else torch.ones_like(intensity)
        # 同一样本的各视图独立抽样，但共享原始有效波段与基线横轴。
        # nonzero 按波数下标升序返回，首尾就对应此前分别求 min、max 得到的边界。
        valid_bounds = None
        if self.local_crops > 0:
            valid = torch.nonzero(coverage.flatten() > 0.5, as_tuple=True)[0]
            if valid.numel() > 0:
                valid_bounds = (int(valid[0].item()), int(valid[-1].item()) + 1)
        axis = None
        if self.baseline_std > 0:
            axis = torch.linspace(-1.0, 1.0, intensity.shape[-1], dtype=intensity.dtype, device=intensity.device)

        views: list[torch.Tensor] = []
        for _ in range(self.global_crops):
            views.append(self._augment(intensity, coverage, include_coverage, axis, None, local=False))
        for _ in range(self.local_crops):
            views.append(self._augment(intensity, coverage, include_coverage, axis, valid_bounds, local=True))
        return views

    def _augment(
        self,
        intensity: torch.Tensor,
        coverage: torch.Tensor,
        include_coverage: bool,
        axis: torch.Tensor | None,
        valid_bounds: tuple[int, int] | None,
        local: bool,
    ) -> torch.Tensor:
        # 乘法和 roll 都产生新的张量；平移边界置零仅修改 roll 的结果。
        if local:
            length = intensity.shape[-1]
            frac = random.uniform(self.local_crop_min, self.local_crop_max)
            if valid_bounds is not None:
                valid_start, valid_end = valid_bounds
                valid_width = max(1, valid_end - valid_start)
                width = min(valid_width, max(8, int(valid_width * frac)))
                start = random.randint(valid_start, max(valid_start, valid_end - width))
            else:
                width = max(8, int(length * frac))
                start = random.randint(0, max(0, length - width))
            window = torch.zeros_like(intensity)
            window[..., start : start + width] = 1.0
            intensity = intensity * window
            coverage = coverage * window

        if self.shift_max > 0:
            shift = random.randint(-self.shift_max, self.shift_max)
            intensity = torch.roll(intensity, shifts=shift, dims=-1)
            coverage = torch.roll(coverage, shifts=shift, dims=-1)
            if shift > 0:
                intensity[..., :shift] = 0
                coverage[..., :shift] = 0
            elif shift < 0:
                intensity[..., shift:] = 0
                coverage[..., shift:] = 0

        scale = random.uniform(self.scale_min, self.scale_max)
        intensity = intensity * scale

        if axis is not None:
            coeff0 = torch.randn((), dtype=intensity.dtype, device=intensity.device) * self.baseline_std
            coeff1 = torch.randn((), dtype=intensity.dtype, device=intensity.device) * self.baseline_std
            baseline = coeff0 + coeff1 * axis
            intensity = intensity + baseline.view(1, -1) * coverage

        if self.noise_std > 0:
            intensity = intensity + torch.randn_like(intensity) * self.noise_std * coverage

        if self.dropout_prob > 0:
            drop = torch.rand_like(intensity) < self.dropout_prob
            intensity = intensity.masked_fill(drop, 0.0)
            coverage = coverage.masked_fill(drop, 0.0)

        if include_coverage:
            return torch.cat([intensity, coverage], dim=0)
        return intensity
#endregion


class SpectrumDataset(Dataset):
    def __init__(
        self,
        files: Sequence[str | Path],
        preprocessor: RamanPreprocessor,
        augmentation: RamanAugmentation | None = None,
        skip_bad_files: bool = True,
        max_retries: int | None = None,
    ) -> None:
        if not files:
            raise ValueError("SpectrumDataset requires at least one file")
        self.files = [Path(f) for f in files]
        self.preprocessor = preprocessor
        self.augmentation = augmentation
        self.skip_bad_files = skip_bad_files
        # Some source trees contain long runs of non-spectrum txt files.
        # When skipping bad files, allow the dataset to walk across the full
        # candidate list before declaring the neighborhood unusable.
        self.max_retries = max_retries if max_retries is not None else len(self.files)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        last_error: Exception | None = None
        for attempt in range(self.max_retries if self.skip_bad_files else 1):
            path = self.files[(index + attempt) % len(self.files)]
            try:
                spectrum = self.preprocessor(path)
                if self.augmentation is not None:
                    return {"views": self.augmentation(spectrum), "path": str(path)}
                return {"spectrum": spectrum, "path": str(path)}
            except Exception as exc:  # noqa: BLE001 - dataset must survive bad text files.
                last_error = exc
                if not self.skip_bad_files:
                    raise
        raise SpectrumFormatError(f"failed to read usable spectrum near index {index}: {last_error}")


#region 统一容器随机行读取
# ZIP 本地头长度固定为 30 字节，末尾两项分别给出文件名和扩展字段的字节长度。
# 两者可能与中央目录中的表示不同，因此应读取本地头以定位真正的 NPY 数据。
_ZIP_LOCAL_HEADER = struct.Struct("<4s22xHH")


def _read_training_array(archive, stream: BinaryIO, key: str) -> np.ndarray:
    """从打开的 NPZ 读取训练字段；大块定长数组映射到原文件，供各行按需访问。"""
    try:
        member = archive.zip.getinfo(f"{key}.npy")
    except KeyError:
        # NumPy 也接受未加 .npy 后缀的 ZIP 成员；较早的自制数据仍走标准加载器。
        return archive[key]
    if member.compress_type != zipfile.ZIP_STORED or member.flag_bits & 1 or member.file_size < 256 * 1024:
        return archive[key]

    stream.seek(member.header_offset)
    signature, name_size, extra_size = _ZIP_LOCAL_HEADER.unpack(stream.read(_ZIP_LOCAL_HEADER.size))
    if signature != b"PK\x03\x04":
        raise zipfile.BadZipFile("无效的 NPZ 本地文件头")
    member_name = stream.read(name_size)
    if member_name != f"{key}.npy".encode("ascii"):
        raise zipfile.BadZipFile("NPZ 本地文件名与中央目录不一致")
    stream.seek(extra_size, 1)
    member_start = stream.tell()
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version == (2, 0):
        shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        return archive[key]

    # object 类型交由 allow_pickle=False 的常规加载器拒绝。校验边界可避免损坏的
    # NPY 形状把映射延伸到归档里的其他成员。F 顺序容器与 C 顺序容器均保留原布局。
    if dtype.hasobject:
        return archive[key]
    data_offset = stream.tell()
    size = math.prod(shape) * dtype.itemsize
    if (
        any(dimension < 0 for dimension in shape)
        or data_offset + size != member_start + member.file_size
        or member.file_size != member.compress_size
    ):
        raise ValueError(f"NPZ 中 {key} 的形状与实际成员字节数不匹配")
    if size == 0:
        return archive[key]
    return np.memmap(
        stream, mode="r", dtype=dtype, shape=shape, offset=data_offset, order="F" if fortran_order else "C"
    )


class UnifiedSpectrumDataset(Dataset):
    def __init__(
        self,
        records: Sequence[UnifiedSpectrumRecord],
        preprocessor: RamanPreprocessor,
        augmentation: RamanAugmentation | None = None,
        cache_size: int = 2,
        max_spectra: int | None = None,
        skip_bad_spectra: bool = True,
        max_retries: int = 256,
    ) -> None:
        if not records:
            raise ValueError("UnifiedSpectrumDataset requires at least one record")
        self.records = list(records)
        self.preprocessor = preprocessor
        self.augmentation = augmentation
        counts = np.asarray([max(0, int(record.spectra_count)) for record in self.records], dtype=np.int64)
        if int(counts.sum()) <= 0:
            raise ValueError("UnifiedSpectrumDataset has no spectra")
        self.cumulative = np.cumsum(counts)
        self.total_spectra = int(self.cumulative[-1])
        if max_spectra is not None:
            self.total_spectra = min(self.total_spectra, int(max_spectra))
        self.cache_size = max(0, int(cache_size))
        self.skip_bad_spectra = skip_bad_spectra
        self.max_retries = max(1, int(max_retries))
        self._cache: OrderedDict[Path, dict[str, np.ndarray]] = OrderedDict()

    def __len__(self) -> int:
        return self.total_spectra

    def __getstate__(self):
        # Windows 的 DataLoader 通过 spawn 复制数据集。即使主进程已预读过样本，
        # 每个 worker 也只接收索引与配置，首次使用时自行建立本进程的只读映射。
        state = self.__dict__.copy()
        state["_cache"] = OrderedDict()
        return state

    def _load_npz(self, path: Path) -> dict[str, np.ndarray]:
        cached = self._cache.get(path)
        if cached is not None:
            self._cache.move_to_end(path)
            return cached

        # 训练只需要强度、共享波数轴和可选样本 ID。跳过用于数据溯源的其余元数据，
        # LRU 中保存小数组与只读映射；各 worker 的随机访问无需反复复制完整大矩阵。
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as payload:
            keys = ["wavenumbers", "spectra"]
            if "sample_ids" in payload.files:
                keys.append("sample_ids")
            loaded = {key: _read_training_array(payload, stream, key) for key in keys}
        if self.cache_size > 0:
            self._cache[path] = loaded
            self._cache.move_to_end(path)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return loaded

    def _resolve_index(self, index: int) -> tuple[UnifiedSpectrumRecord, int, int]:
        index = int(index) % self.total_spectra
        record_idx = bisect_right(self.cumulative, index)
        prev = int(self.cumulative[record_idx - 1]) if record_idx > 0 else 0
        return self.records[record_idx], index - prev, record_idx

    def __getitem__(self, index: int):
        last_error: Exception | None = None
        probe_index = int(index)
        attempts = self.max_retries if self.skip_bad_spectra else 1
        for attempt in range(attempts):
            record, row_idx, record_idx = self._resolve_index(probe_index)
            try:
                payload = self._load_npz(record.output_path)
                spectrum = self.preprocessor.from_arrays(payload["wavenumbers"], payload["spectra"][row_idx])
            except Exception as exc:  # noqa: BLE001 - training should skip bad spectra inside large containers.
                last_error = exc
                if not self.skip_bad_spectra:
                    raise
                if isinstance(exc, SpectrumFormatError) and "coverage too low" in str(exc):
                    probe_index = int(self.cumulative[record_idx])
                else:
                    probe_index += 1
                continue

            sample_ids = payload.get("sample_ids")
            sample_id = str(sample_ids[row_idx]) if sample_ids is not None and len(sample_ids) > row_idx else str(row_idx)
            path = f"{record.source_path}#{sample_id}"
            if self.augmentation is not None:
                return {"views": self.augmentation(spectrum), "path": path}
            return {"spectrum": spectrum, "path": path}

        raise SpectrumFormatError(f"failed to read usable unified spectrum near index {index}: {last_error}")
#endregion


def collate_ssl(batch: Sequence[dict]) -> dict:
    n_views = len(batch[0]["views"])
    views = [torch.stack([item["views"][i] for item in batch], dim=0) for i in range(n_views)]
    return {"views": views, "paths": [item["path"] for item in batch]}


def collate_plain(batch: Sequence[dict]) -> dict:
    spectra = torch.stack([item["spectrum"] for item in batch], dim=0)
    return {"spectra": spectra, "paths": [item["path"] for item in batch]}
