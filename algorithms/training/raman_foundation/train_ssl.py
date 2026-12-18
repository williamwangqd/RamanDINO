"""拉曼 DINO 预训练入口。

本模块装配统一 NPZ 或文本光谱数据、学生与教师模型及训练调度器。训练循环按
相同输入尺寸合并多个增强视图，执行混合精度反向传播与教师 EMA 更新，并记录
网页所用的指标、模型权重与可恢复的采样位置。
"""
from __future__ import annotations

import argparse
import copy
import inspect
import itertools
import json
import math
import random
import shutil
import signal
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Sampler

from .data import (
    RamanAugmentation,
    RamanPreprocessor,
    SpectrumDataset,
    UnifiedSpectrumDataset,
    collate_ssl,
    discover_spectrum_files,
    load_manifest,
    load_unified_index,
)
from .losses import DINOLoss1D
from .model import RamanModelConfig, build_raman_dino


DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 42,
    "output_dir": "runs/raman_ssl",
    "data": {
        "unified_root": None,
        "roots": [],
        "manifest": None,
        "include": ["*.txt"],
        "exclude": ["*merges.txt", "*vocab*", "*token*", "*logs*", "*log*", "*Qwen*"],
        "limit_files": None,
        "limit_spectra": None,
        "unified_cache_size": 2,
        "grid_min": 300.0,
        "grid_max": 4250.0,
        "length": 2048,
        "min_points": 64,
        "min_coverage": 0.05,
        "use_coverage_channel": True,
        "num_workers": 0,
        "prefetch_factor": 2,
        "persistent_workers": True,
    },
    "augment": {
        "global_crops": 2,
        "local_crops": 4,
        "local_crop_min": 0.22,
        "local_crop_max": 0.55,
        "noise_std": 0.03,
        "scale_min": 0.75,
        "scale_max": 1.35,
        "baseline_std": 0.08,
        "shift_max": 8,
        "dropout_prob": 0.04,
    },
    "model": {
        "patch_size": 16,
        "embed_dim": 448,
        "depth": 12,
        "num_heads": 7,
        "mlp_ratio": 4.0,
        "dropout": 0.0,
        "drop_path_rate": 0.1,
        # 新训练保留更强的初始注意力残差，让 CLS 在首批次就吸收不同谱的峰形差异。
        # 断点恢复时各层实际的 LayerScale 参数会被 checkpoint 中的已学习值完整覆盖。
        "layer_scale_init": 0.01,
        "num_register_tokens": 4,
        "pos_embed_type": "rope",
        "rope_base": 100.0,
        "ffn_layer": "mlp",
        "qkv_bias": True,
        "proj_bias": True,
        "ffn_bias": True,
        "out_dim": 16384,
        "head_hidden_dim": 2048,
        "head_bottleneck_dim": 512,
        "head_layers": 3,
        # 拉曼数据上 prototype 太多会让 DINO softmax 贴近均匀分布；缩放 logits 可以让
        # teacher/student 目标更早出现差异，避免 loss 长时间停在 ln(prototype 数)。
        "head_logit_scale": 5.0,
    },
    "train": {
        "epochs": 100,
        "max_steps": None,
        "batch_size": 64,
        "lr": 0.0005,
        "min_lr": 1e-6,
        "weight_decay": 0.04,
        "weight_decay_end": 0.2,
        "warmup_steps": 1000,
        "teacher_temp": 0.07,
        "teacher_temp_warmup": 0.04,
        "teacher_temp_warmup_steps": 1000,
        "student_temp": 0.1,
        "center_momentum": 0.99,
        "teacher_momentum": 0.99,
        "teacher_momentum_end": 0.9995,
        "grad_clip": 3.0,
        "grad_accum_steps": 1,
        "amp": True,
        "tf32": True,
        "fused_optimizer": True,
        "compile": False,
        # 每次最多合并两个等长视图，兼顾 GPU 调度开销与临时显存；设为 1 可逐视图执行。
        "views_per_forward": 2,
        "save_every_steps": 1000,
        "log_every_steps": 20,
        "resume": None,
    },
}


def compute_steps_per_epoch(dataset_size: int, batch_size: int, drop_last: bool = True) -> int:
    """按当前 DataLoader 规则计算每个 epoch 的 batch 数。"""

    dataset_size = max(0, int(dataset_size))
    batch_size = max(1, int(batch_size))
    if drop_last:
        return dataset_size // batch_size
    return (dataset_size + batch_size - 1) // batch_size


class ResumableEpochSampler(Sampler[int]):
    """为每个 epoch 生成可复现且支持中间偏移的随机采样顺序。"""

    def __init__(self, dataset_size: int, base_seed: int) -> None:
        self.dataset_size = int(dataset_size)
        self.base_seed = int(base_seed)
        self.epoch = 0
        self.start_index = 0

    def set_epoch(self, epoch: int, start_index: int = 0) -> None:
        # 这里把 epoch 和起始样本偏移单独暴露出来，目的是让恢复训练时可以继续使用
        # “与原训练完全一致的本 epoch 随机顺序”，并直接跳到尚未处理的那一段样本。
        self.epoch = max(0, int(epoch))
        self.start_index = max(0, min(int(start_index), self.dataset_size))

    def __iter__(self):
        if self.dataset_size <= 0 or self.start_index >= self.dataset_size:
            return
        generator = torch.Generator()
        # 这里显式把随机顺序绑定到“基础种子 + epoch”，这样同一个 epoch 无论训练重启多少次，
        # 只要 batch_size 和数据集长度不变，样本遍历顺序都会保持一致。
        generator.manual_seed(self.base_seed + self.epoch)
        # randperm 保留旧版的样本排列；从断点起分段转为 Python 整数，避免同时持有
        # 千万级整数对象与它们的列表切片，也不会为断点之前的索引分配 Python 对象。
        indices = torch.randperm(self.dataset_size, generator=generator)
        chunk_size = 16_384
        for start in range(self.start_index, self.dataset_size, chunk_size):
            yield from indices[start : start + chunk_size].tolist()

    def __len__(self) -> int:
        return max(0, self.dataset_size - self.start_index)


def capture_rng_state() -> dict[str, Any]:
    """保存 Python / NumPy / Torch 的随机状态，尽量让恢复训练更接近中断前的轨迹。"""

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.random.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """恢复随机状态；旧 checkpoint 没有这些字段时允许静默跳过。"""

    if not state:
        return
    python_state = state.get("python")
    numpy_state = state.get("numpy")
    torch_state = state.get("torch")
    cuda_state = state.get("cuda")
    if python_state is not None:
        random.setstate(python_state)
    if numpy_state is not None:
        np.random.set_state(tuple(numpy_state))
    if torch_state is not None:
        if not isinstance(torch_state, torch.Tensor):
            torch_state = torch.tensor(torch_state, dtype=torch.uint8)
        torch.random.set_rng_state(torch_state.detach().to(device="cpu", dtype=torch.uint8))
    if cuda_state is not None and torch.cuda.is_available():
        normalized_cuda_states = []
        for item in cuda_state:
            if not isinstance(item, torch.Tensor):
                item = torch.tensor(item, dtype=torch.uint8)
            normalized_cuda_states.append(item.detach().to(device="cpu", dtype=torch.uint8))
        torch.cuda.set_rng_state_all(normalized_cuda_states)


def make_resume_state(
    completed_steps: int,
    steps_per_epoch: int,
    batch_size: int,
    dataset_size: int,
) -> dict[str, int]:
    """把“已经完成了多少 step”转换成恢复训练所需的 epoch/batch 位置。"""

    completed_steps = max(0, int(completed_steps))
    steps_per_epoch = max(1, int(steps_per_epoch))
    return {
        "completed_steps": completed_steps,
        "next_epoch": completed_steps // steps_per_epoch,
        "next_batch_in_epoch": completed_steps % steps_per_epoch,
        "steps_per_epoch": int(steps_per_epoch),
        "batch_size": int(batch_size),
        "dataset_size": int(dataset_size),
    }


def signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except Exception:
        return str(signum)


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str | None) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if path:
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        deep_update(cfg, loaded)
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DINO-style Raman spectrum foundation model.")
    parser.add_argument("--config", default=None, help="YAML config path.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--data-root", action="append", default=None, help="Override/add data root. Can be repeated.")
    parser.add_argument("--manifest", default=None, help="Override data manifest.")
    # 网页可显式指定用户选中的统一数据集，覆盖 YAML 中的默认位置。
    parser.add_argument("--unified-root", default=None, help="Override the unified spectrum dataset directory.")
    parser.add_argument("--limit-files", type=int, default=None, help="Use only the first N candidate files.")
    parser.add_argument("--limit-spectra", type=int, default=None, help="Use only the first N unified spectra.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.data_root is not None:
        cfg["data"]["roots"] = args.data_root
    if args.manifest is not None:
        cfg["data"]["manifest"] = args.manifest
    if args.unified_root is not None:
        cfg["data"]["unified_root"] = args.unified_root
    if args.limit_files is not None:
        cfg["data"]["limit_files"] = args.limit_files
    if args.limit_spectra is not None:
        cfg["data"]["limit_spectra"] = args.limit_spectra
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.max_steps is not None:
        cfg["train"]["max_steps"] = args.max_steps
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.resume is not None:
        cfg["train"]["resume"] = args.resume
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_torch_runtime(train_cfg: dict[str, Any]) -> dict[str, Any]:
    tf32_enabled = bool(train_cfg.get("tf32", True)) and torch.cuda.is_available()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = tf32_enabled
        torch.backends.cudnn.allow_tf32 = tf32_enabled
        torch.backends.cudnn.benchmark = True
    if tf32_enabled:
        torch.set_float32_matmul_precision("high")
    return {
        "tf32": tf32_enabled,
        "cudnn_benchmark": bool(torch.cuda.is_available()),
        "scaled_dot_product_attention": hasattr(torch.nn.functional, "scaled_dot_product_attention"),
        "compile": bool(train_cfg.get("compile", False)),
        "fused_optimizer": bool(train_cfg.get("fused_optimizer", True)),
    }


def build_file_list(cfg: dict[str, Any]) -> list[Path]:
    data_cfg = cfg["data"]
    if data_cfg.get("manifest"):
        files = load_manifest(data_cfg["manifest"])
    else:
        roots = data_cfg.get("roots") or []
        if not roots:
            raise ValueError("Set data.roots or data.manifest before training")
        files = discover_spectrum_files(
            roots,
            include=data_cfg.get("include") or ["*.txt"],
            exclude=data_cfg.get("exclude") or [],
            limit=data_cfg.get("limit_files"),
        )
    if data_cfg.get("limit_files") is not None:
        files = files[: int(data_cfg["limit_files"])]
    if not files:
        raise ValueError("No candidate spectrum files found")
    return files


def build_training_dataset(
    cfg: dict[str, Any],
    preprocessor: RamanPreprocessor,
    augmentation: RamanAugmentation,
) -> tuple[torch.utils.data.Dataset, dict[str, Any]]:
    data_cfg = cfg["data"]
    if data_cfg.get("unified_root"):
        records = load_unified_index(
            data_cfg["unified_root"],
            limit_containers=data_cfg.get("limit_files"),
        )
        dataset = UnifiedSpectrumDataset(
            records,
            preprocessor=preprocessor,
            augmentation=augmentation,
            cache_size=int(data_cfg.get("unified_cache_size", 2)),
            max_spectra=data_cfg.get("limit_spectra"),
        )
        return dataset, {
            "source": "unified_npz",
            "containers": len(records),
            "spectra": len(dataset),
            "unified_root": str(data_cfg["unified_root"]),
        }

    files = build_file_list(cfg)
    dataset = SpectrumDataset(files, preprocessor=preprocessor, augmentation=augmentation)
    return dataset, {
        "source": "txt",
        "candidate_files": len(files),
        "spectra": len(dataset),
    }


#region 检查点写入与恢复
@contextmanager
def atomic_checkpoint_path(destination: Path) -> Iterator[Path]:
    """先在目标目录写完整个临时文件，再一次替换已有检查点。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Windows 加锁的临时文件不能由 torch.save 或 copyfile 再次打开，须先关闭句柄。
    with tempfile.NamedTemporaryFile(dir=destination.parent, prefix="checkpoint-", suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def save_checkpoint(
    path: Path,
    cfg: dict[str, Any],
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    loss_fn: DINOLoss1D,
    completed_steps: int,
    steps_per_epoch: int,
    batch_size: int,
    dataset_size: int,
    interrupted: bool = False,
    pending_microbatches: int = 0,
) -> None:
    resume_state = make_resume_state(
        completed_steps=completed_steps,
        steps_per_epoch=steps_per_epoch,
        batch_size=batch_size,
        dataset_size=dataset_size,
    )
    state = {
        "config": cfg,
        "student": student.state_dict(),
        "teacher": teacher.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "loss": loss_fn.state_dict(),
        # 这里把旧字段保留下来，目的是兼容项目里已有的读取逻辑与历史 checkpoint。
        # 新逻辑实际以 resume 字段中的 next_epoch / next_batch_in_epoch 为准。
        "epoch": resume_state["next_epoch"],
        "step": resume_state["completed_steps"],
        "resume": resume_state,
        "rng_state": capture_rng_state(),
        "interrupted": bool(interrupted),
    }
    if pending_microbatches:
        # 只有周期快照或中断恰好落在累计窗口内才需要这些数据。保存 AMP 缩放后的原始
        # 梯度与缩放倍率，续训时仍能把同一窗口内的每条光谱计入一次参数更新。
        state["accumulation"] = {
            "microbatches": pending_microbatches,
            "scale": scaler.get_scale(),
            "gradients": {name: p.grad.detach() for name, p in student.named_parameters() if p.grad is not None},
        }
    with atomic_checkpoint_path(path) as temporary:
        torch.save(state, temporary)


def load_checkpoint(
    path: str | Path,
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    loss_fn: DINOLoss1D,
    device: torch.device,
    current_data_cfg: dict[str, Any] | None = None,
    current_accum_steps: int | None = None,
) -> dict[str, Any]:
    # 先将检查点映射到 CPU，load_state_dict 会按目标参数设备复制模型与优化器状态。
    # 若直接加载到 GPU，恢复期间还会额外驻留完整 student、teacher 和 AdamW 副本。
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    # 即使条数相同，不同语料的同一采样偏移也不代表同一条光谱。仅对明确记录了
    # 数据源的检查点校验；较早格式仍可使用训练循环中的样本数与 batch 大小检查。
    saved_data = (ckpt.get("config") or {}).get("data") or {}
    if current_data_cfg is not None and "unified_root" in saved_data:
        saved_root = saved_data["unified_root"]
        current_root = current_data_cfg.get("unified_root")
        saved_path = Path(saved_root).resolve() if saved_root else None
        current_path = Path(current_root).resolve() if current_root else None
        # 同名数据库整体迁移后，旧目录可能已不可达，继续使用原有长度和步数校验。
        relocated = (
            saved_path is not None and current_path is not None
            and saved_path.name.casefold() == current_path.name.casefold() and not saved_path.exists()
        )
        if saved_path != current_path and not relocated:
            raise ValueError(f"恢复训练的数据源与检查点不一致：checkpoint={saved_path} current={current_path}")
    student.load_state_dict(ckpt["student"])
    teacher.load_state_dict(ckpt.get("teacher", ckpt["student"]))
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    # 关闭 AMP 的历史检查点中该字段为空；在支持 AMP 的设备上恢复时使用新缩放器。
    if ckpt.get("scaler"):
        scaler.load_state_dict(ckpt["scaler"])
    if "loss" in ckpt:
        loss_fn.load_state_dict(ckpt["loss"])
    accumulation = ckpt.get("accumulation") or {}
    pending = int(accumulation.get("microbatches", 0))
    if pending:
        saved_steps = int(ckpt["config"]["train"]["grad_accum_steps"])
        if current_accum_steps is not None and current_accum_steps != saved_steps:
            raise ValueError("恢复未完成的梯度累计窗口时 grad_accum_steps 必须与检查点一致")
        # 当恢复设备的 AMP 模式发生变化时，将梯度转换为当前 GradScaler 使用的倍率。
        ratio = scaler.get_scale() / float(accumulation["scale"])
        for name, grad in accumulation["gradients"].items():
            param = student.get_parameter(name)
            param.grad = grad.to(param)
            if ratio != 1.0:
                param.grad.mul_(ratio)
    restore_rng_state(ckpt.get("rng_state"))

    resume_state = ckpt.get("resume")
    if resume_state:
        return {
            "has_precise_resume": True,
            "pending_microbatches": pending,
            "completed_steps": int(resume_state.get("completed_steps", ckpt.get("step", 0))),
            "next_epoch": int(resume_state.get("next_epoch", ckpt.get("epoch", 0))),
            "next_batch_in_epoch": int(resume_state.get("next_batch_in_epoch", 0)),
            "steps_per_epoch": int(resume_state.get("steps_per_epoch", 0)),
            "batch_size": int(resume_state.get("batch_size", 0)),
            "dataset_size": int(resume_state.get("dataset_size", 0)),
            "interrupted": bool(ckpt.get("interrupted", False)),
        }

    # 兼容旧版 checkpoint：它只有 epoch / step，没有精确的 batch 偏移信息。
    # 这里先把原始字段返回给上层，由上层结合当前 DataLoader 再推断恢复位置，并给出提示。
    return {
        "has_precise_resume": False,
        "completed_steps": int(ckpt.get("step", 0)),
        "next_epoch": int(ckpt.get("epoch", 0)),
        "next_batch_in_epoch": 0,
        "steps_per_epoch": 0,
        "batch_size": int((ckpt.get("config") or {}).get("train", {}).get("batch_size", 0)),
        "dataset_size": 0,
        "interrupted": bool(ckpt.get("interrupted", False)),
    }
#endregion


#region 多视图前向与教师更新
def forward_views(
    model: torch.nn.Module,
    views: list[torch.Tensor],
    views_per_forward: int,
) -> list[torch.Tensor]:
    """按原顺序对等形视图合批前向，再按各自样本数拆回 DINO 所需的视图列表。"""
    outputs: list[torch.Tensor] = []
    # 只合并相邻且形状相容的视图。即使局部光谱比全局光谱短，也无需补零或重排，
    # 因而同一视图在教师和学生输出中仍使用相同的编号。
    for _, group in itertools.groupby(views, key=lambda view: view.shape[1:]):
        equal_shape_views = list(group)
        for start in range(0, len(equal_shape_views), views_per_forward):
            chunk = equal_shape_views[start : start + views_per_forward]
            if len(chunk) == 1:
                outputs.append(model(chunk[0]))
            else:
                logits = model(torch.cat(chunk, dim=0))
                outputs.extend(logits.split([view.shape[0] for view in chunk], dim=0))
    return outputs


@torch.no_grad()
def update_teacher(
    student: torch.nn.Module,
    teacher: torch.nn.Module,
    momentum: float,
    found_inf: torch.Tensor | None = None,
) -> None:
    # 模型同构且位于同一设备。两次批量张量运算沿用原 EMA 的乘加顺序，
    # 避免逐个参数向 GPU 提交两个小内核，也无需通过 .data 修改参数。
    teacher_params = list(teacher.parameters())
    student_params = list(student.parameters())
    if found_inf is not None:
        # fused AdamW 在 GPU 上判断梯度溢出，即便跳过更新也会调用 step。使用同一
        # 设备标志控制插值权重：溢出时为零，否则执行 EMA，无需每步同步到主机。
        weight = (found_inf == 0).to(teacher_params[0].dtype) * (1.0 - momentum)
        if hasattr(torch, "_foreach_lerp_"):
            torch._foreach_lerp_(teacher_params, student_params, [weight] * len(teacher_params))
        else:
            # 较早的 PyTorch 仍可通过公开的单张量接口在设备端进行等价插值。
            for target, source in zip(teacher_params, student_params):
                target.lerp_(source, weight)
        return
    torch._foreach_mul_(teacher_params, momentum)
    torch._foreach_add_(teacher_params, student_params, alpha=1.0 - momentum)
#endregion


def cosine_schedule_value(
    start: float,
    end: float,
    total_steps: int,
    step: int,
    warmup_steps: int = 0,
    warmup_start: float | None = None,
) -> float:
    """Return one schedule value without materializing all training steps."""

    if total_steps <= 0:
        return float(end)
    step = min(max(0, int(step)), int(total_steps) - 1)
    warmup_start = start if warmup_start is None else warmup_start
    if warmup_steps > 0 and step < warmup_steps:
        alpha = step / max(1, warmup_steps)
        return float(warmup_start + alpha * (start - warmup_start))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress)))


class TrainingSchedules:
    def __init__(self, cfg: dict[str, Any], total_steps: int) -> None:
        self.train_cfg = cfg["train"]
        self.total_steps = int(total_steps)

    def values(self, step: int) -> dict[str, float]:
        train_cfg = self.train_cfg
        total_steps = self.total_steps
        return {
            "lr": cosine_schedule_value(
                float(train_cfg["lr"]),
                float(train_cfg["min_lr"]),
                total_steps,
                step,
                warmup_steps=int(train_cfg["warmup_steps"]),
                warmup_start=0.0,
            ),
            "wd": cosine_schedule_value(
                float(train_cfg["weight_decay"]),
                float(train_cfg["weight_decay_end"]),
                total_steps,
                step,
            ),
            "teacher_temp": cosine_schedule_value(
                float(train_cfg["teacher_temp"]),
                float(train_cfg["teacher_temp"]),
                total_steps,
                step,
                warmup_steps=int(train_cfg["teacher_temp_warmup_steps"]),
                warmup_start=float(train_cfg["teacher_temp_warmup"]),
            ),
            "teacher_momentum": cosine_schedule_value(
                float(train_cfg["teacher_momentum"]),
                float(train_cfg["teacher_momentum_end"]),
                total_steps,
                step,
            ),
        }


def make_schedules(cfg: dict[str, Any], total_steps: int) -> TrainingSchedules:
    return TrainingSchedules(cfg, total_steps)


def main() -> None:
    args = parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args)
    runtime_info = configure_torch_runtime(cfg["train"])
    set_seed(int(cfg["seed"]))

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_log.jsonl"
    if not cfg["train"].get("resume") and log_path.exists():
        log_path.unlink()

    def emit_log(record: dict[str, Any]) -> None:
        print(json.dumps(record, ensure_ascii=False), flush=True)
        with open(log_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    emit_log({"event": "runtime", "runtime": runtime_info})

    data_cfg = cfg["data"]
    preprocessor = RamanPreprocessor(
        grid_min=data_cfg["grid_min"],
        grid_max=data_cfg["grid_max"],
        length=data_cfg["length"],
        min_points=data_cfg["min_points"],
        min_coverage=data_cfg["min_coverage"],
        use_coverage_channel=data_cfg["use_coverage_channel"],
    )
    augmentation = RamanAugmentation(**cfg["augment"])
    emit_log({"event": "stage", "stage": "dataset", "message": "加载统一数据索引"})
    dataset, dataset_info = build_training_dataset(cfg, preprocessor, augmentation)
    emit_log({"event": "dataset", "dataset": dataset_info})
    emit_log({"event": "stage", "stage": "dataloader", "message": "创建支持断点恢复的 DataLoader"})
    batch_size = int(cfg["train"]["batch_size"])
    num_workers = int(data_cfg["num_workers"])
    steps_per_epoch = compute_steps_per_epoch(len(dataset), batch_size, drop_last=True)
    if steps_per_epoch <= 0:
        raise ValueError("The DataLoader is empty. Lower batch_size or provide more valid spectra.")
    sampler = ResumableEpochSampler(len(dataset), int(cfg["seed"]))
    loader_kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "sampler": sampler,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "drop_last": True,
        "collate_fn": collate_ssl,
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(data_cfg.get("persistent_workers", True))
        loader_kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 2))
    loader = DataLoader(dataset, **loader_kwargs)

    model_cfg = {
        **cfg["model"],
        "length": data_cfg["length"],
        "in_chans": preprocessor.in_chans,
    }
    emit_log(
        {
            "event": "stage",
            "stage": "build_student",
            "message": f"构建 student 模型 embed_dim={model_cfg['embed_dim']} depth={model_cfg['depth']}",
        }
    )
    student = build_raman_dino(RamanModelConfig(**model_cfg))
    emit_log({"event": "stage", "stage": "build_teacher", "message": "构建 teacher 模型并复制 student 权重"})
    teacher = build_raman_dino(RamanModelConfig(**model_cfg))
    teacher.load_state_dict(student.state_dict())
    for param in teacher.parameters():
        param.requires_grad_(False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emit_log({"event": "stage", "stage": "move_to_device", "message": f"移动 student/teacher 到 {device}"})
    student.to(device)
    teacher.to(device)

    if bool(cfg["train"].get("compile", False)) and hasattr(torch, "compile"):
        emit_log({"event": "stage", "stage": "compile", "message": "尝试 torch.compile 加速 student/teacher"})
        try:
            student = torch.compile(student)
            teacher = torch.compile(teacher)
        except Exception as exc:  # noqa: BLE001 - torch.compile can be unavailable on some Windows/CUDA stacks.
            emit_log({"event": "warning", "message": f"torch.compile 不可用，已回退 eager：{exc}"})

    emit_log({"event": "stage", "stage": "optimizer", "message": "初始化 AdamW optimizer 与 DINO loss"})
    optimizer_kwargs: dict[str, Any] = {
        "lr": float(cfg["train"]["lr"]),
        "weight_decay": float(cfg["train"]["weight_decay"]),
        "betas": (0.9, 0.95),
    }
    if bool(cfg["train"].get("fused_optimizer", True)) and device.type == "cuda":
        optimizer_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(student.parameters(), **optimizer_kwargs)
    except (TypeError, RuntimeError):
        optimizer_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(student.parameters(), **optimizer_kwargs)
    loss_fn = DINOLoss1D(
        out_dim=int(cfg["model"]["out_dim"]),
        student_temp=float(cfg["train"]["student_temp"]),
        center_momentum=float(cfg["train"]["center_momentum"]),
    ).to(device)

    amp_enabled = bool(cfg["train"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    accum_steps = max(1, int(cfg["train"]["grad_accum_steps"]))

    start_epoch = 0
    resume_batch_in_epoch = 0
    global_step = 0
    resume_info: dict[str, Any] | None = None
    if cfg["train"].get("resume"):
        resume_info = load_checkpoint(
            cfg["train"]["resume"], student, teacher, optimizer, scaler, loss_fn, device,
            current_data_cfg=data_cfg,
            current_accum_steps=accum_steps,
        )
        saved_batch_size = int(resume_info.get("batch_size") or batch_size)
        if saved_batch_size != batch_size:
            raise ValueError(
                f"恢复训练要求 batch_size 与 checkpoint 一致：checkpoint={saved_batch_size} current={batch_size}"
            )
        global_step = int(resume_info.get("completed_steps", 0))
        if resume_info.get("has_precise_resume"):
            saved_steps_per_epoch = int(resume_info.get("steps_per_epoch") or steps_per_epoch)
            saved_dataset_size = int(resume_info.get("dataset_size") or len(dataset))
            if saved_steps_per_epoch != steps_per_epoch:
                raise ValueError(
                    "checkpoint 与当前数据加载配置不一致："
                    f"checkpoint steps_per_epoch={saved_steps_per_epoch}, current={steps_per_epoch}"
                )
            if saved_dataset_size != len(dataset):
                raise ValueError(
                    "checkpoint 与当前数据集长度不一致："
                    f"checkpoint dataset_size={saved_dataset_size}, current={len(dataset)}"
                )
            start_epoch = int(resume_info.get("next_epoch", 0))
            resume_batch_in_epoch = int(resume_info.get("next_batch_in_epoch", 0))
        else:
            # 旧版 checkpoint 没有保存“当前 epoch 已经跑到第几个 batch”，这里退化为按当前
            # steps_per_epoch 推断位置；通常能继续训练，但最坏情况下可能会重复 1 个 batch。
            start_epoch = global_step // steps_per_epoch
            resume_batch_in_epoch = global_step % steps_per_epoch
            emit_log(
                {
                    "event": "warning",
                    "message": "当前 checkpoint 来自旧版恢复格式，已按兼容模式推断 epoch/batch 偏移，可能会重复最多 1 个 batch。",
                }
            )
        emit_log(
            {
                "event": "resume",
                "checkpoint": str(cfg["train"]["resume"]),
                "step": int(global_step),
                "start_epoch": int(start_epoch),
                "resume_batch_in_epoch": int(resume_batch_in_epoch),
                "precise": bool(resume_info.get("has_precise_resume")),
            }
        )
        print(
            f"resumed epoch={start_epoch} batch={resume_batch_in_epoch} "
            f"step={global_step} checkpoint={cfg['train']['resume']}"
        )

    max_steps = cfg["train"].get("max_steps")
    # max_steps 是本次训练的总步数上限，还要受实际可遍历 epoch 数量约束，
    # 从而使余弦调度和网页显示的总进度都对齐到实际最后一步。
    epoch_steps = int(cfg["train"]["epochs"]) * steps_per_epoch
    total_steps = min(int(max_steps), epoch_steps) if max_steps else epoch_steps
    emit_log({"event": "stage", "stage": "schedule", "message": "启用按 step 即时计算的训练 schedule"})
    schedules = make_schedules(cfg, total_steps)
    # 老格式未保存中间梯度，从空窗口开始；新格式则继续已保存的部分窗口。
    pending_microbatches = int((resume_info or {}).get("pending_microbatches", 0))
    views_per_forward = int(cfg["train"]["views_per_forward"])
    if views_per_forward < 1:
        raise ValueError("train.views_per_forward 必须是正整数")
    # 恢复参数与数据源检查通过之后才写配置，以免一次误选语料的恢复请求覆盖原记录。
    (output_dir / "config.resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    interrupt_state = {
        "requested": False,
        "signal": None,
        "reason": "",
    }

    def request_interrupt(signum: int, _frame: Any) -> None:
        # 这里不在信号处理器里直接保存 checkpoint，是因为很多张量操作/文件写入在异步信号中并不安全。
        # 更稳妥的做法是只记录“收到中断请求”，然后在当前 batch 结束后的主训练循环里统一落盘。
        interrupt_state["requested"] = True
        interrupt_state["signal"] = signal_name(signum)
        interrupt_state["reason"] = f"收到停止信号 {interrupt_state['signal']}"

    for signum in (signal.SIGINT, getattr(signal, "SIGTERM", None), getattr(signal, "SIGBREAK", None)):
        if signum is None:
            continue
        try:
            signal.signal(signum, request_interrupt)
        except Exception:
            continue

    emit_log(
        {
            "event": "training_plan",
            "epochs": int(cfg["train"]["epochs"]),
            "start_epoch": int(start_epoch),
            "resume_batch_in_epoch": int(resume_batch_in_epoch),
            "batch_size": int(batch_size),
            "grad_accum_steps": int(accum_steps),
            "views_per_forward": views_per_forward,
            "steps_per_epoch": int(steps_per_epoch),
            "total_steps": int(total_steps),
            "max_steps": int(max_steps) if max_steps else None,
            "dataset": dataset_info,
        }
    )

    student.train()
    teacher.eval()
    # 非 fused 的 GradScaler 仅在梯度有限时调用 optimizer.step。采用公共 step 后钩子
    # 后，在 CPU、普通 CUDA 及 fused AdamW 三条路径上都能与学生实际更新保持一致。
    teacher_momentum = float(cfg["train"]["teacher_momentum"])

    def after_student_step(optimizer: torch.optim.Optimizer, _args: tuple, _kwargs: dict) -> None:
        update_teacher(student, teacher, teacher_momentum, found_inf=getattr(optimizer, "found_inf", None))

    # 旧版 fused AdamW 接收整个 grad_scaler 对象，未提供 found_inf 张量；这条兼容
    # 路径改用公开的缩放倍率检测跳步，只在旧环境承担读取倍率的主机同步成本。
    legacy_step = (
        not hasattr(optimizer, "register_step_post_hook")
        or "grad_scaler" in inspect.signature(optimizer.step).parameters
    )
    if not legacy_step:
        optimizer.register_step_post_hook(after_student_step)
    if not pending_microbatches:
        optimizer.zero_grad(set_to_none=True)
    start_time = time.time()
    # 记录相邻日志之间真正处理的原始光谱数量，从断点恢复时使用已有步数作为起点。
    last_metric_time = time.perf_counter()
    last_metric_step = global_step
    latest_checkpoint_path = output_dir / "checkpoint_latest.pt"

    def write_checkpoint(tag: str, interrupted: bool = False, named_snapshot: bool = False) -> None:
        save_checkpoint(
            latest_checkpoint_path,
            cfg,
            student,
            teacher,
            optimizer,
            scaler,
            loss_fn,
            completed_steps=global_step,
            steps_per_epoch=steps_per_epoch,
            batch_size=batch_size,
            dataset_size=len(dataset),
            interrupted=interrupted,
            pending_microbatches=pending_microbatches,
        )
        # 周期快照与 latest 是同一时刻的独立副本。先提交 latest，再复制已经编码的
        # 文件，可省去第二次 GPU 权重回传和序列化；快照写入失败时 latest 仍可恢复。
        if named_snapshot:
            snapshot = output_dir / f"checkpoint_{global_step:08d}.pt"
            with atomic_checkpoint_path(snapshot) as temporary:
                shutil.copyfile(latest_checkpoint_path, temporary)
        emit_log(
            {
                "event": "checkpoint",
                "tag": tag,
                "step": int(global_step),
                "checkpoint": str(latest_checkpoint_path),
                "next_epoch": int(global_step // steps_per_epoch) if steps_per_epoch > 0 else 0,
                "next_batch_in_epoch": int(global_step % steps_per_epoch) if steps_per_epoch > 0 else 0,
                "interrupted": bool(interrupted),
                "elapsed_sec": float(time.time() - start_time),
            }
        )

    if global_step >= total_steps:
        emit_log(
            {
                "event": "warning",
                "message": "checkpoint 已达到当前 total_steps，当前配置下无需继续训练，将直接写出最新 checkpoint 并退出。",
            }
        )

    try:
        for epoch in range(start_epoch, int(cfg["train"]["epochs"])):
            if interrupt_state["requested"] or global_step >= total_steps:
                break

            epoch_start_batch = resume_batch_in_epoch if epoch == start_epoch else 0
            # 这里按“batch 偏移 * batch_size”直接跳过已经处理过的样本，避免恢复训练后还要
            # 把同一 epoch 前半段的 batch 再重新读取一遍，从而把等待时间压到最小。
            sampler.set_epoch(epoch, start_index=epoch_start_batch * batch_size)

            for batch_offset, batch in enumerate(loader, start=epoch_start_batch):
                if interrupt_state["requested"] or global_step >= total_steps:
                    break

                log_this_step = global_step == 0 or (global_step + 1) % int(cfg["train"]["log_every_steps"]) == 0
                # loss 前向结束时会更新滑动中心。仅在日志步保留旧值，诊断使用本步真正的教师分布。
                diagnostic_center = loss_fn.center.clone() if log_this_step else None
                sched_idx = min(global_step, total_steps - 1)
                schedule_values = schedules.values(sched_idx)
                lr = schedule_values["lr"]
                wd = schedule_values["wd"]
                for group in optimizer.param_groups:
                    group["lr"] = lr
                    group["weight_decay"] = wd

                views = [view.to(device, non_blocking=True) for view in batch["views"]]
                teacher_views = views[: int(cfg["augment"]["global_crops"])]

                with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    teacher_logits = forward_views(teacher, teacher_views, views_per_forward)

                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    student_logits = forward_views(student, views, views_per_forward)
                    loss = loss_fn(
                        student_logits,
                        teacher_logits,
                        teacher_temp=schedule_values["teacher_temp"],
                    )
                    loss_to_backward = loss / accum_steps

                scaler.scale(loss_to_backward).backward()
                pending_microbatches += 1
                if pending_microbatches == accum_steps or global_step + 1 == total_steps:
                    # 训练上限可能落在窗口中间。前面每个 loss 都除以标准窗口大小，
                    # 收尾时按实际批次数校正梯度，确保最后几批也参与优化与教师更新。
                    if pending_microbatches < accum_steps:
                        grads = [p.grad for p in student.parameters() if p.grad is not None]
                        torch._foreach_mul_(grads, accum_steps / pending_microbatches)
                    if cfg["train"]["grad_clip"] is not None:
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(student.parameters(), float(cfg["train"]["grad_clip"]))
                    teacher_momentum = schedule_values["teacher_momentum"]
                    previous_scale = scaler.get_scale() if legacy_step else None
                    scaler.step(optimizer)
                    scaler.update()
                    if previous_scale is not None and scaler.get_scale() >= previous_scale:
                        update_teacher(student, teacher, teacher_momentum)
                    optimizer.zero_grad(set_to_none=True)
                    pending_microbatches = 0

                global_step += 1
                completed_steps = global_step
                epoch_step = batch_offset + 1

                if log_this_step:
                    with torch.no_grad():
                        # 诊断 DINO 是否“均匀塌缩”：如果 teacher/student 熵长期接近 100%，
                        # 且 loss 靠近 ln(prototype 数)，说明 prototype 输出缺少有效区分度。
                        out_dim = int(cfg["model"]["out_dim"])
                        entropy_norm = math.log(max(2, out_dim))
                        teacher_prob = loss_fn.teacher_probs(
                            teacher_logits[0].detach(),
                            schedule_values["teacher_temp"],
                            center=diagnostic_center,
                        )
                        student_prob = torch.softmax(
                            student_logits[0].detach().float() / float(cfg["train"]["student_temp"]),
                            dim=-1,
                        )
                        teacher_log_prob = teacher_prob.clamp_min(1e-12).log()
                        teacher_entropy = -(teacher_prob * teacher_log_prob).sum(dim=-1).mean()
                        # 用 KL(p_i || mean(p)) 区分“同批不同光谱获得不同预测”和
                        # “所有样本都预测同一尖锐分布”。两者都可能有很低的单样本熵。
                        mean_prob = teacher_prob.mean(dim=0)
                        teacher_sample_information = (
                            teacher_prob * (teacher_log_prob - mean_prob.clamp_min(1e-12).log())
                        ).sum(dim=-1).mean().clamp_min(0.0)
                        student_entropy = -(student_prob * torch.log(student_prob.clamp_min(1e-12))).sum(dim=-1).mean()
                        teacher_logit_std = torch.cat([item.detach().float() for item in teacher_logits], dim=0).std()
                        student_logit_std = torch.cat([item.detach().float() for item in student_logits], dim=0).std()
                    record = {
                        "event": "metrics",
                        "step": completed_steps,
                        "completed_steps": completed_steps,
                        "total_steps": int(total_steps),
                        "global_progress": float(completed_steps / max(1, total_steps)),
                        "epoch": epoch,
                        "epochs": int(cfg["train"]["epochs"]),
                        "epoch_step": int(epoch_step),
                        "steps_per_epoch": int(steps_per_epoch),
                        "epoch_progress": float(epoch_step / max(1, steps_per_epoch)),
                        "loss": float(loss.detach().cpu()),
                        "lr": float(lr),
                        "weight_decay": float(wd),
                        "teacher_temp": float(schedule_values["teacher_temp"]),
                        "teacher_momentum": float(schedule_values["teacher_momentum"]),
                        "teacher_entropy": float(teacher_entropy.cpu()),
                        "teacher_sample_information": float(teacher_sample_information.cpu()),
                        "student_entropy": float(student_entropy.cpu()),
                        "teacher_entropy_ratio": float((teacher_entropy / entropy_norm).cpu()),
                        "student_entropy_ratio": float((student_entropy / entropy_norm).cpu()),
                        "teacher_logit_std": float(teacher_logit_std.cpu()),
                        "student_logit_std": float(student_logit_std.cpu()),
                        "uniform_loss_baseline": float(entropy_norm),
                        "elapsed_sec": float(time.time() - start_time),
                    }
                    # 上方的 loss/熵已同步到 CPU，此时计时包括 GPU 计算与数据加载的等待。
                    # 每个样本的多个增强视图只计为一条光谱，使不同增强配置的吞吐可比较。
                    metric_time = time.perf_counter()
                    record["samples_per_sec"] = (
                        (completed_steps - last_metric_step) * batch_size / (metric_time - last_metric_time)
                    )
                    last_metric_time, last_metric_step = metric_time, completed_steps
                    emit_log(record)

                if completed_steps > 0 and completed_steps % int(cfg["train"]["save_every_steps"]) == 0:
                    write_checkpoint(tag="periodic", interrupted=False, named_snapshot=True)

                # 最后一批已达上限时立即退出，避免再等待一个昂贵的预取/解压批次。
                if interrupt_state["requested"] or global_step >= total_steps:
                    break

            resume_batch_in_epoch = 0

            if interrupt_state["requested"] or global_step >= total_steps:
                break
    except KeyboardInterrupt as exc:
        interrupt_state["requested"] = True
        interrupt_state["reason"] = str(exc) or "KeyboardInterrupt"

    if interrupt_state["requested"]:
        write_checkpoint(tag="interrupted", interrupted=True, named_snapshot=False)
        emit_log(
            {
                "event": "interrupted",
                "step": int(global_step),
                "total_steps": int(total_steps),
                "checkpoint": str(latest_checkpoint_path),
                "reason": interrupt_state["reason"] or "训练被请求中断",
                "elapsed_sec": float(time.time() - start_time),
            }
        )
        print(f"interrupted step={global_step} checkpoint={latest_checkpoint_path}")
        return

    write_checkpoint(tag="finished", interrupted=False, named_snapshot=False)
    emit_log(
        {
            "event": "finished",
            "step": int(global_step),
            "total_steps": int(total_steps),
            "checkpoint": str(latest_checkpoint_path),
            "elapsed_sec": float(time.time() - start_time),
        }
    )
    print(f"finished step={global_step} checkpoint={latest_checkpoint_path}")


if __name__ == "__main__":
    main()
