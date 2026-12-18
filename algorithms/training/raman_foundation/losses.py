"""实现一维光谱的 DINO 多视图蒸馏损失、教师中心滑动平均以及余弦调度器。

前半部分根据全局视图生成教师目标，并将其与同一样本的其他学生视图配对。
后半部分保留按步生成余弦序列的接口，供已有训练代码复用。
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


#region 多视图自监督损失
class DINOLoss1D(nn.Module):
    """先对教师原型 logits 做中心化，再计算跨视图软标签交叉熵。"""

    def __init__(
        self,
        out_dim: int,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, out_dim))

    @torch.no_grad()
    def teacher_probs(
        self, teacher_logits: torch.Tensor, teacher_temp: float, center: torch.Tensor | None = None
    ) -> torch.Tensor:
        # 日志可以传入本步更新前的中心，使诊断看到的概率与实际反传目标一致。
        target_center = self.center if center is None else center
        return F.softmax((teacher_logits.float() - target_center) / teacher_temp, dim=-1)

    def forward(
        self,
        student_logits: list[torch.Tensor],
        teacher_logits: list[torch.Tensor],
        teacher_temp: float,
        skip_same_view: bool = True,
    ) -> torch.Tensor:
        n_students, n_teachers = len(student_logits), len(teacher_logits)
        pair_count = n_students * n_teachers
        if skip_same_view:
            pair_count -= min(n_students, n_teachers)
        if pair_count == 0:
            raise ValueError("DINOLoss1D received no valid student/teacher view pairs")

        teacher_probs = [self.teacher_probs(t, teacher_temp) for t in teacher_logits]
        # 交叉熵对软标签是线性的。把可配对的教师概率相加后，每个学生只需计算一次
        # 逐原型乘法。全程保留概率和，最后按实际配对数统一归一化，以保留原视图权重。
        target_sum = sum(teacher_probs[1:], start=teacher_probs[0])
        total = target_sum.new_zeros(())
        for view_idx, logits in enumerate(student_logits):
            target = target_sum
            if skip_same_view and view_idx < n_teachers:
                if n_teachers == 1:
                    continue
                # 默认的两个全局视图互为监督目标，直接取另一个可以避免相减时损失精度。
                if n_teachers == 2:
                    target = teacher_probs[1 - view_idx]
                else:
                    target = target_sum - teacher_probs[view_idx]
            log_probs = F.log_softmax(logits.float() / self.student_temp, dim=-1)
            total = total - (target * log_probs).sum(dim=-1).mean()

        self.update_center(torch.cat(teacher_logits, dim=0))
        return total / pair_count

    @torch.no_grad()
    def update_center(self, teacher_logits: torch.Tensor) -> None:
        batch_center = torch.mean(teacher_logits.float(), dim=0, keepdim=True)
        self.center.mul_(self.center_momentum).add_(batch_center, alpha=1.0 - self.center_momentum)
#endregion


#region 训练参数调度
def cosine_scheduler(
    start: float,
    end: float,
    total_steps: int,
    warmup_steps: int = 0,
    warmup_start: float | None = None,
) -> list[float]:
    if total_steps <= 0:
        return []
    warmup_start = start if warmup_start is None else warmup_start
    values: list[float] = []
    for step in range(total_steps):
        if warmup_steps > 0 and step < warmup_steps:
            alpha = step / max(1, warmup_steps)
            values.append(warmup_start + alpha * (start - warmup_start))
        else:
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            values.append(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress)))
    return values
#endregion
