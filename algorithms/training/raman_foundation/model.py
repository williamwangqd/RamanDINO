"""一维拉曼 DINO 模型，包含分块卷积、带位置编码的 Transformer 和自蒸馏原型头。

CLS 向量通过注意力残差汇集光谱信息。Raman-C 从头训练使用 0.01 初始化可学习的
LayerScale，避免初始表征对不同光谱的变化过小。载入检查点时恢复保存的残差系数。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


#region 模型结构配置
@dataclass
class RamanModelConfig:
    length: int = 2048
    in_chans: int = 2
    patch_size: int = 16
    embed_dim: int = 448
    depth: int = 12
    num_heads: int = 7
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    drop_path_rate: float = 0.1
    layer_scale_init: float = 0.01
    num_register_tokens: int = 4
    pos_embed_type: str = "rope"
    rope_base: float = 100.0
    ffn_layer: str = "mlp"
    qkv_bias: bool = True
    proj_bias: bool = True
    ffn_bias: bool = True
    out_dim: int = 16384
    head_hidden_dim: int = 2048
    head_bottleneck_dim: int = 512
    head_layers: int = 3
    head_logit_scale: float = 5.0
#endregion


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * mask


class PatchEmbed1D(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv1d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pad = (-x.shape[-1]) % self.patch_size
        if pad:
            x = F.pad(x, (0, pad))
        return self.proj(x).transpose(1, 2)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        return self.drop(x)


class SwiGLUFFN(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0, bias: bool = True) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        x = F.silu(x1) * x2
        x = self.w3(x)
        return self.drop(x)


class RotaryEmbedding1D(nn.Module):
    def __init__(self, head_dim: int, base: float = 100.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError("RoPE requires an even per-head dimension")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, length: int, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(length, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("n,d->nd", positions, self.inv_freq.to(device=device))
        return freqs.cos().to(dtype=dtype), freqs.sin().to(dtype=dtype)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos.view(1, 1, cos.shape[0], cos.shape[1])
    sin = sin.view(1, 1, sin.shape[0], sin.shape[1])
    rotated = torch.empty_like(x)
    rotated[..., 0::2] = x_even * cos - x_odd * sin
    rotated[..., 1::2] = x_even * sin + x_odd * cos
    return rotated


class Attention1D(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        dropout: float = 0.0,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        rope: RotaryEmbedding1D | None = None,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.proj_drop = nn.Dropout(dropout)
        self.rope = rope

    def forward(self, x: torch.Tensor, num_prefix_tokens: int) -> torch.Tensor:
        batch, n_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch, n_tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        if self.rope is not None and n_tokens > num_prefix_tokens:
            patch_len = n_tokens - num_prefix_tokens
            cos, sin = self.rope(patch_len, device=x.device, dtype=q.dtype)
            q_patch = apply_rotary(q[:, :, num_prefix_tokens:], cos, sin)
            k_patch = apply_rotary(k[:, :, num_prefix_tokens:], cos, sin)
            q = torch.cat([q[:, :, :num_prefix_tokens], q_patch], dim=2)
            k = torch.cat([k[:, :, :num_prefix_tokens], k_patch], dim=2)

        dropout_p = self.attn_drop.p if self.training else 0.0
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        x = x.transpose(1, 2).reshape(batch, n_tokens, channels)
        x = self.proj(x)
        return self.proj_drop(x)


class TransformerBlock1D(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        drop_path: float,
        layer_scale_init: float,
        ffn_layer: str,
        qkv_bias: bool,
        proj_bias: bool,
        ffn_bias: bool,
        rope: RotaryEmbedding1D | None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention1D(
            dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            qkv_bias=qkv_bias,
            proj_bias=proj_bias,
            rope=rope,
        )
        self.norm2 = nn.LayerNorm(dim)
        hidden_dim = int(dim * mlp_ratio)
        if ffn_layer == "swiglu":
            self.mlp = SwiGLUFFN(dim, hidden_dim, dropout=dropout, bias=ffn_bias)
        elif ffn_layer == "mlp":
            self.mlp = Mlp(dim, hidden_dim, dropout=dropout, bias=ffn_bias)
        else:
            raise ValueError(f"unsupported ffn_layer: {ffn_layer}")
        self.drop_path = DropPath(drop_path)
        self.gamma1 = nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0 else None
        self.gamma2 = nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0 else None

    def forward(self, x: torch.Tensor, num_prefix_tokens: int) -> torch.Tensor:
        attn = self.attn(self.norm1(x), num_prefix_tokens=num_prefix_tokens)
        if self.gamma1 is not None:
            attn = attn * self.gamma1
        x = x + self.drop_path(attn)
        mlp = self.mlp(self.norm2(x))
        if self.gamma2 is not None:
            mlp = mlp * self.gamma2
        return x + self.drop_path(mlp)


class RamanTransformer1D(nn.Module):
    """DINOv3-inspired ViT encoder adapted to fixed-grid 1D Raman spectra."""

    def __init__(
        self,
        length: int = 2048,
        in_chans: int = 2,
        patch_size: int = 16,
        embed_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path_rate: float = 0.1,
        layer_scale_init: float = 0.01,
        num_register_tokens: int = 4,
        pos_embed_type: str = "rope",
        rope_base: float = 100.0,
        ffn_layer: str = "mlp",
        qkv_bias: bool = True,
        proj_bias: bool = True,
        ffn_bias: bool = True,
    ) -> None:
        super().__init__()
        self.length = length
        self.in_chans = in_chans
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_register_tokens = int(num_register_tokens)
        self.pos_embed_type = pos_embed_type
        self.patch_embed = PatchEmbed1D(in_chans, embed_dim, patch_size)
        self.num_patches = (length + patch_size - 1) // patch_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        if self.num_register_tokens > 0:
            self.register_tokens = nn.Parameter(torch.zeros(1, self.num_register_tokens, embed_dim))
        else:
            self.register_parameter("register_tokens", None)
        if pos_embed_type == "learned":
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.num_patches + 1 + self.num_register_tokens, embed_dim)
            )
            rope = None
        elif pos_embed_type == "rope":
            self.register_parameter("pos_embed", None)
            rope = RotaryEmbedding1D(embed_dim // num_heads, base=rope_base)
        else:
            raise ValueError(f"unsupported pos_embed_type: {pos_embed_type}")
        self.pos_drop = nn.Dropout(dropout)
        drop_rates = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList(
            [
                TransformerBlock1D(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    drop_path=drop_rates[i],
                    layer_scale_init=layer_scale_init,
                    ffn_layer=ffn_layer,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    ffn_bias=ffn_bias,
                    rope=rope,
                )
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.init_weights()

    def init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.register_tokens is not None:
            nn.init.trunc_normal_(self.register_tokens, std=0.02)
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        tokens = self.patch_embed(x)
        batch, n_tokens, _ = tokens.shape
        cls = self.cls_token.expand(batch, -1, -1)
        if self.register_tokens is not None:
            registers = self.register_tokens.expand(batch, -1, -1)
            tokens = torch.cat([cls, registers, tokens], dim=1)
        else:
            registers = None
            tokens = torch.cat([cls, tokens], dim=1)
        if self.pos_embed is not None:
            tokens = tokens + self.pos_embed[:, : n_tokens + 1 + self.num_register_tokens]
        tokens = self.pos_drop(tokens)
        num_prefix_tokens = 1 + self.num_register_tokens
        for block in self.blocks:
            tokens = block(tokens, num_prefix_tokens=num_prefix_tokens)
        tokens = self.norm(tokens)
        output = {
            "cls": tokens[:, 0],
            "patch_tokens": tokens[:, num_prefix_tokens:],
        }
        if registers is not None:
            output["register_tokens"] = tokens[:, 1:num_prefix_tokens]
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)["cls"]


class ProjectionHead(nn.Module):
    """拉曼 DINO prototype head。

    这里保留 DINO 常见的“MLP -> L2 normalize -> prototype linear”结构，同时额外提供
    ``logit_scale``。拉曼光谱是一维信号，当前数据增强后样本间差异比自然图像更细；如果
    prototype 数很多而 logits 初始尺度太小，teacher/student softmax 会非常接近均匀分布，
    loss 就会贴着 ``ln(prototype 数)`` 不动。这个缩放项不改变参数量，只是把 head 的输出
    尺度调到更容易产生可学习概率差异的区间。
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 1024,
        bottleneck_dim: int = 256,
        layers: int = 3,
        logit_scale: float = 1.0,
    ) -> None:
        super().__init__()
        dims = [in_dim] + [hidden_dim] * max(0, layers - 1) + [bottleneck_dim]
        modules: list[nn.Module] = []
        for i in range(len(dims) - 2):
            modules.extend([nn.Linear(dims[i], dims[i + 1]), nn.GELU()])
        modules.append(nn.Linear(dims[-2], dims[-1]))
        self.mlp = nn.Sequential(*modules)
        self.last_layer = nn.Linear(bottleneck_dim, out_dim, bias=False)
        self.logit_scale = float(logit_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        x = F.normalize(x, dim=-1)
        # 先归一化再做可配置缩放：稳定 head 方向学习，同时避免 prototype 概率过度均匀。
        return self.last_layer(x) * self.logit_scale


class RamanDINO(nn.Module):
    def __init__(self, backbone: RamanTransformer1D, head: ProjectionHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.backbone.forward_features(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def build_raman_dino(config: RamanModelConfig | dict) -> RamanDINO:
    if isinstance(config, dict):
        config = RamanModelConfig(**config)
    backbone = RamanTransformer1D(
        length=config.length,
        in_chans=config.in_chans,
        patch_size=config.patch_size,
        embed_dim=config.embed_dim,
        depth=config.depth,
        num_heads=config.num_heads,
        mlp_ratio=config.mlp_ratio,
        dropout=config.dropout,
        drop_path_rate=config.drop_path_rate,
        layer_scale_init=config.layer_scale_init,
        num_register_tokens=config.num_register_tokens,
        pos_embed_type=config.pos_embed_type,
        rope_base=config.rope_base,
        ffn_layer=config.ffn_layer,
        qkv_bias=config.qkv_bias,
        proj_bias=config.proj_bias,
        ffn_bias=config.ffn_bias,
    )
    head = ProjectionHead(
        in_dim=config.embed_dim,
        out_dim=config.out_dim,
        hidden_dim=config.head_hidden_dim,
        bottleneck_dim=config.head_bottleneck_dim,
        layers=config.head_layers,
        logit_scale=config.head_logit_scale,
    )
    return RamanDINO(backbone, head)
