"""Smooth, sample-independent neural architectures for tabular and multivariate time-series geometric learning."""

from __future__ import annotations

import math

import torch
from torch import nn


class PeriodicNumericalEmbedding(nn.Module):
    """Smooth Periodic/Fourier numerical feature embedding (Gorishniy et al., NeurIPS 2022).

    Maps continuous tabular input ``x`` of shape ``(N, D)`` into
    ``[x, sin(2*pi * x * c), cos(2*pi * x * c)]`` with learnable per-feature frequencies,
    remaining infinitely differentiable (C^infty) and strictly sample-independent for 3N/5N stencils.
    """

    def __init__(self, in_dim: int, num_freqs: int = 8, sigma: float = 0.25, seed: int = 7) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_freqs = int(num_freqs)
        gen = torch.Generator().manual_seed(seed)
        freqs = torch.randn(self.in_dim, self.num_freqs, generator=gen) * float(sigma)
        self.freqs = nn.Parameter(freqs)
        self.out_dim = self.in_dim * (1 + 2 * self.num_freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = (2.0 * math.pi) * x.unsqueeze(-1) * self.freqs.unsqueeze(0)  # (N, D, F)
        return torch.cat([x, torch.sin(proj).reshape(x.shape[0], -1), torch.cos(proj).reshape(x.shape[0], -1)], dim=-1)


class _PreNormResBlock(nn.Module):
    """Pre-LayerNorm GELU residual block (zero BatchNorm/Dropout for exact per-sample 3N/5N Jacobians)."""

    def __init__(self, dim: int, hidden_mult: int = 2) -> None:
        super().__init__()
        inner = dim * hidden_mult
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, inner)
        self.act = nn.GELU()
        self.norm2 = nn.LayerNorm(inner)
        self.fc2 = nn.Linear(inner, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.act(self.norm1(x)))
        h = self.fc2(self.act(self.norm2(h)))
        return x + h


class TabularResNetPLR(nn.Module):
    """Smooth Residual Tabular Network with Periodic Numerical Embeddings (PLR) and LayerNorm + GELU.

    Exposes ``.features(x)`` (backbone embedding of width ``hidden_dim``) and ``.head(h)``
    to match the exact ``SimpleCifarCNN`` interface used across all geometric losses and probes.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 160,
        num_blocks: int = 3,
        num_freqs: int = 8,
        seed: int = 7,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.feat_dim = int(hidden_dim)

        self.plr = PeriodicNumericalEmbedding(in_dim=self.in_dim, num_freqs=num_freqs, sigma=0.25, seed=seed)
        self.stem = nn.Sequential(
            nn.Linear(self.plr.out_dim, self.feat_dim),
            nn.LayerNorm(self.feat_dim),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(*[_PreNormResBlock(self.feat_dim, hidden_mult=2) for _ in range(num_blocks)])
        self.final_norm = nn.LayerNorm(self.feat_dim)
        self.head = nn.Linear(self.feat_dim, self.out_dim)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.to(dtype=dtype)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        h = self.stem(self.plr(x))
        h = self.blocks(h)
        return self.final_norm(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class _DilatedResBlock1D(nn.Module):
    """Smooth 1D dilated residual convolutional block with GroupNorm + GELU (strictly sample-independent)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dilation: int = 1, num_groups: int = 8) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        g_out = min(num_groups, out_ch)
        while out_ch % g_out != 0 and g_out > 1:
            g_out -= 1
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, padding=pad, dilation=dilation)
        self.gn1 = nn.GroupNorm(g_out, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=kernel_size, padding=pad, dilation=dilation)
        self.gn2 = nn.GroupNorm(g_out, out_ch)
        self.act = nn.GELU()
        self.skip = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class SimpleTimeSeries1DCNN(nn.Module):
    """Smooth multi-scale dilated 1D ResNet for multivariate sensor time series ``(N, C_in, T)``.

    Uses ``GroupNorm + GELU + AdaptiveAvgPool1d`` (zero BatchNorm/Dropout/MaxPool) for exact
    per-sample 3N/5N pullback Jacobians and exposes ``.features(x)`` + ``.head(h)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_dim: int,
        channels: tuple[int, int, int] = (32, 64, 96),
        num_groups: int = 8,
        stem_stride: int = 1,
        seed: int = 7,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.in_channels = int(in_channels)
        self.out_dim = int(out_dim)
        c1, c2, c3 = channels
        self.feat_dim = int(c3)

        layers: list[nn.Module] = []
        cur_ch = self.in_channels
        if stem_stride > 1:
            g1 = min(num_groups, c1)
            while c1 % g1 != 0 and g1 > 1:
                g1 -= 1
            layers.extend([
                nn.Conv1d(self.in_channels, c1, kernel_size=7, stride=stem_stride, padding=3),
                nn.GroupNorm(g1, c1),
                nn.GELU(),
                nn.AvgPool1d(kernel_size=2, stride=2),
            ])
            cur_ch = c1
        layers.extend([
            _DilatedResBlock1D(cur_ch, c1, kernel_size=5, dilation=1, num_groups=num_groups),
            nn.AvgPool1d(kernel_size=2, stride=2),
            _DilatedResBlock1D(c1, c2, kernel_size=5, dilation=2, num_groups=num_groups),
            nn.AvgPool1d(kernel_size=2, stride=2),
            _DilatedResBlock1D(c2, c3, kernel_size=3, dilation=2, num_groups=num_groups),
        ])
        self.net = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Linear(c3, self.out_dim)

        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.to(dtype=dtype)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x)
        return self.pool(h).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class _SmoothTransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + GELU FFN using explicit smooth dot-product attention.

    Avoids ``F.scaled_dot_product_attention`` CPU flash kernels that lack double-backward support
    required for input gradient penalties and higher-order differential-geometry operators.
    """

    def __init__(self, d_model: int, n_heads: int, mlp_ratio: int = 2) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = int(n_heads)
        self.head_dim = d_model // self.n_heads
        self.scale = 1.0 / math.sqrt(float(self.head_dim))
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Linear(d_model * mlp_ratio, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n_tok, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n_tok, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n_tok, d)
        x = x + self.proj(out)
        return x + self.ffn(self.norm2(x))


class PatchTSTLite(nn.Module):
    """Smooth Patch Time-Series Transformer for multivariate time series ``(N, C_in, T)``.

    Tokenizes short temporal patches via ``Conv1d`` (``kernel=stride=patch_size``), applies Pre-LN
    self-attention blocks with ``GELU`` and zero dropout, and mean-pools patch tokens into ``d_model``
    features (exposing ``.features(x)`` + ``.head(h)`` for exact compatibility with geometric losses).
    """

    def __init__(
        self,
        in_channels: int,
        seq_len: int,
        out_dim: int,
        patch_size: int = 3,
        d_model: int = 96,
        n_heads: int = 4,
        n_layers: int = 3,
        seed: int = 7,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.in_channels = int(in_channels)
        self.seq_len = int(seq_len)
        self.out_dim = int(out_dim)
        self.patch_size = min(int(patch_size), self.seq_len)
        self.feat_dim = int(d_model)

        self.patch_embed = nn.Conv1d(
            self.in_channels,
            self.feat_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )
        n_patches = max(1, self.seq_len // self.patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches, self.feat_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList([_SmoothTransformerBlock(self.feat_dim, n_heads=n_heads) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(self.feat_dim)
        self.head = nn.Linear(self.feat_dim, self.out_dim)
        self.to(dtype=dtype)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.patch_embed(x).transpose(1, 2)  # (N, P, d_model)
        n_p = tok.shape[1]
        if n_p <= self.pos_embed.shape[1]:
            tok = tok + self.pos_embed[:, :n_p, :]
        else:
            pos = nn.functional.interpolate(
                self.pos_embed.transpose(1, 2), size=n_p, mode="linear", align_corners=False
            ).transpose(1, 2)
            tok = tok + pos
        for blk in self.blocks:
            tok = blk(tok)
        return self.final_norm(tok).mean(dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


class SimpleImage2DCNN(nn.Module):
    """Smooth 2D CNN for general C-channel imagery ``(N, C_in, H, W)`` (e.g., 1ch CT, 2ch stereo, 3ch RGB).

    Mirrors ``SimpleCifarCNN`` using ``GroupNorm + GELU + AvgPool2d + AdaptiveAvgPool2d`` (strictly
    sample-independent, zero BatchNorm/Dropout/MaxPool) for exact 3N/5N pullback Jacobians and
    exposes ``.features(x)`` + ``.head(h)``.
    """

    def __init__(
        self,
        in_channels: int,
        out_dim: int,
        channels: tuple[int, int, int] = (24, 48, 96),
        num_groups: int = 8,
        spatial_pool: int = 1,
        seed: int = 7,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.in_channels = int(in_channels)
        self.out_dim = int(out_dim)
        c1, c2, c3 = channels
        sp = max(1, int(spatial_pool))
        self.feat_dim = int(c3 * sp * sp)

        def _gn(ch: int) -> nn.GroupNorm:
            g = min(num_groups, ch)
            while ch % g != 0 and g > 1:
                g -= 1
            return nn.GroupNorm(g, ch)

        self.net = nn.Sequential(
            nn.Conv2d(self.in_channels, c1, kernel_size=3, padding=1),
            _gn(c1),
            nn.GELU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            _gn(c2),
            nn.GELU(),
            nn.AvgPool2d(kernel_size=2, stride=2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            _gn(c3),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((sp, sp))
        self.head = nn.Linear(self.feat_dim, self.out_dim)

        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.to(dtype=dtype)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.net(x)).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def build_modality_model(
    arch: str,
    input_shape: tuple[int, ...],
    out_dim: int,
    seed: int = 7,
    dtype: torch.dtype = torch.float32,
) -> nn.Module:
    """Instantiate a smooth, sample-independent architecture matching ``.features(x)`` + ``.head(h)``."""
    if arch == "image_2dcnn":
        in_ch = int(input_shape[0])
        return SimpleImage2DCNN(in_channels=in_ch, out_dim=out_dim, channels=(24, 48, 96), num_groups=8, spatial_pool=1, seed=seed, dtype=dtype)
    if arch == "image_2dcnn_spatial":
        in_ch = int(input_shape[0])
        return SimpleImage2DCNN(in_channels=in_ch, out_dim=out_dim, channels=(24, 48, 64), num_groups=8, spatial_pool=2, seed=seed, dtype=dtype)
    if arch == "image_2dcnn_tiny":
        in_ch = int(input_shape[0])
        return SimpleImage2DCNN(in_channels=in_ch, out_dim=out_dim, channels=(8, 16, 16), num_groups=4, spatial_pool=1, seed=seed, dtype=dtype)
    if arch == "tabular_resnet_plr":
        in_dim = int(math.prod(input_shape))
        return TabularResNetPLR(in_dim=in_dim, out_dim=out_dim, hidden_dim=160, num_blocks=3, num_freqs=8, seed=seed, dtype=dtype)
    if arch == "tabular_resnet_plr_tiny":
        in_dim = int(math.prod(input_shape))
        return TabularResNetPLR(in_dim=in_dim, out_dim=out_dim, hidden_dim=32, num_blocks=1, num_freqs=4, seed=seed, dtype=dtype)
    if arch == "ts_1dcnn":
        in_ch = int(input_shape[0])
        return SimpleTimeSeries1DCNN(in_channels=in_ch, out_dim=out_dim, channels=(32, 64, 96), num_groups=8, seed=seed, dtype=dtype)
    if arch == "ts_1dcnn_tiny":
        in_ch = int(input_shape[0])
        return SimpleTimeSeries1DCNN(in_channels=in_ch, out_dim=out_dim, channels=(8, 16, 16), num_groups=4, seed=seed, dtype=dtype)
    if arch == "ts_1dcnn_long":
        in_ch = int(input_shape[0])
        return SimpleTimeSeries1DCNN(in_channels=in_ch, out_dim=out_dim, channels=(24, 48, 80), num_groups=8, stem_stride=2, seed=seed, dtype=dtype)
    if arch == "ts_1dcnn_long_tiny":
        in_ch = int(input_shape[0])
        return SimpleTimeSeries1DCNN(in_channels=in_ch, out_dim=out_dim, channels=(8, 16, 16), num_groups=4, stem_stride=2, seed=seed, dtype=dtype)
    if arch == "ts_patchtst":
        in_ch, seq_len = int(input_shape[0]), int(input_shape[1])
        ps = 10 if seq_len >= 200 else (4 if seq_len >= 64 else (3 if seq_len % 3 == 0 else 2))
        return PatchTSTLite(in_channels=in_ch, seq_len=seq_len, out_dim=out_dim, patch_size=ps, d_model=96, n_heads=4, n_layers=3, seed=seed, dtype=dtype)
    if arch == "ts_patchtst_tiny":
        in_ch, seq_len = int(input_shape[0]), int(input_shape[1])
        ps = 2
        return PatchTSTLite(in_channels=in_ch, seq_len=seq_len, out_dim=out_dim, patch_size=ps, d_model=16, n_heads=2, n_layers=1, seed=seed, dtype=dtype)
    raise ValueError(f"Unknown modality architecture: {arch}")
