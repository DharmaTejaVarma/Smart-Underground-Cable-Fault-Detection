"""Branch A: 1D Convolutional Neural Network for multi-channel spatial-spectral fault feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field, model_validator
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.deep_learning._tensor_utils import (
    InputLayout,
    count_module_parameters,
    validate_waveform_tensor,
)


def compute_physics_augmented_channels(x_bct: torch.Tensor) -> torch.Tensor:
    """Derive 20 differentiable physics-informed channels from normalized `(B, 6, T)` signals.

    Outputs exact deterministic features: raw `[Va, Vb, Vc, Ia, Ib, Ic]` (6), zero-sequence
    proxies `V0, I0` (2), line-to-line differentials (6), compressed phase powers (3), and
    derivative / envelope indicators (3).
    """
    va, vb, vc = x_bct[:, 0:1, :], x_bct[:, 1:2, :], x_bct[:, 2:3, :]
    ia, ib, ic = x_bct[:, 3:4, :], x_bct[:, 4:5, :], x_bct[:, 5:6, :]

    inv_sqrt3 = 1.0 / 1.7320508
    v0 = (va + vb + vc) * inv_sqrt3
    i0 = (ia + ib + ic) * inv_sqrt3

    vab = va - vb
    vbc = vb - vc
    vca = vc - va
    iab = ia - ib
    ibc = ib - ic
    ica = ic - ia

    pa = torch.asinh(va * ia)
    pb = torch.asinh(vb * ib)
    pc = torch.asinh(vc * ic)

    dv = F.pad(torch.abs(x_bct[:, 0:3, 1:] - x_bct[:, 0:3, :-1]), (1, 0)).mean(dim=1, keepdim=True)
    di = F.pad(torch.abs(x_bct[:, 3:6, 1:] - x_bct[:, 3:6, :-1]), (1, 0)).mean(dim=1, keepdim=True)
    i_env = torch.sqrt((ia * ia + ib * ib + ic * ic) / 3.0 + 1e-6)

    return torch.cat(
        [x_bct, v0, i0, vab, vbc, vca, iab, ibc, ica, pa, pb, pc, dv, di, i_env],
        dim=1,
    )


class CNNBranchConfig(BaseModel):
    """Configuration for the 1D-CNN spatial/local transient feature extractor (Branch A)."""

    input_channels: int = Field(default=6, gt=0)
    conv_channels: tuple[int, ...] = Field(default=(32, 64, 128), min_length=2)
    kernel_sizes: tuple[int, ...] = Field(default=(7, 5, 3), min_length=2)
    pool_kernel_size: int = Field(default=2, ge=1)
    dropout_rate: float = Field(default=0.2, ge=0.0, lt=1.0)
    input_layout: InputLayout = "btc"
    use_physics_channels: bool = False
    pooling_mode: Literal["avg", "multi_segment"] = "avg"
    use_spectral_summary: bool = False
    sampling_rate_hz: float = Field(default=50000.0, gt=0.0)

    @model_validator(mode="after")
    def validate_layers(self) -> "CNNBranchConfig":
        """Validate channel and kernel configurations."""
        if len(self.conv_channels) != len(self.kernel_sizes):
            raise ValueError("conv_channels and kernel_sizes must have the same length.")
        if any(channels <= 0 for channels in self.conv_channels):
            raise ValueError("All conv_channels entries must be positive.")
        if any(kernel < 1 or kernel % 2 == 0 for kernel in self.kernel_sizes):
            raise ValueError("All kernel_sizes entries must be positive odd integers.")
        return self

    @property
    def output_dim(self) -> int:
        """Dimensionality of the pooled 1D-CNN representation."""
        return self.conv_channels[-1]

    @property
    def min_sequence_length(self) -> int:
        """Minimum input sequence length ensuring >=2 temporal points before every BatchNorm1d."""
        return max(2, self.pool_kernel_size ** len(self.conv_channels))


@dataclass(frozen=True)
class CNNBranchOutput:
    """Outputs emitted by Branch A (1D-CNN)."""

    pooled_features: torch.Tensor
    sequence_features: torch.Tensor


class CNNBranch(nn.Module):
    """Multi-layer 1D-CNN extractor with BatchNorm1d, ReLU, MaxPool1d, and global adaptive pooling.

    Captures local fault-inception discontinuities, high-frequency travelling-wave transients,
    and cross-phase amplitude/phase relationships across `(Va, Vb, Vc, Ia, Ib, Ic)`.
    """

    def __init__(self, config: CNNBranchConfig | None = None) -> None:
        super().__init__()
        self.config = config or CNNBranchConfig()

        layers: list[nn.Module] = []
        in_channels = (
            20
            if (self.config.use_physics_channels and self.config.input_channels == 6)
            else self.config.input_channels
        )
        for out_channels, kernel_size in zip(self.config.conv_channels, self.config.kernel_sizes):
            layers.append(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=kernel_size // 2,
                    bias=False,
                )
            )
            layers.append(nn.BatchNorm1d(out_channels))
            layers.append(nn.ReLU(inplace=True))
            if self.config.pool_kernel_size > 1:
                layers.append(
                    nn.MaxPool1d(
                        kernel_size=self.config.pool_kernel_size,
                        stride=self.config.pool_kernel_size,
                    )
                )
            if self.config.dropout_rate > 0.0:
                layers.append(nn.Dropout(p=self.config.dropout_rate))
            in_channels = out_channels

        self.conv_blocks = nn.Sequential(*layers)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        out_dim = self.config.conv_channels[-1]
        if self.config.pooling_mode == "multi_segment" or self.config.use_spectral_summary:
            # 5 temporal segment stats * C (pre_mean, onset_mean, post_mean, global_max, global_std)
            desc_dim = (5 * out_dim) if self.config.pooling_mode == "multi_segment" else out_dim
            if self.config.use_spectral_summary and self.config.input_channels == 6:
                desc_dim += 90  # 86 base + 4 50Hz fundamental zero-sequence DFT descriptors
            self.pool_projection: nn.Module | None = nn.Sequential(
                nn.Linear(desc_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.ReLU(inplace=True),
            )
        else:
            self.pool_projection = None

    @staticmethod
    def _compute_spectral_descriptors(x_bct: torch.Tensor, fs: float) -> torch.Tensor:
        """Compute 86 differentiable RMS, phase-ratio, FFT-band, HF centroid, and 50Hz phasor features."""
        t_len = x_bct.shape[-1]
        q1 = max(1, t_len // 4)
        half = max(1, t_len // 2)

        pre_slice = x_bct[:, :, :q1]
        post_slice = x_bct[:, :, q1:]
        rms_pre = torch.sqrt(torch.mean(pre_slice * pre_slice, dim=-1) + 1e-6)
        rms_post = torch.sqrt(torch.mean(post_slice * post_slice, dim=-1) + 1e-6)
        log_pre = torch.log1p(rms_pre)
        log_post = torch.log1p(rms_post)
        log_jump = torch.log((rms_post + 1e-4) / (rms_pre + 1e-4))

        # Symmetrical residual / cross-phase imbalance descriptors on post slice
        v0_post = (post_slice[:, 0] + post_slice[:, 1] + post_slice[:, 2]) / 1.7320508
        i0_post = (post_slice[:, 3] + post_slice[:, 4] + post_slice[:, 5]) / 1.7320508
        v0_rms_raw = torch.sqrt(torch.mean(v0_post * v0_post, dim=-1, keepdim=True) + 1e-6)
        i0_rms_raw = torch.sqrt(torch.mean(i0_post * i0_post, dim=-1, keepdim=True) + 1e-6)
        v0_rms = torch.log1p(v0_rms_raw)
        i0_rms = torch.log1p(i0_rms_raw)
        v_ch_std = torch.log1p(rms_post[:, :3].std(dim=-1, keepdim=True, unbiased=False))
        i_ch_std = torch.log1p(rms_post[:, 3:].std(dim=-1, keepdim=True, unbiased=False))

        # Phase-permutation-invariant topological fault ratios (isolates LL vs LLG vs LLL vs LG)
        v_sorted, _ = torch.sort(rms_post[:, :3], dim=-1)
        i_sorted, _ = torch.sort(rms_post[:, 3:], dim=-1)
        v_max = v_sorted[:, 2:3] + 1e-4
        i_max = i_sorted[:, 2:3] + 1e-4
        v_mean_p = rms_post[:, :3].mean(dim=-1, keepdim=True) + 1e-4
        i_mean_p = rms_post[:, 3:].mean(dim=-1, keepdim=True) + 1e-4
        v0_to_phase = torch.log1p(v0_rms_raw / v_mean_p)
        i0_to_phase = torch.log1p(i0_rms_raw / i_mean_p)
        i_min_max = i_sorted[:, 0:1] / i_max
        i_mid_max = i_sorted[:, 1:2] / i_max
        v_min_max = v_sorted[:, 0:1] / v_max
        v_mid_max = v_sorted[:, 1:2] / v_max
        i_sorted_jump = torch.log((i_sorted + 1e-4) / (torch.sort(rms_pre[:, 3:], dim=-1)[0] + 1e-4))
        v_sorted_min_post = torch.log1p(v_sorted[:, 0:1])
        inv_ratios = torch.cat(
            [v0_to_phase, i0_to_phase, i_min_max, i_mid_max, v_min_max, v_mid_max, i_sorted_jump, v_sorted_min_post],
            dim=-1,
        )

        # 6 FFT spectral energy ratio bands + HF spectral centroid on post-onset window
        fft_in = x_bct[:, :, half:] if t_len - half >= 8 else x_bct
        spec_pow = torch.abs(torch.fft.rfft(fft_in, dim=-1)) ** 2
        freqs = torch.fft.rfftfreq(fft_in.shape[-1], d=1.0 / fs).to(x_bct.device)
        total_pow = spec_pow.sum(dim=-1, keepdim=True) + 1e-6

        band_edges = (
            (0.0, 120.0),
            (120.0, 500.0),
            (500.0, 1500.0),
            (1500.0, 4000.0),
            (4000.0, 10000.0),
            (10000.0, fs),
        )
        bands: list[torch.Tensor] = []
        for lo, hi in band_edges:
            mask = (freqs >= lo) & (freqs < hi)
            if bool(mask.any()):
                b_ratio = spec_pow[:, :, mask].sum(dim=-1) / total_pow.squeeze(-1)
            else:
                b_ratio = x_bct.new_zeros((x_bct.shape[0], 6))
            bands.append(b_ratio)

        hf_mask = freqs >= 300.0
        if bool(hf_mask.any()):
            hf_spec = spec_pow[:, :, hf_mask]
            hf_freqs = freqs[hf_mask]
            hf_centroid = (hf_spec * hf_freqs.view(1, 1, -1)).sum(dim=-1) / (
                hf_spec.sum(dim=-1) + 1e-6
            )
            hf_centroid = torch.log1p(hf_centroid / 1000.0)
        else:
            hf_centroid = x_bct.new_zeros((x_bct.shape[0], 6))

        # 50 Hz fundamental DFT phasor impedance / reactance features (when cycle length fits)
        cycle_n = max(8, int(round(fs / 50.0)))
        if t_len >= cycle_n and cycle_n >= 16:
            post_cyc = x_bct[:, :, -cycle_n:]
            idx = torch.arange(cycle_n, device=x_bct.device, dtype=x_bct.dtype)
            ang = (-2.0 * torch.pi / float(cycle_n)) * idx
            cos_ref = torch.cos(ang).view(1, 1, -1)
            sin_ref = torch.sin(ang).view(1, 1, -1)
            scale = 2.0 / float(cycle_n)
            re_p = (post_cyc * cos_ref).sum(dim=-1) * scale
            im_p = (post_cyc * sin_ref).sum(dim=-1) * scale
            v_re, v_im = re_p[:, 0:3], im_p[:, 0:3]
            i_re, i_im = re_p[:, 3:6], im_p[:, 3:6]
            i_mag2 = i_re * i_re + i_im * i_im + 1e-4
            r_app = torch.asinh((v_re * i_re + v_im * i_im) / i_mag2)
            x_app = torch.asinh((v_im * i_re - v_re * i_im) / i_mag2)

            v_mag_post = torch.sqrt(v_re * v_re + v_im * v_im + 1e-6)
            i_mag_post = torch.sqrt(i_re * i_re + i_im * i_im + 1e-6)
            log_v_sag = torch.log((v_mag_post + 1e-4) / (rms_pre[:, 0:3] + 1e-4))
            log_i_surge = torch.log((i_mag_post + 1e-4) / (rms_pre[:, 3:6] + 1e-4))

            # 50 Hz fundamental zero-sequence phasors (rejects broadband white noise ~31x!)
            v0_50 = torch.sqrt((v_re.sum(dim=-1, keepdim=True) ** 2 + v_im.sum(dim=-1, keepdim=True) ** 2) / 3.0 + 1e-8)
            i0_50 = torch.sqrt((i_re.sum(dim=-1, keepdim=True) ** 2 + i_im.sum(dim=-1, keepdim=True) ** 2) / 3.0 + 1e-8)
            v_50_mean = v_mag_post.mean(dim=-1, keepdim=True) + 1e-4
            i_50_mean = i_mag_post.mean(dim=-1, keepdim=True) + 1e-4
            phasor_feats = torch.cat(
                [
                    r_app,
                    x_app,
                    log_v_sag,
                    log_i_surge,
                    torch.log1p(v0_50),
                    torch.log1p(i0_50),
                    torch.log1p(v0_50 / v_50_mean),
                    torch.log1p(i0_50 / i_50_mean),
                ],
                dim=-1,
            )
        else:
            phasor_feats = x_bct.new_zeros((x_bct.shape[0], 16))

        return torch.cat(
            [log_pre, log_post, log_jump, v0_rms, i0_rms, v_ch_std, i_ch_std, inv_ratios, *bands, hf_centroid, phasor_feats],
            dim=-1,
        )

    @property
    def output_dim(self) -> int:
        """Feature dimension produced by ``pooled_features``."""
        return self.config.output_dim

    def count_parameters(self) -> dict[str, int]:
        """Return parameter breakdown for the 1D-CNN branch."""
        return count_module_parameters(self)

    def forward(
        self,
        waveforms: torch.Tensor,
        *,
        input_layout: InputLayout | None = None,
    ) -> CNNBranchOutput:
        """Extract 1D convolutional features from a six-channel waveform batch.

        Args:
            waveforms: Tensor of shape `(B, T, C)` for `btc` or `(B, C, T)` for `bct`.
            input_layout: Optional override for input tensor axis layout.

        Returns:
            ``CNNBranchOutput`` containing pooled `(B, C_out)` and sequence `(B, C_out, T')` tensors.
        """
        layout = input_layout or self.config.input_layout
        _, x_bct = validate_waveform_tensor(
            waveforms,
            expected_channels=self.config.input_channels,
            input_layout=layout,
            min_sequence_length=self.config.min_sequence_length,
            tensor_name="cnn_input",
        )
        cnn_in = (
            compute_physics_augmented_channels(x_bct)
            if (self.config.use_physics_channels and self.config.input_channels == 6)
            else x_bct
        )
        sequence_features = self.conv_blocks(cnn_in)

        if self.pool_projection is None:
            pooled_features = self.global_pool(sequence_features).squeeze(-1)
        else:
            if self.config.pooling_mode == "multi_segment":
                l_len = sequence_features.shape[-1]
                q1 = max(1, l_len // 4)
                q2 = max(q1 + 1, l_len // 2) if l_len >= 2 else l_len
                pre_mean = sequence_features[:, :, :q1].mean(dim=-1)
                onset_mean = sequence_features[:, :, q1:q2].mean(dim=-1) if q2 > q1 else pre_mean
                post_mean = sequence_features[:, :, q2:].mean(dim=-1) if l_len > q2 else onset_mean
                g_max = sequence_features.amax(dim=-1)
                g_std = sequence_features.std(dim=-1, unbiased=False) if l_len > 1 else torch.zeros_like(pre_mean)
                parts = [pre_mean, onset_mean, post_mean, g_max, g_std]
            else:
                parts = [self.global_pool(sequence_features).squeeze(-1)]

            if self.config.use_spectral_summary and self.config.input_channels == 6:
                parts.append(self._compute_spectral_descriptors(x_bct, self.config.sampling_rate_hz))
            pooled_features = self.pool_projection(torch.cat(parts, dim=-1))

        return CNNBranchOutput(
            pooled_features=pooled_features,
            sequence_features=sequence_features,
        )
