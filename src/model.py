import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int] = (1, 1)):
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch,
            out_ch,
            kernel_size=(3, 3),
            stride=stride,
            padding=(1, 1),
            bias=False,
        )
        self.norm = nn.BatchNorm2d(out_ch)
        self.act = nn.ELU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class UpBlock2D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.deconv = nn.ConvTranspose2d(
            in_ch,
            out_ch,
            kernel_size=(3, 3),
            stride=(2, 1),
            padding=(1, 1),
            output_padding=(1, 0),
            bias=False,
        )
        self.norm1 = nn.BatchNorm2d(out_ch)
        self.act1 = nn.ELU(inplace=True)
        self.refine = ConvBlock2D(out_ch + skip_ch, out_ch, stride=(1, 1))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.norm1(self.deconv(x)))
        # Align spatial dimensions to skip connection in case F or T is odd
        if h.shape[-2:] != skip.shape[-2:]:
            h = F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        h = torch.cat([h, skip], dim=1)
        return self.refine(h)


class CompactNonCausalCRNUNet(nn.Module):
    """
    Compact Non-Causal Convolutional Recurrent U-Net predicting a 2-channel
    Complex Ratio Mask (real, imag) from [B, 2, F, T] noisy STFT components.
    """

    def __init__(
        self,
        in_channels: int = 2,
        base_channels: int = 16,
        rnn_hidden: int = 64,
        tanh_bound: float | None = None,
        tanh_scale: float = 0.1,
    ):
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        self.tanh_bound = tanh_bound
        self.tanh_scale = tanh_scale

        # Encoder: downsample along frequency while preserving time resolution
        self.enc1 = nn.Sequential(
            ConvBlock2D(in_channels, c1, stride=(1, 1)),
            ConvBlock2D(c1, c1, stride=(2, 1)),
        )
        self.enc2 = nn.Sequential(
            ConvBlock2D(c1, c2, stride=(1, 1)),
            ConvBlock2D(c2, c2, stride=(2, 1)),
        )
        self.enc3 = nn.Sequential(
            ConvBlock2D(c2, c3, stride=(1, 1)),
            ConvBlock2D(c3, c3, stride=(2, 1)),
        )

        # Bottleneck non-causal BiGRU across time at each frequency bin
        self.gru = nn.GRU(
            input_size=c3,
            hidden_size=rnn_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.gru_proj = nn.Conv2d(rnn_hidden * 2, c3, kernel_size=1)

        # Decoder with skip connections
        self.dec3 = UpBlock2D(c3, c3, c2)
        self.dec2 = UpBlock2D(c2, c2, c1)
        self.dec1 = UpBlock2D(c1, c1, c1)

        self.out_conv = nn.Conv2d(c1, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 2, F, T] tensor containing real and imaginary noisy STFT components.
        Returns:
            mask: [B, 2, F, T] predicted Complex Ratio Mask (real, imag).
        """
        _, _, orig_f, orig_t = x.shape

        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)

        # s3: [B, C3, F', T'] -> reshape to [(B * F'), T', C3] for non-causal BiGRU
        b, c, f_down, t_down = s3.shape
        seq = s3.permute(0, 2, 3, 1).reshape(b * f_down, t_down, c)
        rnn_out, _ = self.gru(seq)
        bottleneck = rnn_out.reshape(b, f_down, t_down, -1).permute(0, 3, 1, 2)
        bottleneck = self.gru_proj(bottleneck) + s3

        h = self.dec3(bottleneck, s3)
        h = self.dec2(h, s2)
        h = self.dec1(h, s1)

        out = self.out_conv(h)
        if out.shape[-2:] != (orig_f, orig_t):
            out = F.interpolate(out, size=(orig_f, orig_t), mode="bilinear", align_corners=False)

        if self.tanh_bound is not None:
            out = self.tanh_bound * torch.tanh(self.tanh_scale * out)

        return out