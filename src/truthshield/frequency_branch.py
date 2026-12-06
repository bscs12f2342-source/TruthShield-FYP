# -*- coding: utf-8 -*-
"""
Frequency Artifact Network (Frequency Branch) for TruthShield
--------------------------------------------------------------
Implements FrequencyArtifactNet(nn.Module) to detect spatial and temporal
deepfake generator artifacts (Veo, Kling, Sora, etc.) using:
1. Auto-detected tensor layout: (B, C, T, H, W) or (B, T, C, H, W)
2. 2D FFT log-magnitude spectra
3. High-frequency radial mask
4. Pure-PyTorch 2D Haar wavelet subbands
5. Lightweight residual CNN + temporal pooling -> 256-dim embedding (B, 256)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock2D(nn.Module):
    """Standard 2D Residual Block for processing spatial feature maps."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class FrequencyArtifactNet(nn.Module):
    """
    FrequencyArtifactNet: Frequency-domain feature extractor for deepfake detection.
    Accepts aligned face video tensors in either (B, C, T, H, W) or (B, T, C, H, W).
    """
    def __init__(self, in_channels: int = 3, embed_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.init_conv = nn.Sequential(
            nn.Conv2d(21, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )
        
        self.layer1 = ResidualBlock2D(64, 64, stride=1)
        self.layer2 = ResidualBlock2D(64, 128, stride=2)
        self.layer3 = ResidualBlock2D(128, 256, stride=2)
        
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.temporal_fc = nn.Linear(256, embed_dim)
        self.layer_norm = nn.LayerNorm(embed_dim)

    def _detect_and_permute(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 5:
            raise ValueError(f"Expected 5D tensor, got dim={x.dim()} shape {x.shape}")
        b, dim1, dim2, h, w = x.shape
        if dim2 in {1, 3, 4} and dim1 not in {1, 3, 4}:
            x = x.permute(0, 2, 1, 3, 4).contiguous()
        elif dim1 in {1, 3, 4} and dim2 not in {1, 3, 4}:
            pass
        else:
            if dim1 <= 4 and dim2 > 4:
                pass
            elif dim2 <= 4 and dim1 > 4:
                x = x.permute(0, 2, 1, 3, 4).contiguous()
        return x

    def _compute_fft_spectra(self, frames_2d: torch.Tensor) -> torch.Tensor:
        fft_complex = torch.fft.fft2(frames_2d, dim=(-2, -1))
        fft_shift = torch.fft.fftshift(fft_complex, dim=(-2, -1))
        magnitude = torch.abs(fft_shift)
        log_mag = torch.log(magnitude + 1.0)
        mean = log_mag.mean(dim=(-2, -1), keepdim=True)
        std = log_mag.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
        return (log_mag - mean) / std

    def _compute_radial_mask(self, frames_2d: torch.Tensor, cutoff_ratio: float = 0.25) -> torch.Tensor:
        n, c, h, w = frames_2d.shape
        device = frames_2d.device
        y = torch.linspace(-1.0, 1.0, h, device=device)
        x = torch.linspace(-1.0, 1.0, w, device=device)
        yy, xx = torch.meshgrid(y, x, indexing='ij')
        radius = torch.sqrt(xx**2 + yy**2)
        mask = (radius > cutoff_ratio).float().view(1, 1, h, w).expand(n, c, h, w)
        
        fft_complex = torch.fft.fft2(frames_2d, dim=(-2, -1))
        fft_shift = torch.fft.fftshift(fft_complex, dim=(-2, -1))
        masked_fft = fft_shift * mask
        ishift = torch.fft.ifftshift(masked_fft, dim=(-2, -1))
        hf_spatial = torch.abs(torch.fft.ifft2(ishift, dim=(-2, -1)))
        
        mean = hf_spatial.mean(dim=(-2, -1), keepdim=True)
        std = hf_spatial.std(dim=(-2, -1), keepdim=True).clamp(min=1e-5)
        return (hf_spatial - mean) / std

    def _compute_haar_wavelets(self, frames_2d: torch.Tensor) -> torch.Tensor:
        n, c, h, w = frames_2d.shape
        device = frames_2d.device
        kernel_ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=frames_2d.dtype, device=device) * 2.0
        kernel_lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=frames_2d.dtype, device=device) * 2.0
        kernel_hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=frames_2d.dtype, device=device) * 2.0
        kernel_hh = torch.tensor([[0.5, -0.5], [0.5, 0.5]], dtype=frames_2d.dtype, device=device) * 2.0
        
        weight_list = []
        for i in range(c):
            w_ll = torch.zeros(1, c, 2, 2, dtype=frames_2d.dtype, device=device); w_ll[0, i] = kernel_ll
            w_lh = torch.zeros(1, c, 2, 2, dtype=frames_2d.dtype, device=device); w_lh[0, i] = kernel_lh
            w_hl = torch.zeros(1, c, 2, 2, dtype=frames_2d.dtype, device=device); w_hl[0, i] = kernel_hl
            w_hh = torch.zeros(1, c, 2, 2, dtype=frames_2d.dtype, device=device); w_hh[0, i] = kernel_hh
            weight_list.extend([w_ll, w_lh, w_hl, w_hh])
        weight = torch.cat(weight_list, dim=0)
        return F.conv2d(frames_2d, weight, stride=2)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._detect_and_permute(x)
        b, c, t, h, w = x.shape
        x_flat = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        
        fft_feat = self._compute_fft_spectra(x_flat)
        radial_feat = self._compute_radial_mask(x_flat)
        
        pad_h = 0 if h % 2 == 0 else 1
        pad_w = 0 if w % 2 == 0 else 1
        x_flat_padded = F.pad(x_flat, (0, pad_w, 0, pad_h)) if (pad_h > 0 or pad_w > 0) else x_flat
        
        haar_feat = self._compute_haar_wavelets(x_flat_padded)
        x_ds = F.avg_pool2d(x_flat, kernel_size=2, stride=2)
        fft_ds = F.avg_pool2d(fft_feat, kernel_size=2, stride=2)
        radial_ds = F.avg_pool2d(radial_feat, kernel_size=2, stride=2)
        
        if haar_feat.shape[-2:] != x_ds.shape[-2:]:
            x_ds = F.interpolate(x_ds, size=haar_feat.shape[-2:], mode='bilinear', align_corners=False)
            fft_ds = F.interpolate(fft_ds, size=haar_feat.shape[-2:], mode='bilinear', align_corners=False)
            radial_ds = F.interpolate(radial_ds, size=haar_feat.shape[-2:], mode='bilinear', align_corners=False)
            
        combined = torch.cat([x_ds, fft_ds, radial_ds, haar_feat], dim=1)
        
        out = self.init_conv(combined)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        
        out = self.global_pool(out).view(b, t, -1)
        out_temporal = out.mean(dim=1)
        return self.layer_norm(self.temporal_fc(out_temporal))


if __name__ == '__main__':
    print("Running FrequencyArtifactNet self-test...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = FrequencyArtifactNet(in_channels=3, embed_dim=256).to(device)
    model.eval()
    
    # Test case 1: (B, C, T, H, W)
    x_bcthw = torch.randn(2, 3, 8, 128, 128, device=device)
    out1 = model(x_bcthw)
    print(f"Test 1 (B, C, T, H, W) input shape: {x_bcthw.shape} -> Output shape: {out1.shape}")
    assert out1.shape == (2, 256), f"Expected (2, 256), got {out1.shape}"
    
    # Test case 2: (B, T, C, H, W)
    x_btchw = torch.randn(2, 8, 3, 128, 128, device=device)
    out2 = model(x_btchw)
    print(f"Test 2 (B, T, C, H, W) input shape: {x_btchw.shape} -> Output shape: {out2.shape}")
    assert out2.shape == (2, 256), f"Expected (2, 256), got {out2.shape}"
    
    print("FrequencyArtifactNet self-test passed successfully!")
