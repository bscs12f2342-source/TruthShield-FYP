# -*- coding: utf-8 -*-
"""
TruthShield Degradation Robustness Module
-----------------------------------------
Implements realistic social-media degradation transforms for robustness testing:
1. JPEG spatial compression (quality 90, 70, 50).
2. Gaussian blur / noise injection.
3. Audio low-pass filtering and white noise degradation.
4. Partial facial occlusion (bounding box masking on video frames).
"""

import io
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Dict, Optional, Tuple, Union

class TruthShieldDegradations:
    """
    Applies realistic social-media pipeline degradations (compression, blur, noise, occlusion)
    to video and audio tensors for rigorous robustness evaluations.
    """

    @staticmethod
    def apply_jpeg_compression(video_tensor: torch.Tensor, quality: int = 70) -> torch.Tensor:
        """
        Applies JPEG spatial compression (quality 90, 70, 50) frame-by-frame.
        video_tensor can be (B, C, T, H, W) or (B, T, C, H, W) or (C, H, W).
        """
        is_five_d = video_tensor.dim() == 5
        if is_five_d:
            b, dim1, dim2, h, w = video_tensor.shape
            # Detect layout (B, C, T, H, W) vs (B, T, C, H, W)
            if dim1 in {1, 3, 4}:
                # (B, C, T, H, W) -> permute to (B, T, C, H, W)
                x = video_tensor.permute(0, 2, 1, 3, 4).clone()
            else:
                x = video_tensor.clone()
            bt, t_dim, c_dim, ht, wt = x.shape[0], x.shape[1], x.shape[2], x.shape[3], x.shape[4]
            x_flat = x.reshape(bt * t_dim, c_dim, ht, wt)
        else:
            x_flat = video_tensor.clone()
            if x_flat.dim() == 3:
                x_flat = x_flat.unsqueeze(0)

        degraded_list = []
        for i in range(x_flat.shape[0]):
            img_t = x_flat[i].detach().cpu()
            # Denormalize / scale to [0, 255] uint8
            img_np = ((img_t.permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
            pil_img = Image.fromarray(img_np)
            
            buffer = io.BytesIO()
            pil_img.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            
            compressed_img = Image.open(buffer)
            comp_np = np.array(compressed_img).astype(np.float32) / 127.5 - 1.0
            comp_t = torch.tensor(comp_np).permute(2, 0, 1).to(video_tensor.device)
            degraded_list.append(comp_t)

        degraded_stack = torch.stack(degraded_list, dim=0)
        if is_five_d:
            degraded_stack = degraded_stack.view(b, t_dim, c_dim, ht, wt)
            if dim1 in {1, 3, 4}:
                degraded_stack = degraded_stack.permute(0, 2, 1, 3, 4).contiguous()
        return degraded_stack

    @staticmethod
    def apply_gaussian_noise(video_tensor: torch.Tensor, std: float = 0.05) -> torch.Tensor:
        """Adds zero-mean Gaussian noise to video tensors."""
        noise = torch.randn_like(video_tensor) * std
        return torch.clamp(video_tensor + noise, -1.0, 1.0)

    @staticmethod
    def apply_partial_occlusion(video_tensor: torch.Tensor, box_ratio: float = 0.3) -> torch.Tensor:
        """
        Applies partial facial occlusion (e.g. masking mouth/eyes region with black pixels)
        to test model robustness against occlusion.
        """
        x = video_tensor.clone()
        # Assume spatial dims are last two (H, W)
        h, w = x.shape[-2], x.shape[-1]
        oh, ow = int(h * box_ratio), int(w * box_ratio)
        oy, ox = (h - oh) // 2, (w - ow) // 2
        
        if x.dim() == 5:
            x[:, :, :, oy:oy+oh, ox:ox+ow] = -1.0
        elif x.dim() == 4:
            x[:, :, oy:oy+oh, ox:ox+ow] = -1.0
        elif x.dim() == 3:
            x[:, oy:oy+oh, ox:ox+ow] = -1.0
        return x

    @staticmethod
    def apply_audio_degradation(audio_tensor: torch.Tensor, noise_std: float = 0.02, lowpass_factor: float = 0.8) -> torch.Tensor:
        """
        Applies audio noise and low-pass filtering simulation to mel-spectrogram or waveform tensors.
        """
        noise = torch.randn_like(audio_tensor) * noise_std
        degraded = audio_tensor + noise
        # Simple smoothing / low-pass via average pooling across time dimension if 4D or 3D
        if degraded.dim() >= 3:
            kernel_size = 3
            padding = 1
            # Apply along last dimension
            if degraded.dim() == 4:
                # (B, C, F, L)
                degraded = F.avg_pool2d(degraded, kernel_size=(1, kernel_size), stride=(1, 1), padding=(0, padding))
            elif degraded.dim() == 3:
                # (B, F, L)
                degraded = F.avg_pool1d(degraded, kernel_size=kernel_size, stride=1, padding=padding)
        return degraded

    @classmethod
    def get_degraded_suite(cls, video: torch.Tensor, audio: torch.Tensor) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Returns a dictionary of standard robustness benchmark degradations:
        - Clean
        - JPEG_90, JPEG_70, JPEG_50
        - Gaussian_Noise
        - Facial_Occlusion
        - Audio_Degraded
        - Combined_Social_Media
        """
        suite = {
            "Clean": (video, audio),
            "JPEG_90": (cls.apply_jpeg_compression(video, 90), audio),
            "JPEG_70": (cls.apply_jpeg_compression(video, 70), audio),
            "JPEG_50": (cls.apply_jpeg_compression(video, 50), audio),
            "Gaussian_Noise": (cls.apply_gaussian_noise(video, 0.04), audio),
            "Facial_Occlusion": (cls.apply_partial_occlusion(video, 0.35), audio),
            "Audio_Degraded": (video, cls.apply_audio_degradation(audio, 0.03)),
            "Combined_Social_Media": (
                cls.apply_jpeg_compression(cls.apply_gaussian_noise(video, 0.02), 60),
                cls.apply_audio_degradation(audio, 0.025)
            )
        }
        return suite
