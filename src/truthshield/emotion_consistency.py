# -*- coding: utf-8 -*-
"""
Facial-Vocal Emotion Consistency Module for TruthShield
-------------------------------------------------------
Implements FacialVocalEmotionConsistency(nn.Module) to evaluate cross-modal
emotion alignment between aligned face video frames and audio mel-spectrograms:
1. Auto-detected tensor layouts for video: (B, C, T, H, W) or (B, T, C, H, W)
2. Auto-detected tensor layouts for audio: (B, 1, F, L) or (B, F, L) (with F=128 mel bins matching AudioMAE)
3. Lightweight frame-level visual expression encoder (with optional timm backbone, pretrained=False by default)
4. Temporal vocal prosody/emotion encoder over mel-spectrogram frames
5. Cross-modal emotion alignment features: frame-wise cosine similarity, L1 difference, Hadamard product,
   and temporal emotion-shift variance, projecting into a 256-dim embedding (B, 256) and scalar mismatch score (B, 1).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False


class FacialVocalEmotionConsistency(nn.Module):
    def __init__(self, visual_backbone: str = "resnet18", pretrained: bool = False, embed_dim: int = 256, feature_dim: int = 128):
        super().__init__()
        self.embed_dim = embed_dim
        self.feature_dim = feature_dim

        if _HAS_TIMM:
            try:
                self.visual_encoder = timm.create_model(visual_backbone, pretrained=pretrained, num_classes=0)
                with torch.no_grad():
                    v_dim = self.visual_encoder(torch.zeros(1, 3, 224, 224)).shape[-1]
            except Exception:
                self.visual_encoder = None
        else:
            self.visual_encoder = None

        if self.visual_encoder is None:
            self.visual_encoder = nn.Sequential(
                nn.Conv2d(3, 32, 3, 2, 1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
                nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                nn.Conv2d(64, feature_dim, 3, 2, 1), nn.BatchNorm2d(feature_dim), nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()
            )
            v_dim = feature_dim

        self.visual_proj = nn.Linear(v_dim, feature_dim)

        self.audio_encoder = nn.Sequential(
            nn.Conv2d(1, 32, (3, 3), (2, 2), (1, 1)), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, (3, 3), (2, 2), (1, 1)), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, feature_dim, (3, 3), (2, 2), (1, 1)), nn.BatchNorm2d(feature_dim), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, None))
        )
        self.audio_proj = nn.Linear(feature_dim, feature_dim)

        combined_feat_dim = 1 + feature_dim * 3
        self.consistency_head = nn.Sequential(
            nn.Linear(combined_feat_dim, 256), nn.LayerNorm(256), nn.ReLU(inplace=True),
            nn.Dropout(0.1), nn.Linear(256, embed_dim)
        )
        self.mismatch_head = nn.Sequential(
            nn.Linear(combined_feat_dim, 64), nn.ReLU(inplace=True), nn.Linear(64, 1)
        )

    def _detect_and_permute_video(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 5:
            raise ValueError(f"Expected 5D video tensor, got dim={x.dim()} shape {x.shape}")
        b, dim1, dim2, h, w = x.shape
        if dim1 > 4 and dim2 in {1, 3, 4}:
            x = x.permute(0, 2, 1, 3, 4).contiguous()
        elif dim2 <= 4 and dim1 > 4:
            x = x.permute(0, 2, 1, 3, 4).contiguous()
        return x

    def _detect_and_permute_audio(self, audio: torch.Tensor) -> torch.Tensor:
        if audio.dim() == 3:
            audio = audio.unsqueeze(1)
        if audio.dim() != 4:
            raise ValueError(f"Expected 3D/4D audio tensor, got dim={audio.dim()} shape {audio.shape}")
        return audio

    def forward(self, video: torch.Tensor, audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        video = self._detect_and_permute_video(video)
        audio = self._detect_and_permute_audio(audio)
        b, c, t, h, w = video.shape

        v_feats = self.visual_proj(self.visual_encoder(video.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)))
        v_feats = v_feats.view(b, t, self.feature_dim)

        a_encoded = self.audio_encoder(audio).squeeze(2).permute(0, 2, 1)
        if a_encoded.shape[1] != t:
            a_encoded = F.interpolate(a_encoded.permute(0, 2, 1), size=t, mode='linear', align_corners=False).permute(0, 2, 1)
        a_feats = self.audio_proj(a_encoded)

        cos_sim = F.cosine_similarity(v_feats, a_feats, dim=-1, eps=1e-6).unsqueeze(-1)
        l1_diff = torch.abs(v_feats - a_feats)
        hadamard = v_feats * a_feats
        shift_feat = (torch.var(v_feats, dim=1, keepdim=True).expand(-1, t, -1) + torch.var(a_feats, dim=1, keepdim=True).expand(-1, t, -1)) / 2.0

        alignment_features = torch.cat([cos_sim, l1_diff, hadamard, shift_feat], dim=-1).mean(dim=1)
        return self.consistency_head(alignment_features), self.mismatch_head(alignment_features)


if __name__ == "__main__":
    print("Running FacialVocalEmotionConsistency self-test...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = FacialVocalEmotionConsistency(visual_backbone="resnet18", pretrained=False, embed_dim=256).to(device)
    model.eval()

    # Test 1: Video (B, C, T, H, W) and Audio (B, 1, F, L)
    v1 = torch.randn(2, 3, 16, 128, 128, device=device)
    a1 = torch.randn(2, 1, 128, 64, device=device)
    embed1, score1 = model(v1, a1)
    print(f"Test 1 -> Embedding shape: {embed1.shape}, Score shape: {score1.shape}")
    assert embed1.shape == (2, 256), f"Expected (2, 256), got {embed1.shape}"
    assert score1.shape == (2, 1), f"Expected (2, 1), got {score1.shape}"

    # Test 2: Video (B, T, C, H, W) and Audio (B, F, L)
    v2 = torch.randn(2, 16, 3, 128, 128, device=device)
    a2 = torch.randn(2, 128, 64, device=device)
    embed2, score2 = model(v2, a2)
    print(f"Test 2 -> Embedding shape: {embed2.shape}, Score shape: {score2.shape}")
    assert embed2.shape == (2, 256), f"Expected (2, 256), got {embed2.shape}"
    assert score2.shape == (2, 1), f"Expected (2, 1), got {score2.shape}"

    print("FacialVocalEmotionConsistency self-test passed successfully!")
