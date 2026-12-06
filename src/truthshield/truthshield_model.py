# -*- coding: utf-8 -*-
"""
TruthShield Detector Model
---------------------------
Wraps HAVIC's pretrained backbone (AudioMAE + MARLIN + AVIM) to extract
HAVIC's 3,072-dim audio-visual coherence vector without altering original
HAVIC layer names. Passes raw face video frames and audio mel-spectrogram into
FrequencyArtifactNet and FacialVocalEmotionConsistency, then fuses all
representations via TruthShieldAdaptiveFusion.
"""

import os
import sys
import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, Any, List

_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_SRC_DIR = os.path.dirname(_CURRENT_DIR)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from models.HAVIC import HAVIC_FT
from truthshield.frequency_branch import FrequencyArtifactNet
from truthshield.emotion_consistency import FacialVocalEmotionConsistency
from truthshield.fusion_head import TruthShieldAdaptiveFusion


class TruthShieldDetector(nn.Module):
    def __init__(
        self,
        havic_finetune_path: Optional[str] = None,
        freeze_backbone: bool = True,
        use_frequency: bool = True,
        use_emotion: bool = True,
        fusion_type: str = 'gated_attention',
        freq_embed_dim: int = 256,
        emotion_embed_dim: int = 256,
        num_classes: int = 1,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.freeze_backbone = freeze_backbone
        self.use_frequency = use_frequency
        self.use_emotion = use_emotion
        self.fusion_type = fusion_type

        self.havic_backbone = HAVIC_FT()

        if havic_finetune_path is not None and os.path.exists(havic_finetune_path):
            print(f"Loading HAVIC backbone weights from {havic_finetune_path} ...")
            sd = torch.load(havic_finetune_path, map_location='cpu')
            missing, unexpected = self.havic_backbone.load_state_dict(sd, strict=False)
            print(f"Loaded HAVIC weights. Missing: {len(missing)}, Unexpected: {len(unexpected)}")

    def extract_havic_features(self, audio: torch.Tensor, video: torch.Tensor) -> torch.Tensor:
        video_3, video_6, video_9, video_12 = self.havic_backbone.visual_encoder(video)
        audio_3, audio_6, audio_9, audio_12 = self.havic_backbone.audio_encoder(audio)

        video_cls_tokens_3, video_3 = self.havic_backbone.split_cls_patch_tokens(video_3, n_segments=8)
        video_cls_tokens_6, video_6 = self.havic_backbone.split_cls_patch_tokens(video_6, n_segments=8)
        video_cls_tokens_9, video_9 = self.havic_backbone.split_cls_patch_tokens(video_9, n_segments=8)
        video_cls_tokens_12, video_12 = self.havic_backbone.split_cls_patch_tokens(video_12, n_segments=8)

        audio_cls_tokens_3, audio_3 = self.havic_backbone.split_cls_patch_tokens(audio_3, n_segments=8)
        audio_cls_tokens_6, audio_6 = self.havic_backbone.split_cls_patch_tokens(audio_6, n_segments=8)
        audio_cls_tokens_9, audio_9 = self.havic_backbone.split_cls_patch_tokens(audio_9, n_segments=8)
        audio_cls_tokens_12, audio_12 = self.havic_backbone.split_cls_patch_tokens(audio_12, n_segments=8)

        video_cls_tokens_12 = video_cls_tokens_12.unsqueeze(dim=2)
        audio_cls_tokens_12 = audio_cls_tokens_12.unsqueeze(dim=2)

        video_inter, audio_inter = self.havic_backbone.AudioVisualInteractionModule(
            video_12, audio_12,
            video_cls_tokens=video_cls_tokens_12,
            audio_cls_tokens=audio_cls_tokens_12
        )

        _, video_inter = self.havic_backbone.split_cls_patch_tokens(video_inter, n_segments=8)
        _, audio_inter = self.havic_backbone.split_cls_patch_tokens(audio_inter, n_segments=8)

        aggregated_audio_3 = self.havic_backbone.AudioTokenReducer_3(audio_3)
        aggregated_audio_6 = self.havic_backbone.AudioTokenReducer_6(audio_6)
        aggregated_audio_9 = self.havic_backbone.AudioTokenReducer_9(audio_9)
        aggregated_audio_12 = self.havic_backbone.AudioTokenReducer_12(audio_12)
        aggregated_video_inter = self.havic_backbone.VisualTokenReducer_AVI(video_inter)

        aggregated_video_3 = self.havic_backbone.VisualTokenReducer_3(video_3)
        aggregated_video_6 = self.havic_backbone.VisualTokenReducer_6(video_6)
        aggregated_video_9 = self.havic_backbone.VisualTokenReducer_9(video_9)
        aggregated_video_12 = self.havic_backbone.VisualTokenReducer_12(video_12)
        aggregated_audio_inter = self.havic_backbone.AudioTokenReducer_AVI(audio_inter)

        audio_feats = torch.stack([
            aggregated_audio_3,
            aggregated_audio_6,
            aggregated_audio_9,
            aggregated_audio_12,
        ], dim=1)

        video_feats = torch.stack([
            aggregated_video_3,
            aggregated_video_6,
            aggregated_video_9,
            aggregated_video_12,
        ], dim=1)

        aggregated_audio_feats = self.havic_backbone.pool_a(audio_feats)
        aggregated_video_feats = self.havic_backbone.pool_v(video_feats)

        final_feat = torch.cat([
            aggregated_audio_feats,
            aggregated_video_feats,
            aggregated_audio_inter,
            aggregated_video_inter
        ], dim=1)

        return final_feat

    def forward(
        self,
        audio: torch.Tensor,
        video: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        havic_feat = self.extract_havic_features(audio, video)

        freq_feat = None
        if self.use_frequency and self.truthshield_freq is not None:
            freq_feat = self.truthshield_freq(video)

        emotion_feat = None
        emotion_mismatch = None
        if self.use_emotion and self.truthshield_emotion is not None:
            emotion_feat, emotion_mismatch = self.truthshield_emotion(video, audio)

        logits = self.truthshield_fusion(
            havic_feat=havic_feat,
            freq_feat=freq_feat,
            emotion_feat=emotion_feat
        )
        probs = torch.sigmoid(logits)

        return {
            'logits': logits,
            'probs': probs,
            'havic_feat': havic_feat,
            'freq_feat': freq_feat,
            'emotion_feat': emotion_feat,
            'emotion_mismatch': emotion_mismatch,
        }

    def get_trainable_params(self) -> List[torch.nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    @property
    def ablation_config(self) -> Dict[str, Any]:
        return {
            'use_frequency': self.use_frequency,
            'use_emotion': self.use_emotion,
            'fusion_type': self.fusion_type,
            'freeze_backbone': self.freeze_backbone,
        }

        if self.freeze_backbone:
            for name, param in self.havic_backbone.named_parameters():
                if not any(kw in name for kw in ['classifier', 'pool_v', 'pool_a', 'AudioTokenReducer', 'VisualTokenReducer']):
                    param.requires_grad = False
            print("HAVIC backbone frozen (except classifier/reducer/pooling heads).")

        self.truthshield_freq = FrequencyArtifactNet(
            in_channels=3,
            embed_dim=freq_embed_dim
        ) if use_frequency else None

        self.truthshield_emotion = FacialVocalEmotionConsistency(
            visual_backbone="resnet18",
            pretrained=False,
            embed_dim=emotion_embed_dim
        ) if use_emotion else None

        self.truthshield_fusion = TruthShieldAdaptiveFusion(
            havic_dim=3072,
            freq_dim=freq_embed_dim,
            emotion_dim=emotion_embed_dim,
            num_classes=num_classes,
            use_frequency=use_frequency,
            use_emotion=use_emotion,
            fusion_type=fusion_type,
            dropout_rate=dropout_rate
        )
