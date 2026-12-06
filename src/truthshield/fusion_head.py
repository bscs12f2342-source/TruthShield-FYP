# -*- coding: utf-8 -*-
"""
TruthShield Adaptive Fusion Head Module
---------------------------------------
Implements TruthShieldAdaptiveFusion(nn.Module) to fuse HAVIC's baseline
audio-visual coherence vector (havic_feat: (B, 3072)), optional frequency
artifact embedding (freq_feat: (B, 256)), and optional emotion-consistency
embedding (emotion_feat: (B, 256)).

Supports ablation flags:
- use_frequency: bool = True
- use_emotion: bool = True
- fusion_type: str = 'gated_attention' ('gated_attention', 'transformer', or 'concat_mlp')

Includes a residual skip connection from HAVIC's baseline projection so performance
starts cleanly at HAVIC's baseline and improves with the added branches, outputting
binary classification logits (B, 1) or (B, 2) (configurable num_classes).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TruthShieldAdaptiveFusion(nn.Module):
    """
    TruthShieldAdaptiveFusion:
    Fuses HAVIC's baseline feature (B, 3072), frequency artifact embedding (B, 256),
    and facial-vocal emotion consistency embedding (B, 256) via Gated Attention,
    Transformer Cross-Attention, or Concatenation MLP with residual baseline skip connections.
    """
    def __init__(
        self,
        havic_dim: int = 3072,
        freq_dim: int = 256,
        emotion_dim: int = 256,
        hidden_dim: int = 512,
        num_classes: int = 1,
        use_frequency: bool = True,
        use_emotion: bool = True,
        fusion_type: str = 'gated_attention',
        dropout: float = 0.1,
    ):
        super().__init__()
        self.havic_dim = havic_dim
        self.freq_dim = freq_dim
        self.emotion_dim = emotion_dim
        self.use_frequency = use_frequency
        self.use_emotion = use_emotion
        self.fusion_type = fusion_type.lower()
        self.num_classes = num_classes

        if self.fusion_type not in {'gated_attention', 'transformer', 'concat_mlp'}:
            raise ValueError(f"Unknown fusion_type '{fusion_type}'. Choose from 'gated_attention', 'transformer', 'concat_mlp'.")

        self.baseline_proj = nn.Sequential(
            nn.Linear(havic_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.baseline_classifier = nn.Linear(hidden_dim, num_classes)

        if self.use_frequency:
            self.freq_proj = nn.Sequential(
                nn.Linear(freq_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )

        if self.use_emotion:
            self.emotion_proj = nn.Sequential(
                nn.Linear(emotion_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )

        if self.fusion_type == 'gated_attention':
            if self.use_frequency:
                self.freq_gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
            if self.use_emotion:
                self.emotion_gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
            self.fusion_combiner = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )

        elif self.fusion_type == 'transformer':
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=4, dim_feedforward=hidden_dim * 2,
                dropout=dropout, activation='relu', batch_first=True
            )
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
            self.fusion_combiner = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )

        elif self.fusion_type == 'concat_mlp':
            active_branches = 1
            if self.use_frequency: active_branches += 1
            if self.use_emotion: active_branches += 1

            self.concat_fusion = nn.Sequential(
                nn.Linear(hidden_dim * active_branches, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True)
            )

        self.delta_classifier = nn.Linear(hidden_dim, num_classes)
        self.residual_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        havic_feat: torch.Tensor,
        freq_feat: torch.Tensor | None = None,
        emotion_feat: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if havic_feat.dim() != 2 or havic_feat.shape[1] != self.havic_dim:
            raise ValueError(f"Expected havic_feat shape (B, {self.havic_dim}), got {havic_feat.shape}")

        base_h = self.baseline_proj(havic_feat)
        baseline_logits = self.baseline_classifier(base_h)

        use_freq = self.use_frequency and (freq_feat is not None)
        use_emo = self.use_emotion and (emotion_feat is not None)

        f_h = self.freq_proj(freq_feat) if (use_freq and freq_feat is not None) else None
        e_h = self.emotion_proj(emotion_feat) if (use_emo and emotion_feat is not None) else None

        if self.fusion_type == 'gated_attention':
            fused = base_h
            if use_freq and f_h is not None:
                gate_f = self.freq_gate(torch.cat([fused, f_h], dim=-1))
                fused = fused + gate_f * f_h
            if use_emo and e_h is not None:
                gate_e = self.emotion_gate(torch.cat([fused, e_h], dim=-1))
                fused = fused + gate_e * e_h
            fused = self.fusion_combiner(fused)

        elif self.fusion_type == 'transformer':
            seq_list = [base_h.unsqueeze(1)]
            if use_freq and f_h is not None:
                seq_list.append(f_h.unsqueeze(1))
            if use_emo and e_h is not None:
                seq_list.append(e_h.unsqueeze(1))
            
            token_seq = torch.cat(seq_list, dim=1)
            transformed = self.transformer_encoder(token_seq)
            fused = self.fusion_combiner(transformed.mean(dim=1))

        elif self.fusion_type == 'concat_mlp':
            concat_list = [base_h]
            if use_freq and f_h is not None:
                concat_list.append(f_h)
            if use_emo and e_h is not None:
                concat_list.append(e_h)
            
            fused = self.concat_fusion(torch.cat(concat_list, dim=-1))

        delta_logits = self.delta_classifier(fused)
        return baseline_logits + self.residual_scale * delta_logits


if __name__ == '__main__':
    print("Running TruthShieldAdaptiveFusion self-test...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    batch_size = 4
    havic_dummy = torch.randn(batch_size, 3072, device=device)
    freq_dummy = torch.randn(batch_size, 256, device=device)
    emotion_dummy = torch.randn(batch_size, 256, device=device)

    fusion_modes = ['gated_attention', 'transformer', 'concat_mlp']
    ablation_combos = [(True, True), (True, False), (False, True), (False, False)]

    for mode in fusion_modes:
        for use_f, use_e in ablation_combos:
            model = TruthShieldAdaptiveFusion(
                use_frequency=use_f, use_emotion=use_e, fusion_type=mode, num_classes=1
            ).to(device)
            model.eval()

            with torch.no_grad():
                out = model(
                    havic_feat=havic_dummy,
                    freq_feat=freq_dummy if use_f else None,
                    emotion_feat=emotion_dummy if use_e else None
                )
            assert out.shape == (batch_size, 1), f"Failed for mode={mode}, use_frequency={use_f}, use_emotion={use_e}, shape={out.shape}"
            print(f"PASSED: fusion_type={mode:15s} | use_freq={str(use_f):5s} | use_emotion={str(use_e):5s} | Output shape: {out.shape}")

    print("All TruthShieldAdaptiveFusion self-tests passed successfully!")
