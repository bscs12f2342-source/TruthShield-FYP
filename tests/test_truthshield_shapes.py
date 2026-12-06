# -*- coding: utf-8 -*-
"""
TruthShield Shape & Integration Verification Test Suite
-----------------------------------------------------
Tests all three core TruthShield modules:
1. FrequencyArtifactNet (src/truthshield/frequency_branch.py)
2. FacialVocalEmotionConsistency (src/truthshield/emotion_consistency.py)
3. TruthShieldAdaptiveFusion (src/truthshield/fusion_head.py)

Performs comprehensive shape assertions across layout formats, ablation combinations, and fusion modes.
"""

import torch
import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.truthshield.frequency_branch import FrequencyArtifactNet
from src.truthshield.emotion_consistency import FacialVocalEmotionConsistency
from src.truthshield.fusion_head import TruthShieldAdaptiveFusion


def test_frequency_artifact_net():
    print("Testing FrequencyArtifactNet shapes...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = FrequencyArtifactNet(in_channels=3, embed_dim=256).to(device)
    net.eval()

    x_bcthw = torch.randn(2, 3, 8, 128, 128, device=device)
    with torch.no_grad():
        out1 = net(x_bcthw)
    assert out1.shape == (2, 256), f"Expected (2, 256), got {out1.shape}"

    x_btchw = torch.randn(2, 8, 3, 128, 128, device=device)
    with torch.no_grad():
        out2 = net(x_btchw)
    assert out2.shape == (2, 256), f"Expected (2, 256), got {out2.shape}"
    print("FrequencyArtifactNet shape verification PASSED.")


def test_facial_vocal_emotion_consistency():
    print("Testing FacialVocalEmotionConsistency shapes...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FacialVocalEmotionConsistency(visual_backbone="resnet18", pretrained=False, embed_dim=256).to(device)
    model.eval()

    video_bcthw = torch.randn(2, 3, 8, 224, 224, device=device)
    video_btchw = torch.randn(2, 8, 3, 224, 224, device=device)
    audio_4d = torch.randn(2, 1, 128, 512, device=device)
    audio_3d = torch.randn(2, 128, 512, device=device)

    combos = [
        (video_bcthw, audio_4d),
        (video_btchw, audio_4d),
        (video_bcthw, audio_3d),
        (video_btchw, audio_3d),
    ]

    for i, (v, a) in enumerate(combos):
        with torch.no_grad():
            embed, mismatch = model(v, a)
        assert embed.shape == (2, 256), f"Combo {i} embed shape mismatch: {embed.shape}"
        assert mismatch.shape == (2, 1), f"Combo {i} mismatch shape mismatch: {mismatch.shape}"
    print("FacialVocalEmotionConsistency shape verification PASSED.")


def test_truthshield_adaptive_fusion():
    print("Testing TruthShieldAdaptiveFusion shapes across ablations and fusion types...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    batch_size = 4
    havic_feat = torch.randn(batch_size, 3072, device=device)
    freq_feat = torch.randn(batch_size, 256, device=device)
    emotion_feat = torch.randn(batch_size, 256, device=device)

    fusion_modes = ['gated_attention', 'transformer', 'concat_mlp']
    ablation_combos = [(True, True), (True, False), (False, True), (False, False)]

    for mode in fusion_modes:
        for use_f, use_e in ablation_combos:
            fusion_model = TruthShieldAdaptiveFusion(
                havic_dim=3072, freq_dim=256, emotion_dim=256, num_classes=1,
                use_frequency=use_f, use_emotion=use_e, fusion_type=mode
            ).to(device)
            fusion_model.eval()

            with torch.no_grad():
                logits = fusion_model(
                    havic_feat=havic_feat,
                    freq_feat=freq_feat if use_f else None,
                    emotion_feat=emotion_feat if use_e else None
                )
            assert logits.shape == (batch_size, 1), f"Mode {mode}, use_frequency={use_f}, use_emotion={use_e} failed shape: {logits.shape}"
    print("TruthShieldAdaptiveFusion shape verification PASSED.")


def run_full_integration_pipeline():
    print("Running Full TruthShield Pipeline Integration Test...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    freq_net = FrequencyArtifactNet().to(device)
    emotion_net = FacialVocalEmotionConsistency().to(device)
    fusion_head = TruthShieldAdaptiveFusion(use_frequency=True, use_emotion=True, fusion_type='gated_attention').to(device)

    freq_net.eval()
    emotion_net.eval()
    fusion_head.eval()

    batch_size = 2
    video = torch.randn(batch_size, 3, 8, 224, 224, device=device)
    audio = torch.randn(batch_size, 1, 128, 512, device=device)
    havic_baseline = torch.randn(batch_size, 3072, device=device)

    with torch.no_grad():
        f_feat = freq_net(video)
        e_feat, _ = emotion_net(video, audio)
        logits = fusion_head(havic_feat=havic_baseline, freq_feat=f_feat, emotion_feat=e_feat)

    assert logits.shape == (batch_size, 1), f"Pipeline integration failed output shape: {logits.shape}"
    print("Full TruthShield Pipeline Integration Test PASSED successfully!")


if __name__ == '__main__':
    print("=" * 60)
    print("  TruthShield Comprehensive Shape & Integration Test Suite")
    print("=" * 60)
    test_frequency_artifact_net()
    test_facial_vocal_emotion_consistency()
    test_truthshield_adaptive_fusion()
    run_full_integration_pipeline()
    print("=" * 60)
    print("  ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
