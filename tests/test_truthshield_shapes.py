# -*- coding: utf-8 -*-
"""
TruthShield Shape & Integration Verification Test Suite
"""

import torch
import torch.nn as nn
import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.truthshield.truthshield_model import TruthShieldDetector
from src.truthshield.frequency_branch import FrequencyArtifactNet
from src.truthshield.emotion_consistency import FacialVocalEmotionConsistency
from src.truthshield.fusion_head import TruthShieldAdaptiveFusion
from src.truthshield.truthshield_model import TruthShieldDetector


def test_frequency_artifact_net():
    print("Testing FrequencyArtifactNet shapes...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = FrequencyArtifactNet(in_channels=3, embed_dim=256).to(device)
    net.eval()

    x_bcthw = torch.randn(2, 3, 8, 128, 128, device=device)
    with torch.no_grad():
        out1 = net(x_bcthw)
    assert out1.shape == (2, 256)

    x_btchw = torch.randn(2, 8, 3, 128, 128, device=device)
    with torch.no_grad():
        out2 = net(x_btchw)
    assert out2.shape == (2, 256)
    print("FrequencyArtifactNet shape verification PASSED.")


def test_facial_vocal_emotion_consistency():
    print("Testing FacialVocalEmotionConsistency shapes...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FacialVocalEmotionConsistency(visual_backbone="resnet18", pretrained=False, embed_dim=256).to(device)
    model.eval()

    v = torch.randn(2, 3, 8, 224, 224, device=device)
    a = torch.randn(2, 1, 128, 512, device=device)
    with torch.no_grad():
        embed, mismatch = model(v, a)
    assert embed.shape == (2, 256)
    assert mismatch.shape == (2, 1)
    print("FacialVocalEmotionConsistency shape verification PASSED.")


def test_truthshield_adaptive_fusion():
    print("Testing TruthShieldAdaptiveFusion shapes...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fusion = TruthShieldAdaptiveFusion(havic_dim=3072, freq_dim=256, emotion_dim=256, num_classes=1).to(device)
    fusion.eval()
    with torch.no_grad():
        logits = fusion(torch.randn(2, 3072, device=device), torch.randn(2, 256, device=device), torch.randn(2, 256, device=device))
    assert logits.shape == (2, 1)
    print("TruthShieldAdaptiveFusion shape verification PASSED.")

def test_truthshield_detector_forward_backward():
    print("Testing TruthShieldDetector forward/backward pass and checkpoint loading...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    detector = TruthShieldDetector(
        havic_finetune_path=None,
        freeze_backbone=True,
        use_frequency=True,
        use_emotion=True,
        fusion_type='gated_attention'
    ).to(device)
    detector.train()

    B = 2
    video = torch.randn(B, 3, 16, 224, 224, device=device)
    audio = torch.randn(B, 1, 1024, 128, device=device)
    targets = torch.ones(B, 1, device=device)

    outputs = detector(audio, video)
    logits = outputs['logits']
    assert logits.shape == (B, 1)

    loss = nn.BCEWithLogitsLoss()(logits, targets)
    loss.backward()

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_path = "checkpoints/test_truthshield.pth"
    torch.save(detector.state_dict(), ckpt_path)

    detector_loaded = TruthShieldDetector(
        havic_finetune_path=ckpt_path,
        freeze_backbone=True,
        use_frequency=True,
        use_emotion=True,
        fusion_type='gated_attention'
    ).to(device)
    detector_loaded.eval()

    with torch.no_grad():
        out_loaded = detector_loaded(audio, video)
    assert out_loaded['logits'].shape == (B, 1)

    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    print("TruthShieldDetector forward/backward & checkpoint loading test PASSED.")


if __name__ == '__main__':
    print("=" * 60)
    print("  TruthShield Comprehensive Shape & Integration Test Suite")
    print("=" * 60)
    test_frequency_artifact_net()
    test_facial_vocal_emotion_consistency()
    test_truthshield_adaptive_fusion()
    test_truthshield_detector_forward_backward()
    print("=" * 60)
    print("  ALL TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
