# -*- coding: utf-8 -*-
"""
TruthShield Explainability & Degradations CPU Smoke Test
--------------------------------------------------------
Tests dummy tensors through TruthShieldDetector, TruthShieldExplainer,
and TruthShieldDegradations, saving a sample explanation PNG to results/test_explanation.png
and verifying zero errors.
"""

import os
import torch
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from truthshield.truthshield_model import TruthShieldDetector
from truthshield.explainability import TruthShieldExplainer
from truthshield.degradations import TruthShieldDegradations


def test_explainability_and_degradations_smoke():
    print("Running TruthShield Explainability & Degradations CPU Smoke Test...")
    device = torch.device('cpu')

    # 1. Instantiate model
    model = TruthShieldDetector(
        use_frequency=True,
        use_emotion=True,
        fusion_type='gated_attention'
    ).to(device)
    model.eval()

    # 2. Create dummy tensors (B=2, C=3, T=16, H=224, W=224 for video; B=2, 1024, 128 for audio)
    video = torch.randn(2, 3, 16, 224, 224, device=device)
    audio = torch.randn(2, 1024, 128, device=device)

    # 3. Test model forward pass
    with torch.no_grad():
        out = model(audio, video)
    assert 'logits' in out and 'probs' in out
    print(f"Model forward pass successful. Output probabilities: {out['probs'].detach().cpu().numpy()}")

    # 4. Test degradations suite
    suite = TruthShieldDegradations.get_degraded_suite(video, audio)
    assert len(suite) >= 8
    print(f"Degradations suite generated {len(suite)} robustness profiles successfully.")

    # Test individual degradations
    jpeg_vid = TruthShieldDegradations.apply_jpeg_compression(video, quality=70)
    assert jpeg_vid.shape == video.shape

    noise_vid = TruthShieldDegradations.apply_gaussian_noise(video, std=0.03)
    assert noise_vid.shape == video.shape

    occl_vid = TruthShieldDegradations.apply_partial_occlusion(video, box_ratio=0.3)
    assert occl_vid.shape == video.shape

    deg_aud = TruthShieldDegradations.apply_audio_degradation(audio, noise_std=0.02)
    assert deg_aud.shape == audio.shape

    # 5. Test explainability figure generation
    results_dir = PROJECT_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    test_png_path = str(results_dir / "test_explanation.png")

    explainer = TruthShieldExplainer(model)
    saved_path = explainer.generate_explanation_figure(
        video=video[0:1],
        audio=audio[0:1],
        save_path=test_png_path,
        title="TruthShield Smoke Test Explanation Figure"
    )

    assert os.path.exists(saved_path), f"Expected explanation figure at {saved_path}"
    print(f"Explanation figure successfully saved and verified at: {saved_path}")
    print("TruthShield Explainability & Degradations CPU Smoke Test PASSED!")


if __name__ == "__main__":
    test_explainability_and_degradations_smoke()
