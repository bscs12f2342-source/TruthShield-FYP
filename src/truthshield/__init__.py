# -*- coding: utf-8 -*-
"""
TruthShield Package
-------------------
Clean separation of TruthShield evaluation & augmentation modules
from the original HAVIC codebase.
"""

from .config import (
    HF_DATASET_NAME,
    HF_DATASET_SPLIT,
    REQUIRED_COLUMNS,
    DEFAULT_FINETUNE_PATH,
    OUTPUT_DIR,
    TEMP_DIR,
    METRICS_OUTPUT_JSON,
    METRICS_OUTPUT_CSV,
)

__version__ = "0.1.0"
__all__ = [
    "HF_DATASET_NAME",
    "HF_DATASET_SPLIT",
    "REQUIRED_COLUMNS",
    "DEFAULT_FINETUNE_PATH",
    "OUTPUT_DIR",
    "TEMP_DIR",
    "METRICS_OUTPUT_JSON",
    "METRICS_OUTPUT_CSV",
]