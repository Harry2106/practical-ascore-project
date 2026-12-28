"""Project folders and settings.

    from ascore.config import CFG, RAW, PROCESSED
"""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics"


def load_config():
    """Read config.yaml, then let local.yaml replace any top-level setting."""
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    local = ROOT / "configs" / "local.yaml"
    if local.exists():
        cfg.update(yaml.safe_load(local.read_text(encoding="utf-8")) or {})
    return cfg


CFG = load_config()
RAW = (ROOT / CFG["raw_dir"]).resolve()
