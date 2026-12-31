"""Where things are: project folders and settings.

Example
    from ascore.config import CFG, RAW
    CFG["seed"]          -> 42
    CFG["columns"]["id"] -> "SK_ID_CURR"
"""
from pathlib import Path

import yaml

# This file is in src/ascore/, so the project folder is 2 levels above it
ROOT = Path(__file__).resolve().parents[2]

PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"
METRICS = ROOT / "reports" / "metrics"


def read_yaml(path):
    """Read one settings file. An empty file gives an empty dictionary."""
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text) or {}


def load_config():
    """Read config.yaml. If local.yaml exists, its settings win."""
    settings = read_yaml(ROOT / "configs" / "config.yaml")

    local_file = ROOT / "configs" / "local.yaml"
    if local_file.exists():
        settings.update(read_yaml(local_file))

    return settings


CFG = load_config()
RAW = (ROOT / CFG["raw_dir"]).resolve()
