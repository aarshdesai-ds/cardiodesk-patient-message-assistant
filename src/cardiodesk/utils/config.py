from pathlib import Path

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[3] / "config.yaml"


def load_config(path=CONFIG_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


config = load_config()
