"""Static styles and an interactive, credential-free architecture illustration."""

import json
from pathlib import Path

ASSETS = Path(__file__).with_name("assets")


def stylesheet() -> str:
    return (ASSETS / "product.css").read_text(encoding="utf-8")


def architecture_html(policy: str, threshold: int) -> str:
    config = json.dumps({"policy": policy, "threshold": threshold})
    return (ASSETS / "architecture.html").read_text(encoding="utf-8").replace("__APP_CONFIG__", config)
