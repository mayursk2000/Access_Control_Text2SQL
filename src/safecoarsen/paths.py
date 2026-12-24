"""Resolve repository assets independently of the caller's working directory."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"
load_dotenv(ENV_FILE)

DATA_DIR = Path(os.environ.get("SAFECOARSEN_DATA_DIR", PROJECT_ROOT / "data")).resolve()
REPORT_DIR = PROJECT_ROOT / "docs" / "reports"
IMAGE_DIR = PROJECT_ROOT / "docs" / "images"
