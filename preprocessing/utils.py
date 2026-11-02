import hashlib
import json
from pathlib import Path


def stable_id(*parts: str | int) -> str:
    # Create an ID that stays the same whenever the same input values are used.
    payload = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def relative_path(value: str) -> str:
    # Check a relative path and write it consistently using forward slashes.
    raise NotImplementedError


def source_path(root: Path, relative: str) -> Path:
    # Locate a file while keeping access inside the source folder, including linked files.
    raise NotImplementedError
