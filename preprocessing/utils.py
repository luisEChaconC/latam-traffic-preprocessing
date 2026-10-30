import json, hashlib
from pathlib import Path


def stable_id(*parts: str | int) -> str:
    # Create an ID that stays the same whenever the same input values are used.
    if not parts:
        raise ValueError("Provide at least one value")

    for value in parts:
        if type(value) not in (int, str):
            raise TypeError("Values must be integer or string")

        if value == "":
            raise ValueError("Values must not be empty")

    json_parts = json.dumps(parts, ensure_ascii=False, separators=(',', ':'))
    encoded_parts = json_parts.encode("utf-8")
    digest = hashlib.sha256(encoded_parts).hexdigest()

    return digest


def normalize_relative_path(value: str) -> str:
    # Check a relative path and write it consistently using forward slashes.
    raise NotImplementedError


def source_path(root: Path, relative: str) -> Path:
    # Locate a file while keeping access inside the source folder, including linked files.
    raise NotImplementedError
