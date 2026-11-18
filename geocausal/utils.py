from __future__ import annotations
import json
import random
import csv
from pathlib import Path
from typing import Any
import numpy as np
import torch


def set_seed(seed: int) -> None:

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_device(name: str) -> torch.device:

    if name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and (not torch.cuda.is_available()):
        raise RuntimeError(
            "CUDA was requested but is unavailable; use --device cpu or --device auto."
        )
    return device


def ensure_dir(path: str | Path) -> Path:

    result = Path(path)
    result.mkdir(parents=True, exist_ok=True)
    return result


def _jsonable(value: Any) -> Any:

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for (key, item) in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def save_json(value: Any, path: str | Path) -> None:

    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as stream:
        json.dump(
            _jsonable(value), stream, indent=2, ensure_ascii=False, sort_keys=True
        )


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
