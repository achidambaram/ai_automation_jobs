from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Tuple
import difflib


def ensure_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def save_json(payload: dict, path: Path) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fuzzy_rank(query: str, candidates: List[str], limit: int = 10) -> List[Tuple[str, float]]:
    q = query.strip().lower()
    scored = []
    for candidate in candidates:
        c = candidate.lower()
        ratio = difflib.SequenceMatcher(None, q, c).ratio()
        if q in c:
            ratio += 0.35
        scored.append((candidate, round(min(ratio, 1.0), 4)))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:limit]
