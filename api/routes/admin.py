"""Read-only admin endpoints: evaluation runs for the dashboard."""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/eval", tags=["eval"])

RESULTS_DIR = Path(__file__).resolve().parents[2] / "eval" / "results"


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@router.get("/runs")
def list_runs() -> list[dict]:
    """One row per saved eval run (newest first): name, config and summary metrics."""
    runs = []
    for f in sorted(RESULTS_DIR.glob("*.json"), reverse=True):
        data = _load(f)
        if not data or "summary" not in data:
            continue
        runs.append(
            {
                "id": f.stem,
                "run": data.get("run", f.stem),
                "created": f.stem.split("_", 1)[0],
                "config": data.get("config", {}),
                "summary": data["summary"],
            }
        )
    return runs


@router.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    """A full run, including one row per question."""
    path = RESULTS_DIR / f"{run_id}.json"
    if path.parent != RESULTS_DIR or not path.exists():  # no path traversal
        raise HTTPException(404, "run not found")
    data = _load(path)
    if data is None:
        raise HTTPException(500, "run file unreadable")
    return data
