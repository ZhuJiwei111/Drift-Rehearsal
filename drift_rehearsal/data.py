"""Portable task loading and generated-image layout."""
from __future__ import annotations
import json
from pathlib import Path
PACKAGE_ROOT = Path(__file__).resolve().parent.parent

def load_tasks(benchmark, *, tasks_file=None):
    root = Path(benchmark).resolve()
    path = root / (tasks_file or "tasks.jsonl")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Task file must be inside the benchmark directory")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or len({row["index"] for row in rows}) != len(rows):
        raise ValueError("Tasks must have unique indices")
    for row in rows:
        source = root / row["image"]
        if not source.is_file() or not source.resolve().is_relative_to(root):
            raise ValueError("Source image is missing or outside benchmark: " + row["image"])
        if not row["context"] or not all(isinstance(p, str) and p for p in row["context"]):
            raise ValueError("Invalid instruction chain")

    return rows

def select_tasks(rows, indices):
    if indices is None:
        return rows
    indices = set(indices)
    result = [row for row in rows if row["index"] in indices]
    if len(result) != len(indices):
        raise ValueError("Unknown task index")
    return result

def turn_paths(outputs, index, count):
    paths = [Path(outputs) / str(index) / f"turn{k}.png" for k in range(1, count + 1)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing generated images: " + ", ".join(missing))
    return paths

def load_color_reference_plan(benchmark, tasks):
    """Load the required fixed plan and validate the selected task coverage."""
    path = Path(benchmark) / "delta_reference.json"
    if not path.is_file():
        raise FileNotFoundError("Required fixed color reference plan is missing: " + str(path))
    document = json.loads(path.read_text())
    chains = document.get("chains") if isinstance(document, dict) else None
    if not isinstance(chains, dict):
        raise ValueError("Fixed color reference plan must contain a chains object: " + str(path))
    for task in tasks:
        key = str(task["index"])
        rows = chains.get(key)
        if not isinstance(rows, list) or len(rows) != len(task["context"]):
            raise ValueError(f"Fixed color reference plan has missing/incomplete task {key}: {path}")
        for turn, row in enumerate(rows, 1):
            if not isinstance(row, dict) or row.get("state") not in ("NA_RESET", "DESCRIPTIVE"):
                raise ValueError(f"Invalid fixed color reference state for task {key}, turn {turn}: {path}")
            reference = row.get("reference_turn")
            if type(reference) is not int or not 0 <= reference < turn:
                raise ValueError(f"Invalid fixed color reference turn for task {key}, turn {turn}: {path}")
    return chains
