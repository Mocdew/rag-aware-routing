"""Small helpers for reading and writing JSONL files of Pydantic models."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)


def read_jsonl(
    path: Path | str, model: type[M], *, skip_partial_tail: bool = False
) -> list[M]:
    """Read models from `path` (empty list if missing).

    With `skip_partial_tail`, an unparsable final line (from an interrupted append) is ignored.
    """
    file = Path(path)
    if not file.exists():
        return []
    # Not splitlines(): it also breaks on characters that JSON leaves unescaped, such as U+2028
    lines = [ln for ln in file.read_text(encoding="utf-8").split("\n") if ln.strip()]
    rows: list[M] = []
    for idx, line in enumerate(lines):
        try:
            rows.append(model.model_validate_json(line))
        except ValidationError:
            if skip_partial_tail and idx == len(lines) - 1:
                break
            raise
    return rows


def write_jsonl(path: Path | str, rows: Iterable[BaseModel]) -> None:
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text("".join(r.model_dump_json() + "\n" for r in rows), encoding="utf-8")


def append_jsonl(path: Path | str, row: BaseModel) -> None:
    """Append one row, first dropping any partial line left behind by an interrupted run."""
    file = Path(path)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a+b") as fh:
        size = fh.seek(0, 2)
        if size:
            fh.seek(size - 1)
            if fh.read(1) != b"\n":
                fh.seek(0)
                fh.truncate(fh.read().rfind(b"\n") + 1)
                fh.seek(0, 2)
        fh.write(row.model_dump_json().encode("utf-8") + b"\n")
        fh.flush()
