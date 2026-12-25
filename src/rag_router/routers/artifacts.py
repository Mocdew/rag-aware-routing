"""Save and load trained routers as a joblib model plus readable JSON metadata.

joblib files execute code when loaded, so only load models that you trained yourself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import sklearn

DEFAULT_MODELS_DIR = Path("data/models")


def save_artifact(directory: Path, name: str, state: dict[str, Any], metadata: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.joblib"
    joblib.dump(state, path)
    meta = {"name": name, "sklearn_version": sklearn.__version__, **metadata}
    (directory / f"{name}.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return path


def load_artifact(directory: Path, name: str) -> tuple[dict[str, Any], dict]:
    path, meta_path = directory / f"{name}.joblib", directory / f"{name}.json"
    if not (path.exists() and meta_path.exists()):
        raise FileNotFoundError(
            f"No trained model '{name}' in '{directory}'. Run `rag-router train` first."
        )
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(
            f"'{name}' was trained with scikit-learn {metadata['sklearn_version']} but "
            f"{sklearn.__version__} is installed. Run `rag-router train` again."
        )
    return joblib.load(path), metadata
