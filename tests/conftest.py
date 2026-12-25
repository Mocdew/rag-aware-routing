"""Keep the suite offline: no inherited credentials, no parent `.env`, no network sockets."""

from __future__ import annotations

import os
import socket

import pytest

# LiteLLM calls `load_dotenv()` on import in DEV mode, which walks up to any parent `.env` and
# would leak real API keys and tier overrides into the tests.
os.environ["LITELLM_MODE"] = "PRODUCTION"

from rag_router.config import Settings

Settings.model_config["env_file"] = None


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for field in Settings.model_fields:
        monkeypatch.delenv(field.upper(), raising=False)

    def _blocked(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Network access is disabled in tests")

    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)
