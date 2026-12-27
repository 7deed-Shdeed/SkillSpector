# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Saved per-skill results, so an interrupted batch can resume.

Each finished skill is appended to a private JSON Lines file as soon as its scan
ends. A rerun of the same directory reuses a saved result only when the skill's
files, the scan settings and the scanner itself are unchanged.

The file lives in the user's state directory, never in the scanned tree: a skill
must not be able to supply its own "already scanned, safe" result.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from importlib import metadata
from pathlib import Path
from stat import S_ISDIR, S_ISLNK, S_ISREG
from typing import Final

import skillspector
from skillspector.logging_config import get_logger

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

logger = get_logger(__name__)

# Dependency advisories and models move on even when a skill does not.
MAX_RESULT_AGE_SECONDS: Final = 7 * 24 * 60 * 60

# A skill beyond these bounds is scanned every time rather than hashed.
_MAX_TREE_ENTRIES: Final = 50_000
_MAX_TREE_BYTES: Final = 1024 * 1024 * 1024

_PROVIDER_ENV_PREFIXES: Final = (
    "ANTHROPIC_",
    "AWS_",
    "AZURE_OPENAI_",
    "GOOGLE_",
    "MINIMAX_",
    "NVIDIA_",
    "OLLAMA_",
    "OPENAI_",
)
_SECRET_ENV_NAME: Final = re.compile(r"KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL")
_API_KEYS_ENV: Final = "SKILLSPECTOR_API_KEYS"

# Failures a rerun can fix. Results carrying them are reported but not reused.
_RETRY_REASONS: Final = frozenset(
    {
        "analyzer_load_error",
        "analyzer_runtime_error",
        "archive_time_limit",
        "dependency_download_failed",
        "dependency_worker_failed",
        "missing_credentials",
        "runtime_limit",
        "semantic_runtime_incomplete",
    }
)


class CheckpointUnavailableError(Exception):
    """Progress cannot be saved for this run."""


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------


def _hash_file(path: Path) -> str:
    # O_NONBLOCK keeps a file swapped for a FIFO from hanging the batch.
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(path, flags), "rb") as stream:
        if not S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise OSError(f"not a regular file: {path}")
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _hash_tree(root: Path, *, skip: frozenset[str] = frozenset()) -> str:
    """Hash every name, mode, link target and file body below *root*."""
    digest = hashlib.sha256()
    entries = total_bytes = 0
    pending = [root]
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as iterator:
            children = sorted((c for c in iterator if c.name not in skip), key=lambda c: c.name)
        for child in children:
            path = Path(child.path)
            info = os.lstat(path)
            entries += 1
            detail = ""
            if S_ISREG(info.st_mode):
                total_bytes += info.st_size
            if entries > _MAX_TREE_ENTRIES or total_bytes > _MAX_TREE_BYTES:
                raise ValueError(f"too large to fingerprint: {root}")
            if S_ISREG(info.st_mode):
                detail = _hash_file(path)
            elif S_ISLNK(info.st_mode):
                detail = os.readlink(path)
            elif S_ISDIR(info.st_mode):
                pending.append(path)
            # repr() of the tuple keeps field boundaries unambiguous.
            name = str(path.relative_to(root))
            digest.update(ascii((name, info.st_mode, detail)).encode() + b"\n")
    return digest.hexdigest()


def skill_fingerprint(skill_dir: Path) -> str | None:
    """Identify a skill's current content, or ``None`` when that is not possible."""
    try:
        return _hash_tree(skill_dir)
    except (OSError, ValueError) as exc:
        logger.debug("Cannot fingerprint %s: %s", skill_dir, exc)
        return None


def _environment_settings(use_llm: bool) -> list[tuple[str, object]]:
    """Collect scan-relevant variables without retaining any secret value."""
    prefixes = ("SKILLSPECTOR_", *(_PROVIDER_ENV_PREFIXES if use_llm else ()))
    settings: list[tuple[str, object]] = []
    for name, value in sorted(os.environ.items()):
        if not name.startswith(prefixes) or name == "SKILLSPECTOR_LOG_LEVEL":
            continue
        if name == _API_KEYS_ENV:
            # Rotating or adding keys for the same endpoint and model is harmless.
            lines = (line.strip() for line in value.replace(";", "\n").splitlines())
            routes = {
                tuple(part.strip() for part in line.split("|")[1:])
                for line in lines
                if line and not line.startswith("#")
            }
            settings.append((name, sorted(routes)))
        elif _SECRET_ENV_NAME.search(name):
            if not re.search(r"_\d+$", name):  # Extra pool keys; see ``pooled``.
                settings.append((name, bool(value.strip())))
        else:
            settings.append((name, value))
            if os.path.isfile(value):  # e.g. a model registry or advisory database
                info = os.stat(value)
                settings.append((name, (info.st_size, info.st_mtime_ns)))
    return settings


def settings_fingerprint(*, use_llm: bool, lang: str, pooled: bool) -> str:
    """Identify everything except skill content that can change a result.

    The scanner's own files are hashed because a source checkout keeps one
    version number while its rules change.
    """
    skip = frozenset({"__pycache__", "tests", "docs"})
    settings = (
        use_llm,
        lang,
        pooled,
        _environment_settings(use_llm),
        sys.version,
        sorted((dist.name or "", dist.version) for dist in metadata.distributions()),
        _hash_tree(Path(skillspector.__file__).parent, skip=skip),
        _hash_tree(Path(__file__).parent, skip=skip),
    )
    return hashlib.sha256(ascii(settings).encode()).hexdigest()


def is_reusable(entry: dict[str, object], error: str | None) -> bool:
    """Return whether a result is final, rather than a failure worth retrying."""
    if error or entry.get("error") or entry.get("execution_successful") is False:
        return False
    completeness = entry.get("analysis_completeness")
    exceptions = completeness.get("ledger_exceptions") if isinstance(completeness, dict) else None
    reasons = {str(row.get("reason_code")) for row in exceptions or [] if isinstance(row, dict)}
    return not any(r in _RETRY_REASONS or r.startswith("llm_") for r in reasons)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


def checkpoint_path(root: Path) -> Path:
    """Return where progress for scans of *root* is kept."""
    configured = os.environ.get("XDG_STATE_HOME", "")
    state = Path(configured) if os.path.isabs(configured) else Path.home() / ".local" / "state"
    name = hashlib.sha256(os.fsencode(root)).hexdigest()[:32]
    return state / "skillspector" / "batch-scan" / f"{name}.jsonl"


class Checkpoint:
    """Results already finished for one batch root. Safe to use from many threads."""

    def __init__(self, root: Path, settings: str, *, resume: bool = True) -> None:
        """Open and lock the saved progress for *root*.

        Raises :class:`CheckpointUnavailableError` when progress cannot be kept
        privately, or when another scan of the same directory is using it.
        """
        self._settings = settings
        self._lock = threading.Lock()
        self._records: dict[str, dict] = {}
        self._descriptor = -1
        if fcntl is None or not hasattr(os, "O_NOFOLLOW"):
            raise CheckpointUnavailableError("saving progress is unsupported on this platform")
        try:
            self.path = checkpoint_path(root)
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            parent = os.lstat(self.path.parent)
            # Another user able to write here could forge clean results.
            if (
                not S_ISDIR(parent.st_mode)
                or parent.st_uid != os.getuid()
                or parent.st_mode & 0o022
            ):
                raise CheckpointUnavailableError(f"{self.path.parent} is not a private directory")
            self._descriptor = os.open(
                self.path,
                os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | os.O_NONBLOCK,
                0o600,
            )
            info = os.fstat(self._descriptor)
            if not S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
                raise CheckpointUnavailableError(f"{self.path} is not a private file")
            try:
                fcntl.flock(self._descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise CheckpointUnavailableError(
                    "another scan of this directory is running"
                ) from exc
            if resume:
                self._load()
            else:
                os.ftruncate(self._descriptor, 0)
        except (OSError, RuntimeError) as exc:
            self.close()
            raise CheckpointUnavailableError(str(exc)) from exc
        except CheckpointUnavailableError:
            self.close()
            raise

    def _load(self) -> None:
        with os.fdopen(os.dup(self._descriptor), "rb") as stream:
            line = b"\n"
            for line in stream:
                try:
                    record = json.loads(line)
                    age = time.time() - record["saved_at"]
                    if (
                        record["settings"] == self._settings
                        and 0 <= age <= MAX_RESULT_AGE_SECONDS
                        and isinstance(record["entry"], dict)
                    ):
                        self._records[record["skill"]] = record
                except (ValueError, KeyError, TypeError):
                    continue  # A killed run can leave its last line unfinished.
        if not line.endswith(b"\n"):
            os.write(self._descriptor, b"\n")

    def __len__(self) -> int:
        return len(self._records)

    def get(self, skill: str, fingerprint: str | None) -> dict[str, object] | None:
        """Return the saved result for *skill* if its content is unchanged."""
        record = self._records.get(skill)
        if record is None or fingerprint is None or record.get("content") != fingerprint:
            return None
        return record["entry"]

    def save(self, skill: str, fingerprint: str, entry: dict[str, object]) -> bool:
        """Write one finished result to disk. Returns ``False`` if it was not kept."""
        record = {
            "skill": skill,
            "content": fingerprint,
            "settings": self._settings,
            "saved_at": time.time(),
            "entry": entry,
        }
        data = json.dumps(record).encode("ascii") + b"\n"
        with self._lock:
            if self._descriptor < 0:
                return False
            try:
                while data:
                    data = data[os.write(self._descriptor, data) :]
                os.fsync(self._descriptor)
            except OSError as exc:
                logger.warning("Could not save batch progress, continuing without it: %s", exc)
                self._close_descriptor()
                return False
        return True

    def discard(self) -> None:
        """Remove the saved progress once nothing is left to resume.

        Works after :meth:`close`. The file is left alone if another scan of the
        same directory has started using it since.
        """
        self.close()
        try:
            descriptor = os.open(self.path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.path.unlink()
            finally:
                os.close(descriptor)
        except OSError as exc:
            logger.debug("Could not remove %s: %s", self.path, exc)

    def close(self) -> None:
        """Release the file and keep its results for the next run."""
        with self._lock:
            self._close_descriptor()

    def _close_descriptor(self) -> None:
        if self._descriptor >= 0:
            os.close(self._descriptor)
            self._descriptor = -1
