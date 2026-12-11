"""Small helpers shared by the processing modules."""

from __future__ import annotations

import threading
from pathlib import Path


class StopRequested(Exception):
    """Raised inside a long-running job when the user pressed *Stop*."""


def check_stop(stop_event: threading.Event | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise StopRequested()


def resolve_model_path(model: str | Path) -> Path | str:
    """Accept a ``.pt`` file, a folder containing ``model.pt`` (the layout the
    original scripts used), or a bare Ultralytics model name such as
    ``yolo11n.pt`` (downloaded automatically by Ultralytics)."""
    p = Path(model).expanduser()
    if p.is_dir():
        candidate = p / "model.pt"
        if not candidate.is_file():
            raise FileNotFoundError(f"Folder '{p}' does not contain a model.pt file.")
        return candidate
    if p.is_file():
        return p
    if p.parent == Path(".") and p.suffix == ".pt":
        return str(model)  # Ultralytics hub name, e.g. yolo11n.pt
    raise FileNotFoundError(f"Model not found: {model}")


def model_display_name(model_path: Path | str) -> str:
    """Name used in output file names / metadata.

    The original scripts stored models as ``<name>/model.pt`` and used the
    folder name; keep that behaviour, otherwise use the file stem."""
    p = Path(model_path)
    if p.name == "model.pt" and p.parent.name:
        return p.parent.name
    return p.stem


def validate_subject_id(subject: str) -> tuple[str, str, str]:
    """Validate a test-subject ID of the form ``<sex>_<name>_<session>``,
    e.g. ``m_tab_01`` (same rules as the original script).

    Returns ``(sex, name, session)``."""
    parts = subject.strip().split("_")
    if len(parts) != 3:
        raise ValueError(f"Invalid subject ID '{subject}'. Use the format sex_name_session, e.g. m_tab_01.")
    sex, name, session = parts
    if sex not in ("m", "f", "x"):
        raise ValueError(f"Invalid sex '{sex}' in subject ID. Must be m, f or x.")
    if not session.isdigit():
        raise ValueError(f"Invalid session '{session}' in subject ID. Must be a number.")
    if not name:
        raise ValueError("The name part of the subject ID is empty.")
    return sex, name, session
