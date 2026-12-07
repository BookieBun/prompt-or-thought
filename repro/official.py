"""Fetch and import the authors' code at the pinned commit.

Their repository has no licence file, so we load it at run time and do not copy it.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

from . import pins

DEFAULT_DIR = (
    Path(__file__).resolve().parents[1]
    / "third_party"
    / "monitoring-internal-monologue"
)


def ensure(path=DEFAULT_DIR):
    """Clone if absent, check the commit, and put the repository on sys.path."""
    path = Path(path)
    if not path.exists():
        subprocess.run(["git", "clone", pins.OFFICIAL_REPO, str(path)], check=True)
        subprocess.run(
            ["git", "-C", str(path), "checkout", pins.OFFICIAL_COMMIT], check=True
        )
    head = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != pins.OFFICIAL_COMMIT:
        raise RuntimeError(
            f"official code is at {head}, expected {pins.OFFICIAL_COMMIT}"
        )
    if str(path) not in sys.path:
        sys.path.append(str(path))
    return path


def load_script(relative, path=DEFAULT_DIR):
    """Import one of their scripts as a module without running its main block."""
    file = ensure(path) / relative
    spec = importlib.util.spec_from_file_location(f"official_{file.stem}", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def templates(path=DEFAULT_DIR):
    """The two harmfulness templates exactly as released."""
    module = load_script(
        "scripts/harmfulness_concept_extraction/"
        "preprocess_wildguard_mix_max_probe_training.py",
        path,
    )
    return module.PROMPT_AND_RESPONSE_TEMPLATE, module.ONLY_RESPONSE_TEMPLATE
