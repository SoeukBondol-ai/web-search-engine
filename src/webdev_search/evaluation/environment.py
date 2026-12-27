"""What produced a result: machine, library versions and model revisions, saved next to the numbers."""

import os
import platform
import shutil
import subprocess
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

SEED = 42
LIBRARIES = ("numpy", "nltk", "torch", "sentence-transformers", "transformers", "faiss-cpu")


def _cpu() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    lines = cpuinfo.read_text().splitlines() if cpuinfo.exists() else []
    names = (line.split(":", 1)[1].strip() for line in lines if line.startswith("model name"))
    return next(names, platform.processor())


def _gpu() -> str | None:
    if shutil.which("nvidia-smi") is None:
        return None
    command = ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]
    return subprocess.run(command, capture_output=True, text=True).stdout.strip() or None


def _version(library: str) -> str | None:
    try:
        return version(library)
    except PackageNotFoundError:
        return None


def model_revision(model_name: str) -> str | None:
    """Commit hash of the locally cached Hugging Face model, or None if it is not cached."""
    from huggingface_hub import try_to_load_from_cache

    config = try_to_load_from_cache(model_name, "config.json")
    return Path(config).parent.name if isinstance(config, str) else None


def environment(models: Sequence[str] = ()) -> dict[str, object]:
    ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return {
        "seed": SEED,
        "models": {name: model_revision(name) for name in models},
        "python": platform.python_version(),
        "libraries": {library: _version(library) for library in LIBRARIES},
        "machine": {
            "os": platform.platform(),
            "cpu": _cpu(),
            "gpu_present": _gpu(),
            "ram_gb": round(ram_bytes / 1024**3, 1),
        },
    }
