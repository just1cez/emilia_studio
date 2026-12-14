"""Runtime identity captured in render receipts."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any


_INFERENCE_PROBE = r'''
import json
import platform
import sys

result = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
}
try:
    import torch
except ImportError:
    result["torch"] = {"installed": False}
else:
    torch_info = {
        "installed": True,
        "version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch_info["cuda_available"]:
        device = torch.cuda.current_device()
        torch_info["device"] = torch.cuda.get_device_name(device)
        torch_info["capability"] = list(torch.cuda.get_device_capability(device))
    result["torch"] = torch_info
print(json.dumps(result, ensure_ascii=False))
'''


@lru_cache(maxsize=8)
def _probe_inference_python(executable: str) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            [executable, "-c", _INFERENCE_PROBE],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"status": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()[-500:]
        return {"status": "failed", "returncode": completed.returncode, "error": detail}
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return {"status": "failed", "error": f"invalid probe output: {exc}"}
    if not isinstance(result, dict):
        return {"status": "failed", "error": "probe output was not an object"}
    result["status"] = "ok"
    return result


def _git_revision(directory: Path) -> str | None:
    if not (directory / ".git").exists():
        return None
    try:
        completed = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0:
        return None
    revision = completed.stdout.strip()
    return revision or None


def _manifest_models(manifest_path: Path | None) -> dict[str, str | None]:
    if manifest_path is None or not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    entries = [*data.get("models", []), *data.get("reference_assets", [])]
    return {
        str(entry["relative_path"]): entry.get("sha256")
        for entry in entries
        if isinstance(entry, dict) and entry.get("relative_path")
    }


def collect_runtime_fingerprint(
    *,
    inference_python: str | Path | None,
    app_dir: str | Path | None,
    manifest_path: str | Path | None,
) -> dict[str, Any]:
    """Collect controller, inference, runtime commit, and model-manifest identity."""
    app = Path(app_dir).resolve() if app_dir is not None else None
    inference = str(inference_python) if inference_python is not None else sys.executable
    custom_nodes: dict[str, str | None] = {}
    if app is not None:
        custom_root = app / "custom_nodes"
        if custom_root.is_dir():
            for directory in sorted(custom_root.iterdir()):
                if directory.is_dir() and (directory / ".git").exists():
                    custom_nodes[directory.name] = _git_revision(directory)

    return {
        "schema": 1,
        "controller": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "inference": _probe_inference_python(inference),
        "commits": {
            "comfyui": _git_revision(app) if app is not None else None,
            "custom_nodes": custom_nodes,
        },
        "model_manifest": _manifest_models(Path(manifest_path).resolve() if manifest_path is not None else None),
    }
