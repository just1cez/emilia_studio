"""Runtime identity captured in render receipts."""
from __future__ import annotations

import hashlib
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


# Hashing a model on every render is both unnecessary and surprisingly expensive on
# the target machine.  Small source/config artifacts are verified byte-for-byte;
# large files retain a stat identity and are hashed only when a caller explicitly
# asks for a bounded identity.  The cache key includes metadata so a replaced file
# cannot reuse a digest belonging to its predecessor.
_MAX_VERIFIED_BYTES = 64 * 1024 * 1024
_HASH_CHUNK_BYTES = 1024 * 1024


@lru_cache(maxsize=512)
def _sha256_file_cached(path: str, size: int, mtime_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(_HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path: Path, declared_sha256: str | None = None) -> dict[str, Any]:
    """Return a bounded identity for one artifact without repeatedly hashing weights."""
    try:
        stat = path.stat()
    except OSError:
        return {
            "path": str(path),
            "exists": False,
            "declared_sha256": declared_sha256,
            "actual_sha256": None,
            "verification": "missing",
        }
    identity: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "declared_sha256": declared_sha256,
        "actual_sha256": None,
    }
    if not identity["exists"]:
        identity["verification"] = "not_file"
    elif stat.st_size > _MAX_VERIFIED_BYTES:
        identity["verification"] = "bounded"
    else:
        try:
            actual = _sha256_file_cached(str(path), stat.st_size, stat.st_mtime_ns)
        except OSError:
            identity["verification"] = "unreadable"
        else:
            identity["actual_sha256"] = actual
            identity["verification"] = (
                "verified" if declared_sha256 is None or actual == declared_sha256 else "mismatch"
            )
    return identity


def _read_manifest(manifest_path: Path | None) -> dict[str, Any]:
    if manifest_path is None or not manifest_path.is_file():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _manifest_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for key in ("models", "reference_assets"):
        raw = data.get(key) or []
        if isinstance(raw, list):
            entries.extend(entry for entry in raw if isinstance(entry, dict) and entry.get("relative_path"))
    return entries


def _manifest_models(manifest_path: Path | None) -> dict[str, str | None]:
    return {
        str(entry["relative_path"]): entry.get("sha256")
        for entry in _manifest_entries(_read_manifest(manifest_path))
    }


def _resolve_manifest_file(relative_path: str, manifest_path: Path, app: Path | None) -> Path:
    candidates = []
    if app is not None:
        candidates.append(app / relative_path)
    candidates.extend((manifest_path.parent / relative_path, manifest_path.parent.parent / relative_path))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def _manifest_file_identities(
    manifest_path: Path | None, app: Path | None, data: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    if manifest_path is None:
        return {}
    return {
        str(entry["relative_path"]): _file_identity(
            _resolve_manifest_file(str(entry["relative_path"]), manifest_path, app),
            entry.get("sha256"),
        )
        for entry in _manifest_entries(data)
    }




def collect_runtime_fingerprint(
    *,
    inference_python: str | Path | None,
    app_dir: str | Path | None,
    manifest_path: str | Path | None,
) -> dict[str, Any]:
    """Collect execution identity and bounded per-run artifact provenance."""
    app = Path(app_dir).resolve() if app_dir is not None else None
    manifest = Path(manifest_path).resolve() if manifest_path is not None else None
    manifest_data = _read_manifest(manifest)
    inference = str(inference_python) if inference_python is not None else sys.executable

    custom_nodes: dict[str, str | None] = {}
    plugin_identity: dict[str, dict[str, Any]] = {}
    if app is not None:
        custom_root = app / "custom_nodes"
        if custom_root.is_dir():
            for directory in sorted(custom_root.iterdir()):
                if not directory.is_dir():
                    continue
                revision = _git_revision(directory)
                if revision is not None:
                    custom_nodes[directory.name] = revision
                if directory.name == "emilia_runtime_patches" or revision is not None:
                    source_files = {
                        path.relative_to(directory).as_posix(): _file_identity(path)
                        for path in sorted(directory.rglob("*"))
                        if path.is_file() and path.suffix.lower() in {".py", ".json", ".toml", ".yaml", ".yml"}
                    }
                    plugin_identity[directory.name] = {
                        "path": str(directory),
                        "commit": revision,
                        "files": source_files,
                    }

    project_root = manifest.parent if manifest is not None else (app.parent if app is not None else None)
    patch_identities: dict[str, dict[str, Any]] = {}
    config_identities: dict[str, dict[str, Any]] = {}
    workflow_identities: dict[str, dict[str, Any]] = {}
    if project_root is not None:
        patch_root = project_root / "patches"
        for entry in manifest_data.get("custom_nodes", []) if isinstance(manifest_data.get("custom_nodes"), list) else []:
            patch = entry.get("patch") if isinstance(entry, dict) else None
            if patch:
                patch_path = project_root / str(patch)
                patch_identities[str(patch)] = _file_identity(patch_path)
        comfy = manifest_data.get("comfyui")
        if isinstance(comfy, dict) and comfy.get("patch"):
            patch = str(comfy["patch"])
            patch_identities[patch] = _file_identity(project_root / patch)
        if patch_root.is_dir() and not patch_identities:
            patch_identities = {
                path.relative_to(project_root).as_posix(): _file_identity(path)
                for path in sorted(patch_root.rglob("*.patch"))
                if path.is_file()
            }
        for candidate in (project_root / "config.toml", project_root / "config.example.toml"):
            if candidate.is_file():
                config_identities[str(candidate.relative_to(project_root))] = _file_identity(candidate)
        workflow_root = project_root / "workflows" / "api"
        if workflow_root.is_dir():
            workflow_identities = {
                path.relative_to(project_root).as_posix(): _file_identity(path)
                for path in sorted(workflow_root.glob("*.json"))
                if path.is_file()
            }

    manifest_identity = _file_identity(manifest) if manifest is not None else {}
    model_files = _manifest_file_identities(manifest, app, manifest_data)
    provenance = {
        "manifest": manifest_identity,
        "models": model_files,
        "patches": patch_identities,
        "plugins": plugin_identity,
        "config": config_identities,
        "workflows": workflow_identities,
    }

    return {
        "schema": 2,
        "controller": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "inference": _probe_inference_python(inference),
        "commits": {
            "comfyui": _git_revision(app) if app is not None else None,
            "custom_nodes": custom_nodes,
            "patches": {name: item.get("actual_sha256") for name, item in patch_identities.items()},
            "plugins": {name: item.get("commit") for name, item in plugin_identity.items()},
        },
        # Keep the declared map stable for existing consumers.  Detailed records
        # below explicitly separate declared manifest values from file identity.
        "model_manifest": _manifest_models(manifest),
        "artifact_provenance": provenance,
    }
