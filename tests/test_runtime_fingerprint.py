from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from emilia_studio.runtime_info import collect_runtime_fingerprint


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_fingerprint_contains_execution_identity(tmp_path: Path) -> None:
    manifest = tmp_path / "models_manifest.json"
    manifest.write_text(
        '{"models": [{"relative_path": "models/checkpoint.safetensors", "sha256": "abc"}], '
        '"reference_assets": [{"relative_path": "input/reference.png"}], '
        '"comfyui": {"patch": "patches/comfyui.patch"}}',
        encoding="utf-8",
    )
    (tmp_path / "app" / "models").mkdir(parents=True)
    (tmp_path / "app" / "models" / "checkpoint.safetensors").write_bytes(b"actual model")
    (tmp_path / "app" / "input").mkdir(parents=True)
    (tmp_path / "app" / "input" / "reference.png").write_bytes(b"reference")
    (tmp_path / "patches").mkdir()
    (tmp_path / "patches" / "comfyui.patch").write_text("patch", encoding="utf-8")
    (tmp_path / "config.toml").write_text("profile = 'test'\\n", encoding="utf-8")
    (tmp_path / "workflows" / "api").mkdir(parents=True)
    (tmp_path / "workflows" / "api" / "emilia_native.api.json").write_text("{}", encoding="utf-8")
    fingerprint = collect_runtime_fingerprint(
        inference_python=sys.executable,
        app_dir=tmp_path / "app",
        manifest_path=manifest,
    )

    assert fingerprint["schema"] == 2
    assert fingerprint["controller"]["executable"] == sys.executable
    assert fingerprint["inference"]["status"] == "ok"
    assert fingerprint["model_manifest"] == {
        "models/checkpoint.safetensors": "abc",
        "input/reference.png": None,
    }
    assert fingerprint["commits"]["comfyui"] is None
    assert fingerprint["commits"]["custom_nodes"] == {}
    models = fingerprint["artifact_provenance"]["models"]
    assert models["models/checkpoint.safetensors"]["declared_sha256"] == "abc"
    assert models["models/checkpoint.safetensors"]["actual_sha256"] == hashlib.sha256(b"actual model").hexdigest()
    assert models["models/checkpoint.safetensors"]["verification"] == "mismatch"
    assert models["input/reference.png"]["verification"] == "verified"
    assert "patches/comfyui.patch" in fingerprint["artifact_provenance"]["patches"]
    assert "config.toml" in fingerprint["artifact_provenance"]["config"]
    assert "workflows/api/emilia_native.api.json" in fingerprint["artifact_provenance"]["workflows"]
