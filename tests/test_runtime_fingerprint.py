from __future__ import annotations

import sys
from pathlib import Path

from emilia_studio.runtime_info import collect_runtime_fingerprint


ROOT = Path(__file__).resolve().parents[1]


def test_runtime_fingerprint_contains_execution_identity(tmp_path: Path) -> None:
    manifest = tmp_path / "models_manifest.json"
    manifest.write_text(
        '{"models": [{"relative_path": "models/checkpoint.safetensors", "sha256": "abc"}], '
        '"reference_assets": [{"relative_path": "input/reference.png"}]}',
        encoding="utf-8",
    )
    fingerprint = collect_runtime_fingerprint(
        inference_python=sys.executable,
        app_dir=tmp_path / "app",
        manifest_path=manifest,
    )

    assert fingerprint["schema"] == 1
    assert fingerprint["controller"]["executable"] == sys.executable
    assert fingerprint["inference"]["status"] == "ok"
    assert fingerprint["model_manifest"] == {
        "models/checkpoint.safetensors": "abc",
        "input/reference.png": None,
    }
    assert fingerprint["commits"]["comfyui"] is None
    assert fingerprint["commits"]["custom_nodes"] == {}
