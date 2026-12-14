from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

import emilia_studio.inspector as inspector_module
from emilia_studio.inspector import Detections, InspectionRuntimeError, QualityInspector


def test_non_png_is_not_valid_png(tmp_path: Path) -> None:
    path = tmp_path / "candidate.jpg"
    Image.new("RGB", (1152, 1728), (128, 128, 128)).save(path, format="JPEG")

    report = QualityInspector(use_yolo=False).inspect_image(path, stage="native")

    assert report.valid_png is False
    assert report.recommended_action == "reject_seed"
    assert any("not PNG" in reason for reason in report.reasons)


def test_required_full_body_pose_without_evidence_is_unmeasured_and_rejected(tmp_path: Path) -> None:
    inspector = QualityInspector(use_yolo=False)
    image = Image.new("RGB", (1152, 1728), (128, 128, 128))
    ImageDraw.Draw(image).rectangle((0, 900, 1151, 1727), fill=(30, 30, 30))
    detections = Detections(face_boxes=[(345.0, 138.0, 807.0, 588.0)], source="heuristic_cpu")

    pose = inspector.analyze_pose_completeness(image, detections, framing="full_body")

    assert pose["status"] == "unmeasured"
    assert pose["full_body_complete"] is None
    assert pose["standing_pose"] is None

    path = tmp_path / "candidate.png"
    image.save(path, format="PNG")
    report = inspector.inspect_image(path, stage="native", require_full_body_pose=True)
    assert report.recommended_action == "reject_seed"
    assert any("pose evidence" in reason for reason in report.reasons)


def test_local_detector_lock_has_a_bounded_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_root = tmp_path / "models" / "ultralytics" / "bbox"
    model_root.mkdir(parents=True)
    (model_root / "face_yolov8n.pt").write_bytes(b"model")
    (model_root / "hand_yolov8n.pt").write_bytes(b"model")
    inspector = QualityInspector(app_dir=tmp_path, worker_timeout_s=0.01)
    monkeypatch.setattr(inspector, "_runs_locally", lambda: True)
    assert inspector_module._YOLO_LOCK.acquire()
    try:
        with pytest.raises(InspectionRuntimeError, match="busy"):
            inspector.detect_anatomy(Image.new("RGB", (64, 64), (128, 128, 128)))
    finally:
        inspector_module._YOLO_LOCK.release()
