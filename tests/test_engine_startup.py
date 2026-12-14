from __future__ import annotations

from emilia_studio.engine import _STARTUP_READY_MARKER, _scan_appended_log


def test_scan_appended_log_preserves_marker_across_polls(tmp_path):
    path = tmp_path / "server.log"
    path.write_bytes(b"ComfyUI boot: To see the ")

    offset, carry, ready = _scan_appended_log(path, 0, b"")
    assert not ready
    assert offset == path.stat().st_size

    with path.open("ab") as stream:
        stream.write(b"GUI go to: http://127.0.0.1:8188")

    offset, carry, ready = _scan_appended_log(path, offset, carry)
    assert ready
    assert offset == path.stat().st_size


def test_scan_appended_log_resets_after_log_truncation(tmp_path):
    path = tmp_path / "server.log"
    path.write_bytes(b"old startup output " * 4)
    offset, carry, ready = _scan_appended_log(path, 0, b"")
    assert not ready

    path.write_bytes(_STARTUP_READY_MARKER)
    offset, carry, ready = _scan_appended_log(path, offset, carry)
    assert ready
    assert offset == len(_STARTUP_READY_MARKER)
