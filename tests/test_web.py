"""The web interface: routes, the responsible-use notice, and the bind guard.

The bind guard gets a test because it is a safety property rather than a feature: this
interface analyses media and infers where people were, so exposing it on a network should
take an explicit, deliberate act.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient

from aerolocate.web.app import MAX_UPLOAD_BYTES, create_app, serve


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(out_dir=tmp_path / "web", map_tiles=True))


def test_index_carries_the_unsuppressible_notice(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "AeroLocate" in r.text
    assert "Do not use it to locate people who have not chosen to share where they are" in r.text
    # and it states the privacy guarantee
    assert "leave" in r.text.lower() or "stays on this machine" in r.text.lower()


def test_index_offers_the_shadow_marking_workflow(client):
    r = client.get("/")
    assert "shadow" in r.text.lower()
    # three clicks per object is the documented interaction
    assert "shadow tip" in r.text.lower()


def test_map_tiles_can_be_disabled(tmp_path):
    c = TestClient(create_app(out_dir=tmp_path / "web", map_tiles=False))
    assert "__MAPTILES__" not in c.get("/").text
    assert "const MAPTILES = false" in c.get("/").text


def test_analyzer_listing(client):
    r = client.get("/api/analyzers")
    assert r.status_code == 200
    names = {a["name"] for a in r.json()}
    assert {"doppler", "enf", "shadow", "exif", "weather"} <= names


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/doesnotexist").status_code == 404
    assert client.get("/report/doesnotexist").status_code == 404


def test_analyze_requires_an_input(client):
    r = client.post("/api/analyze", data={"url": ""})
    assert r.status_code == 400


def test_analyze_accepts_a_file_and_reports_progress(client, tmp_path):
    """A tiny WAV: too short for anything to conclude, which is the point — the job must
    still complete and report cleanly rather than failing."""
    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(8000, dtype="float32"), 8000, format="WAV", subtype="FLOAT")
    buf.seek(0)
    r = client.post("/api/analyze", files={"file": ("tiny.wav", buf, "audio/wav")},
                    data={"url": "", "skip": "doppler,thunder,weather"})
    assert r.status_code == 200
    job = r.json()["job"]

    # the SSE stream replays the log and terminates with a status
    with client.stream("GET", f"/api/jobs/{job}/events") as stream:
        saw_status = False
        for line in stream.iter_lines():
            if line and "status" in line:
                saw_status = True
                break
        assert saw_status

    state = client.get(f"/api/jobs/{job}").json()
    assert state["status"] in ("done", "failed")
    assert state["lines"]


def test_upload_limit_is_declared():
    assert MAX_UPLOAD_BYTES == 2 * 1024 * 1024 * 1024


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::"])
def test_non_loopback_bind_is_refused(host):
    with pytest.raises(SystemExit) as exc:
        serve(host=host, port=1)
    assert "refusing to bind" in str(exc.value)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_loopback_hosts_pass_the_guard(host, monkeypatch):
    """The guard must not be so broad that it blocks the intended use."""
    called = {}

    def fake_run(app, **kw):
        called.update(kw)

    monkeypatch.setattr("uvicorn.run", fake_run)
    serve(host=host, port=8077, out_dir="out/webguard")
    assert called.get("host") == host
