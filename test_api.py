"""Quick API tests. Run:  pytest -q   (needs: pip install pytest httpx)

These use synthetic images, so they only check that the API plumbing works (endpoints, flags,
JPEG decoding, RGB order, errors). They do NOT measure model accuracy.
"""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import main


def jpeg(rgb):
    img = np.zeros((480, 640, 3), np.uint8)
    img[:] = rgb[::-1]                       # OpenCV expects BGR
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


@pytest.fixture()
def client():
    with TestClient(main.app) as c:          # runs startup -> loads the model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_raw_bytes_and_multipart(client):
    raw = client.post("/predict", content=jpeg((50, 200, 50)), headers={"content-type": "image/jpeg"})
    assert raw.status_code == 200
    body = raw.json()
    assert set(body) >= {"label", "confidence", "healthy", "uncertain", "probabilities", "timestamp"}
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-2

    multi = client.post("/predict", files={"file": ("leaf.jpg", jpeg((50, 200, 50)), "image/jpeg")})
    assert multi.status_code == 200 and multi.json()["label"] == body["label"]


def test_bad_inputs(client):
    assert client.post("/predict", content=b"", headers={"content-type": "image/jpeg"}).status_code == 400
    assert client.post("/predict", content=b"not an image", headers={"content-type": "image/jpeg"}).status_code == 400
    big = b"0" * (main.MAX_IMAGE_BYTES + 1)
    assert client.post("/predict", content=big, headers={"content-type": "image/jpeg"}).status_code == 413


def test_capture_flow(client):
    assert client.get("/command").json() == {"capture": False}
    assert client.post("/capture-request").json()["status"] == "requested"
    assert client.get("/latest").json()["status"] == "requested"
    assert client.get("/command").json() == {"capture": True}       # picked up once
    assert client.get("/command").json() == {"capture": False}      # and only once
    assert client.get("/latest").json()["status"] == "capturing"
    client.post("/predict", content=jpeg((50, 200, 50)), headers={"content-type": "image/jpeg"})
    latest = client.get("/latest").json()
    assert latest["status"] == "idle" and latest["result"] is not None
    assert client.get("/latest.jpg").headers["content-type"] == "image/jpeg"


def test_api_key(client, monkeypatch):
    monkeypatch.setattr(main, "API_KEY", "secret")
    assert client.get("/command").status_code == 401
    assert client.get("/command", headers={"X-API-Key": "secret"}).status_code == 200
    assert client.post("/predict", content=jpeg((1, 2, 3)),
                       headers={"content-type": "image/jpeg"}).status_code == 401
    assert client.get("/health").status_code == 200                  # health stays public
