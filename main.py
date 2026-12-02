"""Plant disease backend (FastAPI).

Flow
----
Dashboard  --POST /capture-request-->  backend sets a flag
ESP32-CAM  --GET  /command (poll)---->  backend answers {"capture": true} once
ESP32-CAM  --POST /predict (JPEG)---->  backend runs the model, stores the result
Dashboard  --GET  /latest (poll)----->  backend returns the result + status
"""
import json
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

try:  # light runtime used on the server
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # fall back to full TensorFlow if that is what is installed
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter

# ----------------------------------------------------------------- config
BASE_DIR = Path(__file__).parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "plant_disease_quantized.tflite"))
CLASSES_PATH = Path(os.getenv("CLASSES_PATH", BASE_DIR / "models" / "class_names.json"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.70"))     # below this -> "uncertain"
MAX_IMAGE_BYTES = int(os.getenv("MAX_IMAGE_BYTES", str(3_000_000)))
API_KEY = os.getenv("API_KEY", "")                               # empty = no key required
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",")]
REQUEST_TTL = 30        # seconds a capture request stays valid if the ESP32 does not pick it up
CAPTURE_TIMEOUT = 60    # seconds before a stuck "capturing" status resets to idle

DISPLAY_NAMES = {"Healthy": "Healthy", "Powdery": "Powdery mildew", "Rust": "Rust"}

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("plant-backend")


# ------------------------------------------------------------------ model
class Classifier:
    def __init__(self, model_path: Path, classes_path: Path):
        self.class_names = json.loads(classes_path.read_text())
        self.interp = Interpreter(model_path=str(model_path))
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.height, self.width = (int(s) for s in self.inp["shape"][1:3])
        if self.out["shape"][-1] != len(self.class_names):
            raise RuntimeError("class_names.json does not match the model's output size")
        if self.inp["dtype"] != np.float32:
            raise RuntimeError("expected a float32 input model (dynamic-range quantized)")
        self.lock = threading.Lock()  # the interpreter is not thread-safe

    def preprocess(self, data: bytes) -> np.ndarray:
        """Decode JPEG -> RGB -> bilinear resize to the training size.

        Pixels stay in 0..255 float32: the model rescales internally, so do NOT divide by 255 here.
        cv2 INTER_LINEAR (no anti-aliasing) matches tf.image.resize used by Keras in training.
        """
        arr = np.frombuffer(data, np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("could not decode the image")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        return rgb.astype(np.float32)[None, ...]

    
    def predict(self, data: bytes) -> np.ndarray:
        x = self.preprocess(data)

        with self.lock:
            self.interp.set_tensor(self.inp["index"], x)
            self.interp.invoke()
            probs = self.interp.get_tensor(self.out["index"])[0].copy()

        # Validate model output
        if not np.all(np.isfinite(probs)):
            raise ValueError("Model returned invalid prediction values")

        if np.any(probs < 0) or np.any(probs > 1):
            raise ValueError("Model returned probabilities outside 0-1")

        total = float(np.sum(probs))
        if not np.isclose(total, 1.0, atol=0.02):
            raise ValueError("Model returned invalid probability distribution")

        return probs

    
    def predict(self, data: bytes) -> np.ndarray:
        x = self.preprocess(data)
        with self.lock:
            self.interp.set_tensor(self.inp["index"], x)
            self.interp.invoke()
            return self.interp.get_tensor(self.out["index"])[0].copy()


# ------------------------------------------------------------------ state
class State:
    """Everything lives in memory: fine for a demo, lost on restart / free-tier sleep."""

    def __init__(self):
        self.lock = threading.Lock()
        self.status = "idle"            # idle | requested | capturing
        self.status_since = time.time()
        self.latest = None              # dict with the last prediction
        self.latest_image = None        # bytes of the last photo
        self.counter = 0

    def set_status(self, status: str):
        self.status = status
        self.status_since = time.time()

    def expire(self):
        age = time.time() - self.status_since
        if self.status == "requested" and age > REQUEST_TTL:
            self.set_status("idle")
        elif self.status == "capturing" and age > CAPTURE_TIMEOUT:
            self.set_status("idle")


state = State()
classifier: Classifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier
    classifier = Classifier(MODEL_PATH, CLASSES_PATH)   # loaded ONCE at startup
    log.info("model loaded: %s, classes=%s, input=%dx%d",
             MODEL_PATH.name, classifier.class_names, classifier.width, classifier.height)
    yield


app = FastAPI(title="Plant Disease Backend", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS,
                   allow_methods=["*"], allow_headers=["*"])


def require_key(x_api_key: str = Header(default="")):
    """Protects the device endpoints when API_KEY is set."""
    if API_KEY and not secrets.compare_digest(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


# -------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": classifier is not None,
            "classes": classifier.class_names if classifier else [],
            "conf_threshold": CONF_THRESHOLD}



@app.post("/capture-request")
def capture_request():
    """Called by the dashboard when the Capture button is pressed."""
    with state.lock:
        state.expire()

        if state.status != "idle":
            raise HTTPException(
                status_code=409,
                detail=f"Capture already in progress: {state.status}"
            )

        state.set_status("requested")

    return {"status": "requested"}



@app.get("/command", dependencies=[Depends(require_key)])
def command():
    """Polled by the ESP32 every 1-2 s. Returns capture=true exactly once per request."""
    with state.lock:
        state.expire()
        if state.status == "requested":
            state.set_status("capturing")
            return {"capture": True}
    return {"capture": False}


async def read_image(request: Request) -> bytes:
    """Accepts raw JPEG bytes (what the ESP32 sends) or a multipart form field named 'file'."""
    declared = request.headers.get("content-length")
    if declared and int(declared) > MAX_IMAGE_BYTES + 100_000:
        raise HTTPException(413, "image too large")
    if request.headers.get("content-type", "").startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(400, "multipart upload needs a file field named 'file'")
        data = await upload.read()
    else:
        data = await request.body()
    if not data:
        raise HTTPException(400, "empty request body")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "image too large")
    return data


@app.post("/predict", dependencies=[Depends(require_key)])
async def predict(request: Request):
    data = await read_image(request)
    try:
        probs = await run_in_threadpool(classifier.predict, data)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception:
        log.exception("Model inference failed")
        raise HTTPException(500, "Model inference failed")

    idx = int(np.argmax(probs))
    label = classifier.class_names[idx]
    confidence = float(probs[idx])

    with state.lock:
        state.counter += 1
        result = {
            "id": state.counter,
            "label": label,
            "disease": DISPLAY_NAMES.get(label, label),
            "confidence": round(confidence, 4),
            "healthy": label.lower() == "healthy",
            "uncertain": confidence < CONF_THRESHOLD,
            "probabilities": {n: round(float(p), 4) for n, p in zip(classifier.class_names, probs)},
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "image_url": f"/latest.jpg?id={state.counter}",
        }
        state.latest = result
        state.latest_image = data
        state.set_status("idle")

    log.info("prediction #%d: %s (%.1f%%)%s", result["id"], label, confidence * 100,
             " UNCERTAIN" if result["uncertain"] else "")
    return result


@app.get("/latest")
def latest():
    """Polled by the dashboard. 'status' says whether a capture is in progress."""
    with state.lock:
        state.expire()
        return {"status": state.status, "result": state.latest}


@app.get("/latest.jpg")
def latest_image():
    with state.lock:
        data = state.latest_image
    if data is None:
        raise HTTPException(404, "no image yet")
    return Response(content=data, media_type="image/jpeg",
                    headers={"Cache-Control": "no-store"})
