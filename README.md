# Plant Disease Backend (FastAPI)

Receives a leaf photo from the ESP32-CAM, runs the trained model (quantized TFLite), and serves the
result to the dashboard.

## Files
| File | Purpose |
|---|---|
| `main.py` | the whole API (model loader, preprocessing, endpoints) |
| `models/` | put `plant_disease_quantized.tflite` and `class_names.json` here (from your export zip) |
| `test_api.py` | automated API tests (synthetic images, no accuracy check) |
| `simulate_esp32.py` | acts like the ESP32 so you can test without hardware |
| `requirements.txt` | server dependencies (no full TensorFlow, keeps RAM small) |

## Run locally
```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt
# copy plant_disease_quantized.tflite + class_names.json into models/
uvicorn main:app --reload --port 8000
```
Open http://localhost:8000/docs to try every endpoint in the browser.

## Endpoints
| Endpoint | Called by | What it does |
|---|---|---|
| `GET /health` | anyone | server + model status (also used to wake the server) |
| `POST /capture-request` | dashboard | sets the "please capture" flag |
| `GET /command` | ESP32, every 1-2 s | `{"capture": true}` exactly once per request |
| `POST /predict` | ESP32 | body = raw JPEG (or multipart field `file`); returns the prediction |
| `GET /latest` | dashboard, ~1 s | `{"status": idle/requested/capturing, "result": {...}}` |
| `GET /latest.jpg` | dashboard | the last photo |

Prediction result:
```json
{"id": 4, "label": "Powdery", "disease": "Powdery mildew", "confidence": 0.91,
 "healthy": false, "uncertain": false,
 "probabilities": {"Healthy": 0.05, "Powdery": 0.91, "Rust": 0.04},
 "timestamp": "2026-12-02T10:32:11+00:00", "image_url": "/latest.jpg?id=4"}
```
`uncertain` is true when confidence is below `CONF_THRESHOLD` (default 0.70): show "retake photo".

## Test it
```bash
pytest -q                                                    # API plumbing
python simulate_esp32.py --image leaf.jpg                    # one upload
python simulate_esp32.py --image leaf.jpg --poll             # behaves like the ESP32
curl -X POST localhost:8000/capture-request                  # then watch the poll window react
curl localhost:8000/latest
```
**Parity check (important):** upload 5 to 10 of your own photos with `simulate_esp32.py` and compare the
labels with what the Colab notebook predicted for the same photos. They should agree (tiny confidence
differences are normal). If they do not, the preprocessing differs.

## Settings (environment variables)
| Variable | Default | Meaning |
|---|---|---|
| `CONF_THRESHOLD` | `0.70` | below this the result is marked uncertain |
| `API_KEY` | empty | if set, `/predict` and `/command` require header `X-API-Key` |
| `MAX_IMAGE_BYTES` | `3000000` | upload size limit |
| `ALLOWED_ORIGINS` | `*` | CORS origins for the dashboard (comma separated) |
| `MODEL_PATH`, `CLASSES_PATH` | `models/...` | change model location |

## Deploy on Render (free tier)
1. Push this folder to a GitHub repo (the `.tflite` is only ~2.4 MB, so commit it normally).
2. Render > New > Web Service > connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`
5. Environment: `PYTHON_VERSION=3.12.3`, `API_KEY=<a long random string>`, optionally `CONF_THRESHOLD`.
6. After deploy, open `https://<your-app>.onrender.com/health`.

Free tier notes: the service sleeps when idle (first request can take 30-60 s: open `/health` before a
demo), and results are kept in memory, so they disappear on restart.

## Preprocessing contract (must match training)
JPEG -> RGB -> bilinear resize to 224x224 -> float32 with raw 0..255 values. The model rescales to
-1..1 internally. Never divide by 255 in the backend.
