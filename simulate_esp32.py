"""Pretend to be the ESP32-CAM.  Needs:  pip install requests

One-off upload of a photo:
    python simulate_esp32.py --url http://localhost:8000 --image leaf.jpg

Behave like the real device (poll /command, upload when the dashboard asks for a capture):
    python simulate_esp32.py --url http://localhost:8000 --image leaf.jpg --poll
"""
import argparse
import time

import requests


def upload(url, path, key):
    with open(path, "rb") as f:
        data = f.read()
    headers = {"Content-Type": "image/jpeg"}
    if key:
        headers["X-API-Key"] = key
    r = requests.post(f"{url}/predict", data=data, headers=headers, timeout=60)
    print(r.status_code, r.json() if r.ok else r.text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--image", required=True, help="a JPEG to upload")
    ap.add_argument("--key", default="", help="API key if the server has API_KEY set")
    ap.add_argument("--poll", action="store_true", help="poll /command like the ESP32 does")
    args = ap.parse_args()

    if not args.poll:
        upload(args.url, args.image, args.key)
        return

    print("polling /command every 1.5 s - press Ctrl+C to stop")
    headers = {"X-API-Key": args.key} if args.key else {}
    while True:
        try:
            cmd = requests.get(f"{args.url}/command", headers=headers, timeout=30).json()
            if cmd.get("capture"):
                print("capture requested -> uploading photo")
                upload(args.url, args.image, args.key)
        except requests.RequestException as e:
            print("request failed:", e)
        time.sleep(1.5)


if __name__ == "__main__":
    main()
