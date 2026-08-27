"""
Demo client: captures your webcam, sends each frame to the backend's
/ws/stream endpoint, and displays the dehazed frame it gets back. This
simulates a bodycam/CCTV client talking to the deployed API.

Requires: pip install websockets opencv-python
Run the backend first: uvicorn backend.app:app --port 8000

    python backend/ws_client_demo.py --url ws://localhost:8000/ws/stream
"""

import asyncio
import base64
import argparse

import cv2
import numpy as np
import websockets


async def run(url, source):
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open source: {source}")

    async with websockets.connect(url, max_size=None) as ws:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if not ok:
                continue
            b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

            await ws.send('{"frame": "%s"}' % b64)
            reply = await ws.recv()

            import json
            data = json.loads(reply)
            if "error" in data:
                continue
            out_bytes = base64.b64decode(data["frame"])
            out_arr = np.frombuffer(out_bytes, np.uint8)
            dehazed = cv2.imdecode(out_arr, cv2.IMREAD_COLOR)

            cv2.putText(dehazed, f"latency: {data['latency_ms']:.1f} ms", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("dehazed (from backend)", dehazed)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://localhost:8000/ws/stream")
    ap.add_argument("--source", default="0", help="webcam index or video/RTSP path")
    args = ap.parse_args()
    asyncio.run(run(args.url, args.source))
