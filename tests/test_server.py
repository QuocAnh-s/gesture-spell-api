"""Integration tests for the Gesture Spell HTTP dispatcher."""

from __future__ import annotations

import base64
import io
import json
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from gesture_spell_api.engine import GestureCNNEngine
from gesture_spell_api.server import dispatch_request

REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = REPO_ROOT / "models" / "gesture_cnn_weights.npz"
META_PATH = REPO_ROOT / "models" / "metadata.json"


def _draw_shape_png(shape: str) -> bytes:
    img = Image.new("RGBA", (300, 300), (255, 255, 255, 255))
    draw = ImageDraw.Draw(img)
    if shape == "triangle":
        draw.line([(150, 40), (260, 240), (40, 240), (150, 40)], fill=(0, 0, 0, 255), width=10)
    elif shape == "circle":
        draw.ellipse((55, 55, 245, 245), outline=(0, 0, 0, 255), width=10)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestHTTPDispatcher(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = GestureCNNEngine(WEIGHTS_PATH, META_PATH)

    def test_health_and_ready_endpoints(self) -> None:
        status, _, body = dispatch_request(self.engine, "GET", "/health", {})
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["modelReady"])
        self.assertEqual(data["runtime"], "pure-numpy")

        r_status, _, r_body = dispatch_request(self.engine, "GET", "/ready", {})
        self.assertEqual(r_status, 200)
        self.assertEqual(json.loads(r_body)["status"], "ready")

    def test_serves_canvas_html_ui(self) -> None:
        status, ctype, body = dispatch_request(self.engine, "GET", "/", {})
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("Gesture Spell Recognition API", body.decode("utf-8"))

    def test_predict_via_json_base64(self) -> None:
        b64 = base64.b64encode(_draw_shape_png("circle")).decode("ascii")
        payload = json.dumps({"image_base64": f"data:image/png;base64,{b64}"}).encode("utf-8")
        status, _, body = dispatch_request(
            self.engine,
            "POST",
            "/api/v1/predict",
            {"Content-Type": "application/json"},
            payload,
        )
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["label"], "barrier")
        self.assertTrue(data["accepted"])

    def test_predict_via_unity_multipart_contract(self) -> None:
        boundary = "----UnityGestureBoundary"
        png = _draw_shape_png("triangle")
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="image"; filename="draw.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + png + f"\r\n--{boundary}--\r\n".encode("utf-8")

        req_id = "11111111-2222-3333-4444-555555555555"
        status, _, resp = dispatch_request(
            self.engine,
            "POST",
            f"/predict?request_id={req_id}",
            {"Content-Type": f"multipart/form-data; boundary={boundary}"},
            body,
        )
        self.assertEqual(status, 200)
        data = json.loads(resp)
        self.assertEqual(data["label"], "meteor")
        self.assertEqual(data["requestId"], req_id)
        self.assertTrue(data["accepted"])

    def test_invalid_png_returns_422(self) -> None:
        status, _, _ = dispatch_request(
            self.engine,
            "POST",
            "/api/v1/predict",
            {"Content-Type": "image/png"},
            b"corrupt-bytes",
        )
        self.assertEqual(status, 422)


if __name__ == "__main__":
    unittest.main()
