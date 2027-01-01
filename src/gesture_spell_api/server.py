"""Zero-extra-dependency HTTP server & unified request dispatcher for Gesture Spell API."""

from __future__ import annotations

import base64
import json
import os
import uuid
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qs, urlparse

from gesture_spell_api.engine import LABELS, GestureCNNEngine, RejectionPolicy
from gesture_spell_api.preprocessing import preprocess_png

VERSION = "1.0.0-numpy-edge"
MAX_UPLOAD_BYTES = 1_048_576  # 1 MiB (matches Unity backend contract)
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def create_default_engine() -> GestureCNNEngine:
    repo_root = Path(__file__).resolve().parents[2]
    weights = Path(
        os.environ.get(
            "GESTURE_WEIGHTS_PATH", repo_root / "models" / "gesture_cnn_weights.npz"
        )
    )
    metadata = Path(
        os.environ.get("GESTURE_METADATA_PATH", repo_root / "models" / "metadata.json")
    )
    policy = RejectionPolicy(
        confidence_threshold=float(os.environ.get("GESTURE_CONFIDENCE_THRESHOLD", "0.55")),
        max_normalized_entropy=float(os.environ.get("GESTURE_MAX_ENTROPY", "0.65")),
        min_top2_margin=float(os.environ.get("GESTURE_MIN_MARGIN", "0.20")),
    )
    return GestureCNNEngine(weights_path=weights, metadata_path=metadata, policy=policy)


def _json_response(status: int, payload: dict[str, Any]) -> tuple[int, str, bytes]:
    return (
        int(status),
        "application/json; charset=utf-8",
        json.dumps(payload, ensure_ascii=False).encode("utf-8"),
    )


def parse_multipart_png(content_type: str, raw_body: bytes) -> bytes | None:
    """Extract uploaded PNG bytes from multipart/form-data ('image' or 'file' field)."""
    header_block = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = BytesParser(policy=email_default_policy).parsebytes(header_block + raw_body)
    if not msg.is_multipart():
        return None
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if part.get_filename() or name in {"image", "file"}:
            return part.get_payload(decode=True) or b""
    return None


def dispatch_request(
    engine: GestureCNNEngine,
    method: str,
    raw_path: str,
    headers: Mapping[str, str],
    raw_body: bytes = b"",
) -> tuple[int, str, bytes]:
    """Pure HTTP request dispatcher returning (status_code, content_type, body_bytes)."""
    parsed = urlparse(raw_path)
    method_upper = method.upper()

    if method_upper == "GET":
        if parsed.path in ("/", "/index.html"):
            if STATIC_INDEX_PATH.exists():
                return (
                    int(HTTPStatus.OK),
                    "text/html; charset=utf-8",
                    STATIC_INDEX_PATH.read_bytes(),
                )
            return _json_response(HTTPStatus.NOT_FOUND, {"error": "Canvas UI missing."})

        if parsed.path == "/health":
            return _json_response(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "serviceVersion": VERSION,
                    "runtime": "pure-numpy",
                    "modelReady": True,
                    "modelVersion": engine.model_version,
                    "labels": list(LABELS),
                    "confidenceThreshold": engine.policy.confidence_threshold,
                },
            )

        if parsed.path == "/ready":
            return _json_response(HTTPStatus.OK, {"status": "ready"})

        return _json_response(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})

    if method_upper != "POST":
        return _json_response(
            HTTPStatus.METHOD_NOT_ALLOWED, {"error": f"Method {method} not allowed."}
        )

    if parsed.path not in ("/predict", "/api/v1/predict"):
        return _json_response(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {parsed.path}"})

    if len(raw_body) == 0:
        return _json_response(HTTPStatus.BAD_REQUEST, {"error": "Empty request body."})
    if len(raw_body) > MAX_UPLOAD_BYTES:
        return _json_response(
            HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Maximum PNG upload is 1 MiB."}
        )

    query = parse_qs(parsed.query)
    req_id = query.get("request_id", [str(uuid.uuid4())])[0]
    content_type = headers.get("Content-Type") or headers.get("content-type") or ""

    if "multipart/form-data" in content_type:
        png_bytes = parse_multipart_png(content_type, raw_body)
        if not png_bytes:
            return _json_response(
                HTTPStatus.BAD_REQUEST, {"error": "Missing 'image' or 'file' multipart field."}
            )
    elif "application/json" in content_type:
        try:
            payload = json.loads(raw_body.decode("utf-8"))
            raw_b64 = str(payload["image_base64"])
            if "," in raw_b64:
                raw_b64 = raw_b64.split(",", 1)[1]
            png_bytes = base64.b64decode(raw_b64)
            if payload.get("request_id"):
                req_id = str(payload["request_id"])
        except Exception as exc:
            return _json_response(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
    else:
        png_bytes = raw_body

    try:
        tensor = preprocess_png(png_bytes)
    except ValueError as exc:
        return _json_response(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})

    result = engine.predict(tensor, request_id=req_id)
    return _json_response(HTTPStatus.OK, result.to_dict())


def build_http_server(
    engine: GestureCNNEngine,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Create threaded HTTP server hosting the Canvas UI and prediction API."""

    class GestureHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _handle(self, method: str) -> None:
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else b""
            status, ctype, body = dispatch_request(
                engine=engine,
                method=method,
                raw_path=self.path,
                headers=self.headers,
                raw_body=raw_body,
            )
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

    return ThreadingHTTPServer((host, port), GestureHandler)


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    engine = create_default_engine()
    server = build_http_server(engine, host=host, port=port)
    print(f"Gesture Spell API running at http://{host}:{port}")
    print(f"  Model   : {engine.model_version} (220,903 params · pure NumPy)")
    print(f"  Policy  : conf>={engine.policy.confidence_threshold}, "
          f"entropy<={engine.policy.max_normalized_entropy}, "
          f"margin>={engine.policy.min_top2_margin}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
