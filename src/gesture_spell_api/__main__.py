"""Command-line interface for gesture-spell-api."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from gesture_spell_api.preprocessing import preprocess_png
from gesture_spell_api.server import create_default_engine, run_server


def _cmd_predict(args: argparse.Namespace) -> None:
    path = Path(args.image)
    if not path.exists():
        raise SystemExit(f"PNG file not found: {path}")
    tensor = preprocess_png(path.read_bytes())
    engine = create_default_engine()
    res = engine.predict(tensor)
    print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))


def _cmd_benchmark(args: argparse.Namespace) -> None:
    engine = create_default_engine()
    dummy = np.zeros((64, 64, 1), dtype=np.float32)
    dummy[16:48, 16:48, 0] = 1.0

    # Warm-up
    engine.predict(dummy)

    latencies: list[float] = []
    for _ in range(args.runs):
        latencies.append(engine.predict(dummy).latency_ms)

    mean_ms = statistics.mean(latencies)
    p95_ms = sorted(latencies)[max(0, int(len(latencies) * 0.95) - 1)]
    print(
        json.dumps(
            {
                "runtime": "pure-numpy",
                "model_version": engine.model_version,
                "runs": args.runs,
                "mean_ms": round(mean_ms, 2),
                "min_ms": round(min(latencies), 2),
                "p95_ms": round(p95_ms, 2),
                "throughput_rps": round(1000.0 / max(mean_ms, 1e-6), 1),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="gesture-spell-api",
        description="Zero-TensorFlow gesture spell classifier CLI & Canvas demo server.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Start interactive HTML5 Canvas demo & REST API.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=lambda a: run_server(host=a.host, port=a.port))

    p_pred = sub.add_parser("predict", help="Classify a PNG gesture image from disk.")
    p_pred.add_argument("image", help="Path to a PNG drawing.")
    p_pred.set_defaults(func=_cmd_predict)

    p_bench = sub.add_parser("benchmark", help="Measure pure-NumPy CPU inference latency.")
    p_bench.add_argument("--runs", type=int, default=50)
    p_bench.set_defaults(func=_cmd_benchmark)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
