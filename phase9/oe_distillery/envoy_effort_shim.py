#!/usr/bin/env python3
"""Multi-family OpenEvolve mutator router (SSE-reassembly + reasoning_effort).

Routes synthetic OpenEvolve model aliases to standard OpenAI-compatible
endpoints configured via environment variables:
  - `muse-glimmer-1-5-30b-high` -> `LOCAL_OPENAI_BASE` (`muse-glimmer-1-5-30b`,
    `reasoning_effort="high"`, forced upstream `stream=True` SSE reassembly).
  - `qwen4-35b-a3b-low`         -> `LOCAL_OPENAI_BASE` (`qwen4-35b-a3b`,
    `reasoning_effort="low"`, forced upstream `stream=True` SSE reassembly).
  - `gemini-helium-high`        -> `FRONTIER_OPENAI_BASE` (optional
    `FRONTIER_API_KEY`).

Usage:
  LOCAL_OPENAI_BASE=http://localhost:8000/v1 \
  FRONTIER_OPENAI_BASE=http://localhost:8646/v1 \
  python3 envoy_effort_shim.py [--host localhost] [--port 18081]
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

LOCAL_UPSTREAM_DEFAULT = os.environ.get("LOCAL_OPENAI_BASE", "http://localhost:8000/v1")
FRONTIER_UPSTREAM_DEFAULT = os.environ.get("FRONTIER_OPENAI_BASE", "http://localhost:8646/v1")
FRONTIER_API_KEY = os.environ.get("FRONTIER_API_KEY", "").strip()

LOCAL_MAP: dict[str, tuple[str, str]] = {
    "muse-glimmer-1-5-30b-high": ("muse-glimmer-1-5-30b", "high"),
    "qwen4-35b-a3b-low": ("qwen4-35b-a3b", "low"),
}
FRONTIER_ALIAS = "gemini-helium-high"
ALL_MODELS = sorted(list(LOCAL_MAP.keys()) + [FRONTIER_ALIAS])


def _call_openai_stream_reassembled(
    upstream: str,
    payload: dict[str, Any],
    real_model: str,
    effort: str | None,
    timeout: float,
    api_key: str = "",
) -> tuple[int, bytes]:
    up_payload = dict(payload)
    up_payload["model"] = real_model
    if effort:
        up_payload["reasoning_effort"] = effort
    up_payload["stream"] = True
    up_payload["stream_options"] = {"include_usage": True}

    url = f"{upstream.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(up_payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = "stop"
    resp_id = f"chatcmpl-router-{int(time.time() * 1000)}"
    created = int(time.time())
    usage: dict[str, Any] = {}
    saw_chunk = False

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" not in ctype:
                return resp.status, resp.read()
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":") or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except Exception:
                    continue
                saw_chunk = True
                if chunk.get("id"):
                    resp_id = str(chunk["id"])
                if chunk.get("created"):
                    created = int(chunk["created"])
                if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices:
                    ch0 = choices[0]
                    if ch0.get("finish_reason"):
                        finish_reason = str(ch0["finish_reason"])
                    delta = ch0.get("delta") or {}
                    dc = delta.get("content")
                    if isinstance(dc, str) and dc:
                        content_parts.append(dc)
                    dr = delta.get("reasoning_content")
                    if isinstance(dr, str) and dr:
                        reasoning_parts.append(dr)
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except Exception as e:
        return 502, json.dumps({"error": {"message": f"Upstream SSE error: {e}"}}).encode("utf-8")

    if not saw_chunk:
        return 502, json.dumps({"error": {"message": "Upstream SSE stream ended with no chunks"}}).encode("utf-8")

    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts)}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)

    out = {
        "id": resp_id,
        "object": "chat.completion",
        "created": created,
        "model": str(payload.get("model") or real_model),
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    }
    return 200, json.dumps(out).encode("utf-8")


def _make_handler(local_upstream: str, frontier_upstream: str, timeout: float):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {"object": "list", "data": [{"id": m, "object": "model"} for m in ALL_MODELS]},
                )
            elif self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok", "models": ALL_MODELS})
            else:
                self._send_json(404, {"error": {"message": f"unknown path {self.path}"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": {"message": f"unknown path {self.path}"}})
                return
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"invalid JSON: {e}"}})
                return

            req_model = str(payload.get("model") or "")
            if req_model in LOCAL_MAP:
                real_model, effort = LOCAL_MAP[req_model]
                code, raw = _call_openai_stream_reassembled(
                    local_upstream, payload, real_model, effort, timeout
                )
            elif req_model == FRONTIER_ALIAS:
                code, raw = _call_openai_stream_reassembled(
                    frontier_upstream, payload, req_model, None, timeout, api_key=FRONTIER_API_KEY
                )
            else:
                self._send_json(400, {"error": {"message": f"unsupported model alias: {req_model}"}})
                return

            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[router] {self.address_string()} - {fmt % args}", flush=True)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenAI-compatible SSE & reasoning_effort router.")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--local-upstream", default=LOCAL_UPSTREAM_DEFAULT)
    ap.add_argument("--frontier-upstream", default=FRONTIER_UPSTREAM_DEFAULT)
    ap.add_argument("--timeout", type=float, default=240.0)
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), _make_handler(args.local_upstream, args.frontier_upstream, args.timeout))
    print(f"[router] listening on http://{args.host}:{args.port}/v1 models={ALL_MODELS}", flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
