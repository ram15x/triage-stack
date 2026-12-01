"""Small local HTTP API so automation tools (n8n, Zapier-style, cron, curl) can call the agent.

    python -m triage.api [--port 8780] [--fake]

GET  /         ->  the demo page (type a message, watch how it is routed)
POST /triage   {"message": "...", "threshold": 0.7 (optional)}  ->  {"outcome": "answered|ticket|escalated", "intent": ..., "answer": ..., "cited": [...], ...}
GET  /health   ->  {"ok": true}

Binds to 127.0.0.1 only. Needs an LLM key in the environment (GROQ_API_KEY) unless started with --fake.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import Tools, build_agent
from .classifier import Classifier
from .kb import KnowledgeBase
from .llm import LLM, load_env

PAGE = Path(__file__).parent / "static" / "index.html"


def make_handler(agent, kb, make_agent=None):
    """`make_agent(threshold)` lets a request choose its own confidence threshold; without it the fixed `agent` is used."""
    agents: dict[float, object] = {}

    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"ok": True})
            if self.path.split("?")[0] in ("/", "/index.html") and PAGE.exists():
                data = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                return self.wfile.write(data)
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/triage":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 20_000:
                    return self._send(413, {"error": "message too large"})
                body = json.loads(self.rfile.read(n) or b"{}")
                msg = str(body.get("message", "")).strip()
                threshold = body.get("threshold")
                if threshold is not None:
                    threshold = round(float(threshold), 2)
                    if not 0.05 <= threshold <= 0.99:
                        return self._send(400, {"error": "threshold must be between 0.05 and 0.99"})
            except (ValueError, AttributeError, TypeError):
                return self._send(400, {"error": 'send JSON like {"message": "..."}'})
            if not msg:
                return self._send(400, {"error": "message is empty"})
            run = agent
            if threshold is not None and make_agent is not None:
                run = agents.setdefault(threshold, make_agent(threshold))
            res = run.invoke({"message": msg})
            keep = ("outcome", "intent", "intent_source", "answer", "cited", "reason", "ticket", "llm_calls", "candidates")
            out = {k: res[k] for k in keep if k in res}
            out["context"] = [{"id": p["id"], "text": p["text"]} for p in res.get("context", [])]
            self._send(200, out)

        def log_message(self, *a):  # quiet
            pass

    return H


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    load_env(".env")
    kb, clf = KnowledgeBase(), Classifier.trained()
    if a.fake:
        from .run_llm import fake_llm

        llm = fake_llm()
    else:
        llm = LLM("groq")
    tools = Tools(kb)

    def make_agent(t: float):
        return build_agent(clf, llm, tools, threshold=t)

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(make_agent(0.7), kb, make_agent))
    print(f"triage API on http://127.0.0.1:{a.port}  (open it in a browser; POST /triage for tools)")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
