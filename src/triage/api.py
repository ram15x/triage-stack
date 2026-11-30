"""Small local HTTP API so automation tools (n8n, Zapier-style, cron, curl) can call the agent.

    python -m triage.api [--port 8780] [--fake]

POST /triage   {"message": "..."}  ->  {"outcome": "answered|ticket|escalated", "intent": ..., "answer": ..., "cited": [...], ...}
GET  /health   ->  {"ok": true}

Binds to 127.0.0.1 only. Needs an LLM key in the environment (GROQ_API_KEY) unless started with --fake.
"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent import Tools, build_agent
from .classifier import Classifier
from .kb import KnowledgeBase
from .llm import LLM, load_env


def make_handler(agent, kb):
    class H(BaseHTTPRequestHandler):
        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {"ok": True}) if self.path == "/health" else self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/triage":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n > 20_000:
                    return self._send(413, {"error": "message too large"})
                msg = str(json.loads(self.rfile.read(n) or b"{}").get("message", "")).strip()
            except (ValueError, AttributeError):
                return self._send(400, {"error": 'send JSON like {"message": "..."}'})
            if not msg:
                return self._send(400, {"error": "message is empty"})
            res = agent.invoke({"message": msg})
            keep = ("outcome", "intent", "intent_source", "answer", "cited", "reason", "ticket", "llm_calls")
            self._send(200, {k: res[k] for k in keep if k in res})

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
    agent = build_agent(clf, llm, Tools(kb), threshold=0.7)
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(agent, kb))
    print(f"triage API on http://127.0.0.1:{a.port}  (POST /triage)")
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
