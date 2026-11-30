"""Stand-in for the triage API that returns each outcome on demand, used to test every branch of the n8n workflow.
Messages containing TICKET, ESCALATE or BOTH force that outcome; anything else is a plain answer."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["message"]
        if "TICKET" in m:
            r = {"outcome": "ticket", "intent": "x", "ticket": {"id": "T-0042"}}
        elif "ESCALATE" in m:
            r = {"outcome": "escalated", "reason": "no valid citation"}
        elif "BOTH" in m:
            r = {"outcome": "answered", "answer": "Per policy [fx#1].", "cited": ["fx#1"], "ticket": {"id": "T-0007"}}
        else:
            r = {"outcome": "answered", "answer": "Per policy [fx#1].", "cited": ["fx#1", "fx#2"]}
        b = json.dumps(r).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", 8780), H).serve_forever()
