import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from triage.agent import Tools, build_agent
from triage.api import make_handler
from triage.classifier import Classifier
from triage.kb import KnowledgeBase
from triage.run_llm import fake_llm


@pytest.fixture(scope="module")
def url():
    kb = KnowledgeBase()
    agent = build_agent(Classifier.trained(), fake_llm(), Tools(kb))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(agent, kb))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def post(url, body):
    req = urllib.request.Request(
        url + "/triage", body if isinstance(body, bytes) else json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_triage_answers_with_citation(url):
    code, out = post(url, {"message": "My card has not arrived yet, how long does delivery take?"})
    assert code == 200 and out["outcome"] == "answered" and out["cited"]


def test_bad_requests_get_clear_errors(url):
    assert post(url, b"not json")[0] == 400
    assert post(url, {"message": "   "})[0] == 400
    assert post(url, {"message": "x" * 30000})[0] == 413
