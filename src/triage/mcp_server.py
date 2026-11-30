"""MCP server: the triage tools, usable from any MCP client (Claude Desktop, Claude Code, an IDE, another agent).

    python -m triage.mcp_server          # stdio transport

Tools: classify_message, search_policy, create_ticket. No LLM is called here: classification is the local model and
policy search is local BM25, so the server works offline and costs nothing per call.
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from .agent import Tools
from .classifier import Classifier
from .intents import INTENT_DOCS
from .kb import KnowledgeBase


def build_server(clf: Classifier | None = None, kb: KnowledgeBase | None = None) -> MCPServer:
    clf = clf or Classifier.trained()
    kb = kb or KnowledgeBase()
    tools = Tools(kb)
    server = MCPServer("triage-stack", instructions="Tools for triaging bank support messages. Policies are fictional.")

    @server.tool()
    def classify_message(message: str, top_k: int = 3) -> list[dict]:
        """Return the most likely intents for a customer message, with confidence and whether policy can answer it."""
        return [
            {"intent": i, "confidence": round(c, 4), "answerable_from_policy": bool(INTENT_DOCS.get(i))}
            for i, c in clf.predict(message, max(1, min(top_k, 10)))
        ]

    @server.tool()
    def search_policy(question: str, top_k: int = 3) -> list[dict]:
        """Find the policy paragraphs most relevant to a question. Each result has an id to cite."""
        top = clf.predict(question, 3)
        docs = sorted({d for i, _ in top for d in INTENT_DOCS.get(i, [])}) or None
        return [{"id": h["id"], "title": h["title"], "text": h["text"]} for h in kb.search(question, max(1, min(top_k, 10)), docs)]

    @server.tool()
    def create_ticket(message: str, intent: str, note: str = "") -> dict:
        """Open a support ticket for a message that needs an account lookup or a human."""
        return tools.create_ticket(message, intent, note)

    return server


if __name__ == "__main__":
    build_server().run()
