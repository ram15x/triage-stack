"""Ticket triage agent as a LangGraph state machine.

    classify -> (confident?) -> answer | llm_classify -> answer | escalate
    answer -> validate citations -> done | escalate

Every decision that the cheap model can make, it makes; the LLM is called only for the uncertain tail, and only
with the classifier's top candidates and the few policy documents those candidates point to. Anything the agent
cannot answer with a verifiable citation goes to a human queue with the reason. `Tools` is the same interface the
MCP server exposes, so the agent can run against local functions or an MCP client.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .classifier import Classifier
from .intents import ACCOUNT_SPECIFIC, INTENT_DOCS
from .kb import KnowledgeBase

CITE = re.compile(r"\[([a-z\-]+#\d+)\]")


def find_cites(text: str) -> list[str]:
    """Paragraph ids cited in an answer. Tolerates what larger models emit: 【id】 brackets, spaces inside the
    brackets and non-breaking hyphens (found when gpt-oss-120b's correct answers were escalated over formatting)."""
    t = (text or "").replace("【", "[").replace("】", "]").replace("\u2011", "-").replace("\u2010", "-")
    t = re.sub(r"\[\s+", "[", t)
    t = re.sub(r"\s+\]", "]", t)
    return CITE.findall(t)


CLASSIFY_SYSTEM = (
    "You label customer messages for a bank. Choose the single best intent from the list. "
    "Reply with only the intent name exactly as written, or UNSURE if none fits."
)
ANSWER_SYSTEM = (
    "You are a bank support assistant. Answer the customer using ONLY the policy paragraphs provided. "
    "Be brief (at most 3 sentences). After each fact, cite the paragraph id in square brackets, like [fx#3]. "
    "If the paragraphs do not answer the question, reply exactly NOT_IN_POLICY."
)


@dataclass
class Tools:
    """What the agent may do besides think. The MCP server wraps the same methods."""

    kb: KnowledgeBase
    tickets: list[dict] = field(default_factory=list)
    review_queue: list[dict] = field(default_factory=list)
    n_tickets: int = 0
    n_reviews: int = 0

    def lookup_policy(self, docs: list[str]) -> list[dict]:
        return [p for pid, p in self.kb.paras.items() if pid.split("#")[0] in docs]

    def create_ticket(self, message: str, intent: str, note: str = "") -> dict:
        self.n_tickets += 1
        t = {"id": f"T-{self.n_tickets:04d}", "message": message, "intent": intent, "note": note}
        self.tickets.append(t)
        del self.tickets[:-500]  # a long-running public server should not grow without bound
        return t

    def request_review(self, message: str, reason: str, draft: str = "") -> dict:
        self.n_reviews += 1
        r = {"id": f"R-{self.n_reviews:04d}", "message": message, "reason": reason, "draft": draft}
        self.review_queue.append(r)
        del self.review_queue[:-500]
        return r


class State(TypedDict, total=False):
    message: str
    candidates: list[tuple[str, float]]
    intent: str
    intent_source: str  # "classifier" | "llm"
    context: list[dict]
    answer: str
    cited: list[str]
    outcome: str  # "answered" | "ticket" | "escalated"
    reason: str
    ticket: dict
    llm_calls: int


def build_agent(clf: Classifier, llm: Any | None, tools: Tools, threshold: float = 0.7, n_docs: int = 3, retrieve: Any = None):
    def classify(s: State) -> State:
        return {"candidates": clf.predict(s["message"], 5), "llm_calls": 0}

    def route_after_classify(s: State) -> str:
        if s["candidates"][0][1] >= threshold:
            return "accept"
        return "ask_llm" if llm is not None else "unsure"

    def unsure(s: State) -> State:  # no LLM available (public demo): a person decides
        tools.request_review(s["message"], "classifier unsure", "")
        return {"outcome": "escalated", "reason": "classifier unsure", "intent_source": "classifier"}

    def accept(s: State) -> State:
        return {"intent": s["candidates"][0][0], "intent_source": "classifier"}

    def ask_llm(s: State) -> State:
        names = [c for c, _ in s["candidates"]]
        r = llm.chat(
            [
                {"role": "system", "content": CLASSIFY_SYSTEM},
                {"role": "user", "content": f"Intents: {', '.join(names)}\n\nMessage: {s['message']}"},
            ],
            max_tokens=20,
        )
        pick = r.text.strip().strip("`'\" .").split()[0] if r.text.strip() else ""
        if pick in names:
            return {"intent": pick, "intent_source": "llm", "llm_calls": s["llm_calls"] + 1}
        return {"intent": "", "intent_source": "llm", "llm_calls": s["llm_calls"] + 1, "reason": "llm_unsure"}

    def route_after_intent(s: State) -> str:
        if not s.get("intent"):
            return "escalate"
        return "answer" if INTENT_DOCS.get(s["intent"]) else "ticket"

    def answer(s: State) -> State:
        docs: list[str] = []
        for c, _ in s["candidates"][:n_docs]:
            docs += INTENT_DOCS.get(c, [])
        docs = sorted(set(INTENT_DOCS.get(s["intent"], []) + docs))
        if llm is None:  # no LLM: search only the documents of the chosen intent, so the quoted paragraph is on topic
            ctx = (
                retrieve(s["message"], INTENT_DOCS.get(s["intent"], docs))
                if retrieve
                else tools.kb.search(s["message"], 3, docs=INTENT_DOCS.get(s["intent"], docs))
            )
        else:
            ctx = retrieve(s["message"], docs) if retrieve else tools.lookup_policy(docs)
        if llm is None:  # extractive answer: quote the closest policy paragraph instead of having an LLM write one
            top = ctx[:1]
            return {"context": ctx, "answer": " ".join(f"{p['text']} [{p['id']}]" for p in top), "llm_calls": 0}
        text = "\n".join(f"[{p['id']}] {p['text']}" for p in ctx)
        r = llm.chat(
            [{"role": "system", "content": ANSWER_SYSTEM}, {"role": "user", "content": f"Paragraphs:\n{text}\n\nCustomer: {s['message']}"}],
            max_tokens=220,
        )
        return {"context": ctx, "answer": r.text.strip(), "llm_calls": s["llm_calls"] + 1}

    def validate(s: State) -> str:
        a = s["answer"]
        if not a or a.startswith("NOT_IN_POLICY"):
            return "escalate"
        provided = {p["id"] for p in s["context"]}
        cited = find_cites(a)
        return "done" if cited and set(cited) <= provided else "escalate"

    def done(s: State) -> State:
        out: State = {"outcome": "answered", "cited": find_cites(s["answer"])}
        if s["intent"] in ACCOUNT_SPECIFIC:  # the policy explains the rule; a person still has to look at the account
            out["ticket"] = tools.create_ticket(s["message"], s["intent"], "answered from policy; needs account lookup")
        return out

    def ticket(s: State) -> State:
        return {"outcome": "ticket", "ticket": tools.create_ticket(s["message"], s["intent"], "needs account lookup or action")}

    def escalate(s: State) -> State:
        reason = s.get("reason") or (
            "not answerable from policy"
            if s.get("answer", "").startswith("NOT_IN_POLICY")
            else "no valid citation"
            if s.get("answer")
            else "intent unclear"
        )
        tools.request_review(s["message"], reason, s.get("answer", ""))
        return {"outcome": "escalated", "reason": reason}

    g = StateGraph(State)
    for name, fn in (
        ("classify", classify),
        ("accept", accept),
        ("ask_llm", ask_llm),
        ("unsure", unsure),
        ("answer", answer),
        ("done", done),
        ("ticket", ticket),
        ("escalate", escalate),
    ):
        g.add_node(name, fn)
    g.add_edge(START, "classify")
    g.add_conditional_edges("classify", route_after_classify, {"accept": "accept", "ask_llm": "ask_llm", "unsure": "unsure"})
    g.add_conditional_edges("accept", route_after_intent, {"answer": "answer", "ticket": "ticket", "escalate": "escalate"})
    g.add_conditional_edges("ask_llm", route_after_intent, {"answer": "answer", "ticket": "ticket", "escalate": "escalate"})
    g.add_conditional_edges("answer", validate, {"done": "done", "escalate": "escalate"})
    for n in ("done", "ticket", "escalate", "unsure"):
        g.add_edge(n, END)
    return g.compile()
