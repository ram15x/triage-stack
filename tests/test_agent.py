import re

import pytest

from triage.agent import CITE, Tools, build_agent
from triage.classifier import Classifier
from triage.kb import KnowledgeBase
from triage.llm import FakeLLM


@pytest.fixture(scope="module")
def parts():
    return Classifier.trained(), KnowledgeBase()


def make_llm(answer=None, pick=None):
    def fn(messages):
        sys_msg, user = messages[0]["content"], messages[-1]["content"]
        if sys_msg.startswith("You label"):
            names = user.split("Intents: ")[1].split("\n")[0].split(", ")
            return pick if pick is not None else names[0]
        ids = re.findall(r"^\[([a-z\-]+#\d+)\]", user, re.MULTILINE)
        return answer(ids) if answer else f"See policy [{ids[0]}]."

    return FakeLLM(fn)


def run(parts, message, llm, threshold=0.7):
    clf, kb = parts
    tools = Tools(kb)
    out = build_agent(clf, llm, tools, threshold=threshold).invoke({"message": message})
    return out, tools


def test_confident_message_never_asks_the_llm_to_classify(parts):
    out, _ = run(parts, "My card has not arrived yet, how long does delivery take?", make_llm())
    assert out["intent_source"] == "classifier" and out["llm_calls"] == 1  # one call: the answer
    assert out["outcome"] == "answered" and out["cited"]


def test_low_confidence_goes_to_llm_with_candidates_only(parts):
    out, _ = run(parts, "something odd happened with my money", make_llm(), threshold=0.99)
    assert out["intent_source"] == "llm" and out["llm_calls"] >= 1


def test_llm_unsure_escalates_with_reason(parts):
    out, tools = run(parts, "blah blah", make_llm(pick="UNSURE"), threshold=0.99)
    assert out["outcome"] == "escalated" and tools.review_queue[0]["reason"] == "llm_unsure"


def test_answer_citing_unknown_paragraph_is_escalated_not_sent(parts):
    out, tools = run(parts, "My card has not arrived yet", make_llm(answer=lambda ids: "Trust me [made-up#9]."))
    assert out["outcome"] == "escalated" and "citation" in out["reason"]
    assert tools.review_queue and tools.review_queue[0]["draft"]


def test_answer_without_any_citation_is_escalated(parts):
    out, _ = run(parts, "My card has not arrived yet", make_llm(answer=lambda ids: "It takes a while."))
    assert out["outcome"] == "escalated"


def test_not_in_policy_is_escalated(parts):
    out, tools = run(parts, "My card has not arrived yet", make_llm(answer=lambda ids: "NOT_IN_POLICY"))
    assert out["outcome"] == "escalated" and tools.review_queue[0]["reason"] == "not answerable from policy"


def test_every_intent_is_either_answerable_or_a_ticket(parts):
    from triage.intents import INTENT_DOCS

    _, kb = parts
    docs = {p.split("#")[0] for p in kb.paras}
    for intent, ds in INTENT_DOCS.items():
        assert set(ds) <= docs, intent
    assert CITE.findall("see [fx#3] and [cards-lost#10]") == ["fx#3", "cards-lost#10"]


def test_account_specific_intent_gets_policy_answer_and_a_ticket(parts):
    out, tools = run(parts, "I was charged twice for the same purchase at a shop", make_llm())
    assert out["outcome"] == "answered" and out["intent"] == "transaction_charged_twice"
    assert out["ticket"]["id"] == "T-0001" and len(tools.tickets) == 1


def test_general_question_does_not_open_a_ticket(parts):
    out, tools = run(parts, "How long until my new card arrives?", make_llm())
    assert out["outcome"] == "answered" and "ticket" not in out and not tools.tickets
