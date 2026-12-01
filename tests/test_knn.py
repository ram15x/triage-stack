import pandas as pd

from triage.knn_llm import Examples, build_prompt


def _train():
    return pd.DataFrame(
        {
            "text": ["my card has not arrived", "where is my new card", "what is the exchange rate", "rate for euros please"],
            "category": ["card_arrival", "card_arrival", "exchange_rate", "exchange_rate"],
        }
    )


def test_examples_are_nearest_within_each_candidate():
    ex = Examples(_train())
    shots = ex.for_intents("when will my card arrive", ["card_arrival", "exchange_rate"], per=1)
    assert shots["card_arrival"][0] in ("my card has not arrived", "where is my new card")
    assert shots["exchange_rate"][0] in ("what is the exchange rate", "rate for euros please")


def test_top_intents_ranks_by_similarity_and_prompt_lists_candidates():
    ex = Examples(_train())
    assert ex.top_intents("euros exchange rate", 2)[0] == "exchange_rate"
    p = build_prompt("hello", {"card_arrival": ["a", "b"], "exchange_rate": ["c"]})
    assert '- card_arrival: "a" | "b"' in p and p.endswith("New message: hello")


def test_rrf_and_search_modes_with_a_stub_embedder(tmp_path):
    import numpy as np

    from triage.kb import KnowledgeBase, rrf

    assert rrf([["a", "b"], ["b", "c"]])[0] == "b"

    class Stub:  # unit vectors keyed on whether the text mentions 'card'
        def encode(self, texts):
            return np.array([[1.0, 0.0] if "card" in t.lower() else [0.0, 1.0] for t in texts])

    kb = KnowledgeBase(embedder=Stub())
    top = kb.search("my card", 3, mode="dense")
    assert top and all("card" in (h["title"] + h["text"]).lower() for h in top)
    assert len(kb.search("exchange rate", 3, mode="hybrid")) == 3
    assert kb.search("card", 2, docs=["fx"], mode="hybrid")[0]["id"].startswith("fx#")
    try:
        KnowledgeBase().search("x", mode="dense")
    except ValueError:
        pass
    else:
        raise AssertionError("dense mode without an embedder should raise")


def test_agent_can_take_context_from_a_retrieval_function():
    from triage.agent import Tools, build_agent
    from triage.classifier import Classifier
    from triage.kb import KnowledgeBase
    from triage.run_llm import fake_llm

    kb = KnowledgeBase()
    seen = []

    def retrieve(msg, docs):
        seen.append((msg, docs))
        return [kb.paras["cards-delivery#1"]]

    res = build_agent(Classifier.trained(), fake_llm(), Tools(kb), retrieve=retrieve).invoke({"message": "How long until my card arrives?"})
    assert seen and [p["id"] for p in res["context"]] == ["cards-delivery#1"] and res["cited"] == ["cards-delivery#1"]


def test_ensemble_classifier_averages_and_reorders_classes():
    import numpy as np

    from triage.classifier import Classifier, EnsembleClassifier

    base = Classifier.trained()
    c0, c1 = base.classes[0], base.classes[1]
    rev = list(reversed(base.classes))  # neural model lists classes in another order
    onehot = np.zeros(len(rev))
    onehot[rev.index(c1)] = 1.0
    ens = EnsembleClassifier(base, lambda text: onehot, rev)
    top = ens.predict("anything at all", 3)
    p = base.model.predict_proba(["anything at all"])[0]
    assert abs(sum(v for _, v in ens.predict("anything at all", len(base.classes))) - 1.0) < 1e-6
    expected = (p[1] + 1.0) / 2
    assert any(name == c1 and abs(v - expected) < 1e-6 for name, v in ens.predict("anything at all", len(base.classes)))
    assert top[0][1] >= top[1][1] >= top[2][1] and c0 in base.classes


def test_agent_without_llm_quotes_policy_and_sends_unsure_messages_to_a_human():
    from triage.agent import Tools, build_agent
    from triage.classifier import Classifier
    from triage.kb import KnowledgeBase

    kb = KnowledgeBase()
    agent = build_agent(Classifier.trained(), None, Tools(kb), threshold=0.5)
    sure = agent.invoke({"message": "How long does it take for my new card to be delivered?"})
    assert sure["outcome"] == "answered" and sure["llm_calls"] == 0 and sure["cited"] and sure["answer"].endswith("]")
    assert set(sure["cited"]) <= {p["id"] for p in sure["context"]}
    unsure = build_agent(Classifier.trained(), None, Tools(kb), threshold=0.99).invoke({"message": "hmm the thing from before"})
    assert unsure["outcome"] == "escalated" and unsure["reason"] == "classifier unsure"
