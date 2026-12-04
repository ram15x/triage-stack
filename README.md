# triage-stack

[![ci](https://github.com/ram15x/triage-stack/actions/workflows/ci.yml/badge.svg)](https://github.com/ram15x/triage-stack/actions/workflows/ci.yml)

A bank support-message triage system, built end to end to answer one measured question:

> **How much of the work can small, cheap models take from an LLM before accuracy drops?**

Short answer, on this data: **almost all of it.** A TF-IDF model, a fine-tuned DistilBERT and their ensemble classify Banking77 messages better than a zero-shot LLM, and sending the classifier's uncertain messages to the LLM made accuracy worse, not better. The LLM earned its place somewhere else: writing short answers that cite the bank's policy text, with a check that refuses to send an answer that cites nothing.

![accuracy vs LLM calls](docs/tradeoff.png)

## Results

Banking77 (77 intents). Test set: 3,080 messages, 40 per intent. Intervals are 95% Wilson.

| Classifier | Test accuracy (all 3,080) | Answers on its own at confidence ≥ 0.7 | Accuracy of those answers |
|---|---|---|---|
| TF-IDF + logistic regression | 90.8% (89.7–91.8) | 80% | 97.7% |
| DistilBERT fine-tuned (81 min on CPU) | 92.1% (91.1–93.0) | 94% | 95.2% |
| Ensemble (mean of probabilities) | 93.1% | 86% | 97.8% |

The LLM tests used two models on Groq's free tier, `openai/gpt-oss-20b` and `openai/gpt-oss-120b`, on the same random samples (20b / 120b):

| Test | Result |
|---|---|
| LLM alone, all 77 intents in the prompt (200 messages) | 81.0% (75.0–85.8) / 85.0% (79.4–89.3) |
| Messages the TF-IDF model was unsure about (confidence < 0.9, n=237): classifier vs LLM choosing among its top 5 | classifier 78.9% vs LLM 67.1% / 68.4%. Classifier alone right 43 times, LLM alone right 15 (p = 0.0003); with 120b, 41 vs 16 (p = 0.0013) |
| Same, ensemble (n=163) | classifier 79.8% vs LLM 63.8% / 63.8%; 35 vs 9 (p = 0.0001) / 33 vs 7 (p < 0.0001) |
| Same, fine-tuned (n=72) | classifier 55.6% vs LLM 50.0% / 54.2%; 13 vs 9 / 10 vs 9 (p = 0.52 / 1.0, too few to tell) |
| Few-shot: same uncertain messages, but the LLM sees the 2 most similar training messages for each candidate intent (TF-IDF model, n=237) | classifier 78.9% vs LLM 83.1% (zero-shot was 68.4%). Classifier alone right 12, LLM alone right 22 (p = 0.12, not significant) |
| Same few-shot test, ensemble (n=163) | classifier 79.8% vs LLM 78.5% (zero-shot was 63.8%). 10 vs 8 (p = 0.81, a tie) |
| Agent on 40 policy questions | 20b: 37 answered, 3 escalated; 37/40 cited the right paragraph and contained the key fact. 120b: 29 answered, 11 escalated (see note below) |
| Agent on 61 out-of-scope messages | 0 wrongly answered |

**Note on 120b.** It wrote correct answers, but 10 of its 11 escalations were refused by my citation check because it wrote `【id】` brackets or non-breaking hyphens instead of `[id]`. I made the parser tolerant afterwards (`find_cites`, with a test). Re-reading the saved answers, 9 of those 10 cite the right paragraph and 1 cites the wrong one (correctly refused). The 29/40 above is the number the original check produced; I have not re-run the agent with the new parser.

**What few-shot changed.** Showing the LLM real example messages for each candidate intent lifted it by about 15 points (68% to 83% and 64% to 79% on the same messages). That closes the gap to the classifier but does not beat it: the difference is not significant for either classifier. Against the stronger ensemble it is a tie. The TF-IDF comparison flatters the LLM a little, because the examples are picked by TF-IDF similarity too. The no-classifier few-shot test (`knn_only`) has not been run yet.

The starting hypothesis ("the LLM handles the hard tail") is **not supported** here: the classifiers win or tie in every comparison I ran. See [EVIDENCE.md](EVIDENCE.md) for how each number was produced and what it does not show.

## What it costs

At Groq's listed price for `gpt-oss-120b` ($0.15 per million input tokens, $0.60 per million output; the free tier is what I used, so I paid nothing), measured from the tokens in the runs:

| Routing | Accuracy (sample of 600) | LLM calls per 1000 messages | About per 1000 messages |
|---|---|---|---|
| Ensemble alone | 93.5% | 0 | $0 |
| Ensemble, LLM when confidence < 0.7 | 92.0% | 132 | $0.007 |
| Ensemble, LLM when confidence < 0.9 | 89.2% | 272 | $0.014 |
| LLM alone (all 77 intents in the prompt, 200 messages) | 85.0% | 1000 | $0.10 |

The cheapest option here is also the most accurate one. Prices change; override them with `python -m triage.evaluate --price 0.075,0.30`.

## Retrieval: embeddings beat keywords

Does the right policy paragraph appear in the top 3 results? 40 questions I wrote, each with one gold paragraph (`python -m triage.eval_retrieval --dense`):

| Method | Top 1 | Top 3 |
|---|---|---|
| Keyword search (BM25) | 55% | 65% |
| Keyword + intent hint | 60% | 72% |
| **MiniLM embeddings** | **78%** | **88%** (74–95) |
| Embeddings + intent hint | 75% | 88% |
| Keyword and embeddings fused (RRF) | 72% | 82% |

Embeddings alone won. Fusing with keywords made it worse, and the classifier's intent hint did not help embeddings. With 40 questions the intervals overlap, so read this as "clearly better than keywords", not as a ranking of the embedding variants.

The agent as first released did not use search at all: it gave the LLM every paragraph of the likely documents (about 12 paragraphs per question). `triage.run_agent --context dense` gives it the 4 closest paragraphs instead.

## A promise instead of a threshold

Until now the confidence threshold was picked by eye. `python -m triage.conformal` picks it with a statistical guarantee: the lowest threshold at which, with 90% confidence, at most a chosen share of the messages the classifier handles alone are wrong. It tests thresholds from strictest to loosest and stops at the first one that fails (fixed-sequence testing, as in Learn-then-Test), using an exact binomial bound, so checking many thresholds costs nothing extra. It runs on the saved test probabilities, so it needs no model and no API key.

To check the promise, I calibrated on a random half of the 3,080 test messages and measured on the other half, 300 times:

| Target (wrong among handled) | Model | Promise could be made | Messages handled | Wrong among handled | Realized error above target |
|---|---|---|---|---|---|
| 2% | TF-IDF baseline | 221 of 300 | 73.7% | 1.50% | 11.3% of trials |
| 5% | TF-IDF baseline | 300 of 300 | 89.1% | 4.16% | 12.7% of trials |
| 5% | Ensemble | 152 of 300 | 94.8% | 4.18% | 6.3% of trials |
| 1% | either | almost never | | | |

What this does and does not show:

- **It does not make the system more accurate.** My hand-picked 0.7 already handled 80.4% of messages at 2.26% wrong. What is new is that "at most 5% wrong" is now a claim with a test behind it, where before it was a number I liked.
- **The realized error lands above the target in about 11-13% of trials at 2% and 5%.** The promise is about the true error rate, and the held-out half is only about 1,500 messages, so its own error wobbles by about half a point. Counting only trials clearly above the target (more than two standard errors), it is 1% or less. The method itself is checked where the true rate is known exactly: `tests/test_conformal.py` draws from a model with a known error curve and requires the promise to fail no more than 10% of the time.
- **Some promises cannot be made.** With 1,540 calibration messages, 1% is out of reach for both models, and 2% for the ensemble. Asking for a promise the data cannot support returns nothing, which is the right answer.
- **The guarantee covers data like the test set.** Real customers who write differently, or messages outside the 77 intents (the out-of-scope case), are not covered. It is also an average over messages: one intent can be much worse than the rest.
- The thresholds shown in the demo come from calibrating on all 3,080 messages and are rounded up to the slider's 0.05 steps, which only makes them stricter.

## What is in the stack

| Piece | Where | What it does |
|---|---|---|
| Data and baseline | `src/triage/data.py`, `baseline.py` | Banking77, validation split, TF-IDF + LR, coverage-vs-accuracy curve |
| Fine-tuning | `src/triage/finetune.py` | DistilBERT, 6 epochs, best epoch by validation |
| Retrieval (RAG) | `src/triage/kb.py`, `dense.py`, `kb/` | LlamaIndex BM25 or MiniLM embeddings over 54 policy paragraphs, optionally narrowed to the documents of the classifier's top-3 intents |
| Agent | `src/triage/agent.py` | LangGraph: classify → accept, or ask the LLM → answer with citations → validate → done / ticket / escalate |
| LLM client | `src/triage/llm.py` | OpenAI-compatible, disk cache, retries, model listing, preflight |
| MCP server | `src/triage/mcp_server.py` | Tools: `classify_message`, `search_policy`, `create_ticket` |
| HTTP API | `src/triage/api.py` | `POST /triage` |
| Automation | `n8n/` | Webhook → triage → reply / open ticket / queue for human (tested on n8n 2.x) |
| Web demo | `src/triage/static/index.html`, served by `api.py` | Type a message, watch the routing trace |
| Evaluation | `src/triage/evaluate.py`, `plot.py` | Tables, paired sign tests, figure |

```mermaid
flowchart LR
    M[message] --> C[classifier: TF-IDF / DistilBERT / ensemble]
    C -->|confidence high| A[answer from policy + cite]
    C -->|confidence low| L[LLM picks among top-5 intents]
    L --> A
    A --> V{cites a real paragraph?}
    V -->|yes| R[reply]
    V -->|account-specific| T[reply + ticket]
    V -->|no| H[escalate to human]
```

## Try it in a browser

```powershell
python -m triage.api --fake      # no API key needed; drop --fake to use the real LLM
python -m triage.api --classifier ensemble --retrieval dense   # best classifier and embedding search (needs torch)
```

Open http://127.0.0.1:8780. Type a message and the page shows the classifier's top intents, whether the LLM was asked, which policy paragraphs it was given and cited, and the outcome. A slider changes the confidence threshold per request. With `--fake` the "LLM" is a stub that always picks the first candidate and cites the first paragraph, so use it to see the flow, not the quality.

![Triage Desk: a message routed through classifier, policy search and outcome](docs/demo.gif)

## Run it

```powershell
python -m venv .venv; .venv\Scripts\activate
pip install -e ".[dev]"            # add ".[finetune]" for DistilBERT, ".[plot]" for the figure
pytest                             # 37 tests, no network, no API key
python -m triage.baseline          # downloads Banking77 from GitHub, ~1 min
python -m triage.finetune          # ~80 min on CPU
$env:GROQ_API_KEY = "..."          # free key from console.groq.com
python -m triage.llm --list        # models your key can use
python -m triage.run_llm --model openai/gpt-oss-20b
python -m triage.evaluate; python -m triage.plot
```

`python -m triage.api --fake` and `python -m triage.run_llm --fake` run the whole flow with a fake LLM, so you can try the wiring without a key.

## Limits you should know about

- **Two LLMs from one family, one zero-shot prompt.** The bigger model scored 4 points higher alone (85% vs 81%) but lost to the classifiers by the same margin on the uncertain messages. `qwen3.8-27b` and few-shot prompts were not tested.
- **Small samples for the LLM stages** (600 / 200 / 40 / 61), so the intervals are wide.
- **The policy documents, the 40 questions and the 61 out-of-scope messages were all written by me.** The bank is fictional. Same-author bias makes the agent numbers friendlier than real traffic would be.
- **Banking77 is clean and balanced.** Real tickets are messier.
- The agent uses the TF-IDF classifier only; the ensemble needs torch at inference.
- Not run against a real bank, real customers or real money. Not production code.

License: MIT.
