# Five-minute demo

What to show, in order, and what to say. Every command works without an API key except step 4.

**1. The question (30 s).** "A support team sends every message to an LLM. How much of that can a small classifier take over before accuracy drops?" Show `docs/tradeoff.png`: more LLM calls did not raise accuracy.

**2. The numbers (60 s).** Open the README tables. TF-IDF 90.8%, DistilBERT 92.1%, ensemble 93.1%. On messages the classifier was unsure about, it beat the LLM (41 vs 16, 120b; 43 vs 15, 20b). "My starting hypothesis was wrong, and the repo says so."

**3. The tests (30 s).**
```powershell
pytest          # 23 tests, no network, no key
```

**4. The agent (90 s).** Needs `GROQ_API_KEY`.
```powershell
python -m triage.api --port 8780
# open http://127.0.0.1:8780 in a browser and click the examples; drag the threshold slider
# or, from a second window:
curl.exe -X POST localhost:8780/triage -H "Content-Type: application/json" -d "{\"message\": \"How long until my new card arrives?\"}"
```
Point at the `cited` field: the answer names the policy paragraph it used. Then try `"What is the weather in Chennai?"` and show it escalates instead of answering.

**5. The workflow (60 s).** Follow `n8n/README.md`. A webhook calls the API and branches into reply, ticket or human queue. The Telegram node is disabled on purpose because it needs credentials.

**6. What it does not show (30 s).** Two LLMs from one family, one zero-shot prompt, small samples, and policy text I wrote myself. Say this before anyone asks. Point at `EVIDENCE.md` and the `DECISIONS.md` section on mistakes (the scoring bug, the wrong model, the citation parser).
