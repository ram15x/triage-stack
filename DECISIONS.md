# Decisions

**Banking77, not a custom dataset.** Public, 77 intents, balanced test set, so any reader can reproduce the numbers.

**Validation split from train (15%, stratified, seed 0).** The test set is touched once per model. C for logistic regression and the best DistilBERT epoch were chosen on validation only.

**Start with TF-IDF.** It scored 90.8% in seconds. Everything heavier has to beat that number to be worth its cost, and the fine-tune gained 1.3 points for 81 CPU minutes.

**Ensemble by averaging probabilities.** No extra training, and it was the best single result (93.1%).

**Route by confidence, report coverage against accuracy.** One threshold gives a clear trade: at 0.7 the ensemble answers 86% of messages at 97.8%.

**Retrieval gets an intent hint.** Keyword search alone put the right paragraph in the top 3 for 65% of questions; limiting the search to documents of the classifier's top 3 intents raised it to 72%, and the right document was among them 98% of the time.

**Answers must cite paragraph ids, and uncited answers escalate.** The check is mechanical (regex against known ids), so the system fails closed: it prefers sending a person to guessing.

**Account-specific intents get a policy answer plus a ticket.** An early version mapped every intent to documents, which left the ticket route dead; fixed.

**Same code, three delivery surfaces (MCP, HTTP, n8n).** To show the triage logic is separate from how it is called.

**Free tier only; no key in the repo.** The LLM cache is local and git-ignored.

**Test few-shot before dismissing the LLM.** The zero-shot LLM was 10 to 15 points behind. Adding retrieved example messages closed most of that, which tells me the gap was missing context, not weak reasoning. It still does not beat the classifier, so the cheap path stays the default.

## Mistakes worth keeping

- My first "key fact" scorer used a plain substring match and undercounted correct answers (23/40 instead of 37). Non-breaking spaces, "1 %" vs "1 percent" and "$10,000" vs "10,000 USD" fooled it. I read 14 misses by hand, found all correct, then normalised the text and re-scored from the saved answers.
- The first LLM run used `allam-2-7b`, an Arabic model, because my fallback picked the first model alphabetically. The results were poor and are kept in `results/llm_run_allam-2-7b.json` as a negative result. The model chooser now refuses to guess.
- Groq's Cloudflare blocked Python's default User-Agent (error 1010), and reasoning models returned empty text with small token limits. Both are handled in `llm.py` and covered by tests.
- The 120b model's correct answers were escalated because of citation formatting (`【id】`, non-breaking hyphens). The guardrail did its job as written, but the parser was too literal. I fixed it after seeing the results, so the README reports both the original and the re-read numbers.

## Choosing the threshold with a guarantee (Dec 2026)

**Decision:** pick the routing threshold by fixed-sequence testing with an exact binomial bound, not by eye.
**First check was wrong in two ways, and I fixed the check, not the method.** It counted only trials where a threshold was found, which favours lucky calibration samples, and it compared a noisy 1,500-message error to the target as if it were the true rate. The result looked like a broken promise (14.5% against 10% allowed). I added a known-truth test (the true error curve is a formula), which passes, and reported both the raw and the "clearly above" counts. Result: the method holds where the truth is known; on real data the promise is close to its limit because of finite-sample noise.
**What it did not do:** improve accuracy. The old 0.7 default was already a good threshold; the change is that the claim is now certifiable.
