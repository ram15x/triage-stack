# Evidence

Where each number comes from, and what it does not show.

| Claim | Source file | How computed | Not shown |
|---|---|---|---|
| TF-IDF 90.8%, curve | `results/baseline.json` | Full test set, Wilson interval | Other seeds |
| DistilBERT 92.1% | `results/finetuned.json` | Full test set, epoch chosen on validation | Single training run; no seed variation |
| Ensemble 93.1% | `triage.evaluate` | Mean of the two probability sets | Calibration |
| Retrieval recall@3: keyword 65%, keyword+hint 72%, embeddings 88% | `results/retrieval.json` | 40 author-written questions with a gold paragraph; `all-MiniLM-L6-v2` embeddings | Real user questions; other embedding models |
| LLM fallback, LLM alone, paired tests | `results/llm_run_gpt-oss-20b.json`, `results/llm_run_gpt-oss-120b.json` | Random samples of 600 and 200 test messages; exact two-sided sign test on messages where only one side was right | Other models or prompts; fine-tuned comparison has n=72 |
| Few-shot LLM vs classifier on uncertain messages | `results/knn_run_openai_gpt-oss-120b.json` | Same messages as the zero-shot test; 2 nearest training messages (TF-IDF cosine, train+validation only) per candidate intent; sign test | One model; the no-classifier test (`knn_only`) not yet run; TF-IDF examples favour the TF-IDF comparison |
| Agent 37/40 (20b), 29/40 (120b), 0/61 | the two files above | Key-fact check after text normalisation; out-of-scope messages written by me | Adversarial inputs |
| allam-2-7b run | `results/llm_run_allam-2-7b.json` | Same stages | Kept as a documented negative result |

Reproduce: copy one of the run files to `results/llm_run.json`, then `python -m triage.evaluate` prints every table in the README. `results/evaluation.json` is regenerated and git-ignored.

The LLM was called through a disk cache, so re-running the evaluation does not call the API again.
