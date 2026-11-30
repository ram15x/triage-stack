# n8n workflow

`triage-workflow.json` receives a ticket on a webhook, calls the triage API, and branches on the outcome:

| outcome | what the workflow does |
|---|---|
| `answered` | returns the cited answer (and the ticket id when the agent also opened one) |
| `ticket` | returns the ticket id |
| `escalated` | marks it `needs_human` with the reason; the Telegram node that would notify your team is **disabled** until you add a bot token and chat id |

## Run it
```
python -m triage.api                  # needs GROQ_API_KEY; add --fake to try it without a key
npx n8n import:workflow --input=n8n/triage-workflow.json
npx n8n publish:workflow --id=triageWorkflow01
npx n8n start                         # set N8N_LISTEN_ADDRESS=127.0.0.1 if IPv6 is unavailable
curl -X POST localhost:5678/webhook/ticket -H "Content-Type: application/json" -d '{"message": "How long until my new card arrives?"}'
```

## How it was tested
Imported into n8n 2.x and executed over its webhook. All four outcomes were exercised against `stub_agent.py`
(a stand-in that returns each outcome on demand), and the answered path against the real API with a fake LLM.
The Telegram node was not tested because it needs credentials.
