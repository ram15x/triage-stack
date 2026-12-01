---
title: Triage Desk
emoji: 🏦
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Bank support triage that shows how each message is routed
---

A demo of [triage-stack](https://github.com/ram15x/triage-stack): a bank support-message triage system built to measure how much of the work small models can take from an LLM.

This public demo runs **without an LLM**. A TF-IDF classifier (90.8% on Banking77) picks the intent, the closest policy paragraph is found with embedding search and quoted, account-specific intents open a ticket, and messages the classifier is unsure about go to a person. The bank and its policies are fictional.

Code, results and the evidence behind every number: https://github.com/ram15x/triage-stack
