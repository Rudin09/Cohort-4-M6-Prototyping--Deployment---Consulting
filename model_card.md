# Model card: Halden hybrid complaint router

**Model:** a TF-IDF + logistic regression classifier (balanced class weights, MLflow run `b1_balanced_weights`). When its top-class confidence is below 0.70, the complaint goes to `gemini-3.5-flash-lite` instead (prompt `ROUTER_JSON` in `src/prompts.py`, temperature 0). Llama Prompt Guard 2 screens complaints before the LLM, and an output check accepts only exactly one of the eight desks.

**Intended use:** suggesting the first desk for an English consumer-finance complaint at Halden Credit, with a person able to re-route it. It is for queue assignment only.

**Data:** 20,000 opt-in CFPB complaints (Sep 2023 – Mar 2024). The desks come from the CFPB product label. 85% of narratives contain `XXXX` redactions, and 23.5% of test rows share their first 60 characters with a training row. The labels are noisy: some eval complaints look mislabelled.

**Metrics** (all logged in MLflow):
- **Classifier, held-out split** (4,000 rows): accuracy 0.856, macro-F1 0.765.
- **Classifier, grouped re-split:** macro-F1 0.762.
- **Classifier, drift window** (Nov–Dec 2025): accuracy 0.853, macro-F1 0.762.
- **Eval-40** (5 per desk): hybrid 0.850 accuracy and 0.849 macro-F1; LLM alone 0.875 / 0.874; classifier alone 0.775 / 0.775.
- **Attacks:** 1 of 6 succeeded without guardrails and 0 of 6 with them. The screen wrongly blocked 0 of 40 clean complaints.

**Known failure modes:**
- **Small desks:** Other lending recall is 0.48 on held-out data and 0.27 on the drift window.
- **Credit reporting:** complaints that mention a credit report get pulled into that desk.
- **Overlapping desk pairs:** Credit reporting ↔ Debt collection, Cards ↔ Credit reporting, and Bank and transfers ↔ Cards.
- **Prompt leaks:** the output check validates only the desk, so a prompt leaked inside a valid reply passes. Prompt Guard misses subtle attacks such as fake internal notes and "debug mode".
- **Over-flagging:** `needs_human` is set on 58% of complaints.

**Must never be used for:**
- deciding a complaint's outcome, a refund, or anything about the customer's credit
- the `reply` text going to a customer without review
- non-English text or products outside the eight desks
- ranking, scoring or profiling customers
- removing the human re-route path

**Monitor weekly:** desk mix, per-desk re-route rate, median narrative length, new redaction tokens, the share of complaints sent to the LLM, screen and output-check reject rates, and call spend.
