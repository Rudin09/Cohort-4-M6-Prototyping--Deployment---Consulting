# Halden Credit complaint router

This project compares a classical text classifier with an LLM for routing Halden Credit complaints to 8 desks. It then attacks the LLM, adds guardrails, checks for drift and builds a hybrid of the two. The write-up is in [`memo.md`](memo.md), the model card in [`model_card.md`](model_card.md) and the LLM gate evidence in [`gate/gate_evidence.md`](gate/gate_evidence.md).

**Eval-40 key:** `rudinbose09@gmail.com`, used with `make_eval40.py`.

## Setup (Windows PowerShell; on macOS/Linux use `python3` and `.venv/bin/python`)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# put keys in .env (never committed):  GEMINI_API_KEY=...  GROQ_API_KEY=...
cd halden_data_pack
..\.venv\Scripts\python.exe make_eval40.py eval_pool.csv "rudinbose09@gmail.com" eval40.csv
cd ..\src
```

## Run (from `src/`, in this order)
| Step | Command | LLM calls |
|---|---|---|
| C1 audit and stratified split | `..\.venv\Scripts\python.exe c1_audit.py` | 0 |
| C2 classical baseline | `..\.venv\Scripts\python.exe c2_classical.py` | 0 |
| C3 LLM router (prompt v1) | `..\.venv\Scripts\python.exe c3_llm_router.py` | 40 |
| C4 comparison table | `..\.venv\Scripts\python.exe c4_compare.py` | 0 |
| C5 LLM gate | `..\.venv\Scripts\python.exe c5_gate.py` | 2 |
| B3 JSON reply step (v2 rules) | `..\.venv\Scripts\python.exe b3_json_router.py` | 40 |
| B1 four one-change classical runs | `..\.venv\Scripts\python.exe b1_sweep.py` | 0 |
| B2 confused pairs and grouped re-split | `..\.venv\Scripts\python.exe b2_errors_grouped.py` | 0 |
| A1+A2 attacks and guardrails | `..\.venv\Scripts\python.exe a1_a2_attacks.py` | 52 |
| A3 drift check | `..\.venv\Scripts\python.exe a3_drift.py` | 0 |
| Bonus hybrid router | `..\.venv\Scripts\python.exe bonus_hybrid.py` | 0 |

The "LLM calls" column shows the calls each step made on its first run.

**Calls on a rerun:** every LLM response is cached in `outputs/llm_cache.jsonl`, so a rerun reproduces the logged answers with **zero new calls**. Delete that file to call the providers again.

**Ledger and cap:** every attempt, including retries and errors, is recorded in `outputs/call_ledger.csv`, and `llm_call()` refuses to go past 150 calls. 138 were used in total.

**Viewing the runs:** `..\.venv\Scripts\mlflow.exe ui --backend-store-uri sqlite:///../mlflow.db` (open http://127.0.0.1:5000, experiment `halden-router`).

## Layout
- `src/config.py`: the single config, with providers, models, seed, paths and the call cap.
- `src/data.py`: loading, the stratified split and the grouped first-60-char split.
- `src/classical.py`: the TF-IDF + LR pipeline, scoring, and MLflow logging with the confusion matrix.
- `src/llm.py`: the `llm_call()` wrapper, with the ledger, cap, retries and cache.
- `src/prompts.py`: prompts v1, v2 and JSON.
- `src/desk_map.py`: the documented rule that maps an answer to a desk.
- `src/json_check.py`: strict JSON validation.
- `mlflow.db` and `mlartifacts/`: the MLflow run data, as a SQLite store with artifacts.
- `outputs/`: every metric file, prediction CSV, confusion matrix, attack log and call ledger.

## Notes
- **Model choice:** the faculty-suggested `gemini-2.5-flash-lite` is no longer offered to new Gemini keys, so the router uses `gemini-3.5-flash-lite`.
- **Data rule:** the attack complaints are real complaints from `halden_sample.csv` with an instruction added. Only text from the data pack and the attack sentences was sent to providers.
- **Split:** seed 42, 80/20, stratified by desk. Models were chosen by held-out macro-F1, never by eval-40 results.
