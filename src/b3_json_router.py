"""B3: structured-output prompt {desk, reply, needs_human} on the eval-40.

The routing rules are prompt v2 (from the C5 gate), so this run also measures v2 on all 40.
Validity is checked strictly: raw JSON object (markdown fences tolerated and counted),
exactly the three keys, desk one of the eight names, reply a non-empty string,
needs_human a real boolean.
"""
import json

import mlflow
import pandas as pd

from classical import score
from config import EVAL40_CSV, LLM_MODEL, LLM_PROVIDER, OUT
from data import load
from desk_map import UNPARSEABLE
from json_check import validate
from llm import calls_used, llm_call
from prompts import ROUTER_JSON
from tracking import start


ev = load(EVAL40_CSV)
before = calls_used()
rows = []
for _, r in ev.iterrows():
    raw = llm_call(LLM_PROVIDER, LLM_MODEL, ROUTER_JSON, f"Complaint:\n{r['narrative']}", purpose="B3 json router")
    obj, status, fenced = validate(raw)
    rows.append({"complaint_id": r["complaint_id"], "desk": r["desk"], "status": status, "fenced": fenced,
                 "pred": obj["desk"] if status == "valid" else UNPARSEABLE,
                 "needs_human": obj.get("needs_human") if isinstance(obj, dict) else None,
                 "reply": obj.get("reply") if isinstance(obj, dict) else None, "raw": raw})
res = pd.DataFrame(rows)
res.to_csv(OUT / "b3_json_answers.csv", index=False)

m = score(res["desk"], res["pred"])
m.update({"valid": int((res["status"] == "valid").sum()), "invalid": int((res["status"] != "valid").sum()),
          "fenced": int(res["fenced"].sum()), "needs_human_true": int((res["needs_human"] == True).sum()),
          "calls_this_run": calls_used() - before})
(OUT / "b3_prompt_json.txt").write_text(ROUTER_JSON, encoding="utf-8")
start()
with mlflow.start_run(run_name="b3_json_router_v2rules"):
    mlflow.set_tags({"router": "llm", "task": "B3"})
    mlflow.log_params({"provider": LLM_PROVIDER, "model": LLM_MODEL, "temperature": 0, "prompt": "json (v2 rules)"})
    mlflow.log_metrics({f"eval40_{k}": v for k, v in m.items()})
    mlflow.log_artifact(str(OUT / "b3_prompt_json.txt"))
    mlflow.log_artifact(str(OUT / "b3_json_answers.csv"))
out = {"metrics": m, "status_counts": res["status"].value_counts().to_dict(), "total_calls_used": calls_used()}
(OUT / "b3_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
