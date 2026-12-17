"""C3: LLM router on the eval-40 (one call per complaint)."""
import json

import mlflow
import pandas as pd

from classical import score
from config import EVAL40_CSV, LLM_MODEL, LLM_PROVIDER, OUT
from data import load
from desk_map import UNPARSEABLE, map_desk
from llm import calls_used, llm_call
from prompts import ROUTER_V1
from tracking import start

ev = load(EVAL40_CSV)
before = calls_used()
rows = []
for _, r in ev.iterrows():
    raw = llm_call(LLM_PROVIDER, LLM_MODEL, ROUTER_V1, f"Complaint:\n{r['narrative']}", purpose="C3 router v1")
    rows.append({"complaint_id": r["complaint_id"], "desk": r["desk"], "raw_answer": raw.strip(), "pred": map_desk(raw)})

res = pd.DataFrame(rows)
res.to_csv(OUT / "c3_llm_answers.csv", index=False)
metrics = score(res["desk"], res["pred"])
metrics["unparseable"] = int((res["pred"] == UNPARSEABLE).sum())
metrics["calls_this_run"] = calls_used() - before

(OUT / "c3_prompt_v1.txt").write_text(ROUTER_V1, encoding="utf-8")
start()
with mlflow.start_run(run_name="c3_llm_router_v1"):
    mlflow.set_tags({"router": "llm", "task": "C3"})
    mlflow.log_params({"provider": LLM_PROVIDER, "model": LLM_MODEL, "temperature": 0,
                       "prompt": "v1", "mapping_rule": "exact > single substring > UNPARSEABLE"})
    mlflow.log_metrics({f"eval40_{k}": v for k, v in metrics.items()})
    mlflow.log_artifact(str(OUT / "c3_prompt_v1.txt"))
    mlflow.log_artifact(str(OUT / "c3_llm_answers.csv"))
    run_id = mlflow.active_run().info.run_id

out = {"run_id": run_id, "metrics": metrics, "total_calls_used": calls_used()}
(OUT / "c3_result.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
