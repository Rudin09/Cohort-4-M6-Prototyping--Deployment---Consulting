"""Bonus: hybrid router. The classifier answers when it is confident; only unsure
complaints go to the LLM. Zero new calls: LLM answers come from the B3 run (v2 rules).

Threshold is chosen on the held-out split only (never on eval-40): the lowest classifier
confidence at which held-out accuracy of the "kept" complaints reaches 95%.
"""
import json

import mlflow
import numpy as np
import pandas as pd

from classical import build, score
from config import EVAL40_CSV, OUT
from data import load, stratified_split
from tracking import start

winner = json.loads((OUT / "b1_summary.json").read_text())["winner"]
params = json.loads((OUT / f"run_{winner}.json").read_text())["params"]
df = load()
train, test = stratified_split(df)
model = build(params).fit(train["narrative"], train["desk"])

# threshold from held-out data
proba = model.predict_proba(test["narrative"])
conf, hpred = proba.max(1), model.classes_[proba.argmax(1)]
curve = []
for t in np.round(np.arange(0.30, 0.96, 0.05), 2):
    kept = conf >= t
    curve.append({"threshold": float(t), "share_to_llm": round(1 - kept.mean(), 3),
                  "kept_accuracy": round(float((hpred[kept] == test["desk"].values[kept]).mean()), 4)})
curve = pd.DataFrame(curve)
ok = curve[curve["kept_accuracy"] >= 0.95]
T = float(ok["threshold"].min()) if len(ok) else 0.9

# apply to eval-40
ev = load(EVAL40_CSV)
p = model.predict_proba(ev["narrative"])
ev_conf, ev_pred = p.max(1), model.classes_[p.argmax(1)]
llm = pd.read_csv(OUT / "b3_json_answers.csv").set_index("complaint_id")["pred"]
use_llm = ev_conf < T
hybrid = np.where(use_llm, ev["complaint_id"].map(llm).values, ev_pred)
res = pd.DataFrame({"complaint_id": ev["complaint_id"], "desk": ev["desk"], "clf_pred": ev_pred,
                    "clf_conf": ev_conf.round(3), "routed_to_llm": use_llm, "hybrid_pred": hybrid})
res.to_csv(OUT / "bonus_hybrid_eval40.csv", index=False)
curve.to_csv(OUT / "bonus_threshold_curve.csv", index=False)

m = {"threshold": T, "eval40_share_to_llm": round(float(use_llm.mean()), 3),
     "llm_calls_needed_per_1000": round(1000 * float(use_llm.mean())),
     "held_out_share_to_llm": float(curve.loc[curve["threshold"] == T, "share_to_llm"].iloc[0]),
     "hybrid": score(res["desk"], res["hybrid_pred"]),
     "classical_only": score(res["desk"], res["clf_pred"]),
     "llm_only": score(res["desk"], res["complaint_id"].map(llm))}
start()
with mlflow.start_run(run_name="bonus_hybrid_router"):
    mlflow.set_tags({"router": "hybrid", "task": "Bonus"})
    mlflow.log_params({"classifier": winner, "llm_answers": "B3 json (v2 rules)", "threshold": T,
                       "threshold_rule": "min conf with held-out kept accuracy >= 0.95"})
    mlflow.log_metrics({"eval40_share_to_llm": m["eval40_share_to_llm"], "held_out_share_to_llm": m["held_out_share_to_llm"],
                        **{f"eval40_hybrid_{k}": v for k, v in m["hybrid"].items()}})
    mlflow.log_artifact(str(OUT / "bonus_hybrid_eval40.csv"))
    mlflow.log_artifact(str(OUT / "bonus_threshold_curve.csv"))
(OUT / "bonus_hybrid.json").write_text(json.dumps(m, indent=2))
print(json.dumps(m, indent=2)); print(curve)
