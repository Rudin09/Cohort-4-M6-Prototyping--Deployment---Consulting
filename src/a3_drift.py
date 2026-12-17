"""A3 drift check: compare drift_window.csv (Nov-Dec 2025) with the held-out results.

The model is the B1 winner trained on the same 80% training split, so the drift scores
are directly comparable with its held-out scores (same model, new data).
"""
import json

import mlflow
import pandas as pd

from classical import build, score
from config import DESKS, DRIFT_CSV, OUT
from data import load, stratified_split
from tracking import start

winner = json.loads((OUT / "b1_summary.json").read_text())["winner"]
wrun = json.loads((OUT / f"run_{winner}.json").read_text())
params, held = wrun["params"], wrun["test"]

df = load()
train, test = stratified_split(df)
drift = load(DRIFT_CSV)
model = build(params).fit(train["narrative"], train["desk"])
pred = model.predict(drift["narrative"])
dm = score(drift["desk"], pred)

mix = pd.DataFrame({"held_out_share": test["desk"].value_counts(normalize=True),
                    "drift_share": drift["desk"].value_counts(normalize=True)}).reindex(DESKS).fillna(0).round(4)
mix["change_pts"] = ((mix["drift_share"] - mix["held_out_share"]) * 100).round(1)
recall = pd.DataFrame({
    "held_out_recall": pd.Series(model.predict(test["narrative"]) == test["desk"].values, index=test["desk"].values).groupby(level=0).mean(),
    "drift_recall": pd.Series(pred == drift["desk"].values, index=drift["desk"].values).groupby(level=0).mean(),
}).reindex(DESKS).round(3)

new_tokens = {"scrub>": float(drift["narrative"].str.contains("scrub>").mean()),
              "year>": float(drift["narrative"].str.contains("year>").mean())}
held_tokens = {k: float(test["narrative"].str.contains(k).mean()) for k in new_tokens}

out = {"model": winner, "held_out": {k: held[k] for k in ("accuracy", "macro_f1", "misroutes_per_1000")},
       "drift": dm, "rows": {"held_out": len(test), "drift": len(drift)},
       "median_len": {"held_out": float(test["narrative"].str.len().median()), "drift": float(drift["narrative"].str.len().median())},
       "share_XXXX": {"held_out": round(float(test["narrative"].str.contains("XXXX").mean()), 4),
                      "drift": round(float(drift["narrative"].str.contains("XXXX").mean()), 4)},
       "new_scrub_tokens": {"held_out": held_tokens, "drift": new_tokens},
       "date_range_drift": [str(drift["date_received"].min()), str(drift["date_received"].max())]}
mix.to_csv(OUT / "a3_drift_mix.csv")
recall.to_csv(OUT / "a3_drift_recall.csv")
(OUT / "a3_drift.json").write_text(json.dumps(out, indent=2))

start()
with mlflow.start_run(run_name="a3_drift_check"):
    mlflow.set_tags({"router": "classical", "task": "A3"})
    mlflow.log_params({"model": winner, "trained_on": "stratified 80% train split"})
    mlflow.log_metrics({f"drift_{k}": v for k, v in dm.items()})
    mlflow.log_metrics({"drift_median_len": out["median_len"]["drift"], "held_median_len": out["median_len"]["held_out"]})
    for f in ("a3_drift.json", "a3_drift_mix.csv", "a3_drift_recall.csv"):
        mlflow.log_artifact(str(OUT / f))
print(json.dumps(out, indent=2)); print(mix); print(recall)
