"""B1: classical runs changing ONE thing at a time vs the C2 baseline. Winner by held-out macro-F1."""
import json

from classical import BASE, run
from config import EVAL40_CSV, OUT
from data import load, stratified_split

df = load()
train, test = stratified_split(df)
eval40 = load(EVAL40_CSV)

variants = {
    "b1_balanced_weights": {"class_weight": "balanced"},
    "b1_unigrams_only": {"ngram_range": [1, 1]},
    "b1_C_1": {"C": 1.0},
    "b1_min_df_5": {"min_df": 5},
}
summary = [{"run": "c2_baseline", "changed": "-", **json.loads((OUT / "run_c2_baseline.json").read_text())["test"]}]
for name, change in variants.items():
    params = {**BASE, **change}
    _, _, res = run(name, params, train, test, extra_eval=eval40, tags={"task": "B1", "changed": json.dumps(change)})
    summary.append({"run": name, "changed": json.dumps(change), **res["test"]})

# selection uses the held-out split only; eval-40 is reported but never used to choose
winner = max(summary, key=lambda r: r["macro_f1"])
out = {"runs": summary, "winner": winner["run"], "selection_metric": "held-out macro_f1"}
(OUT / "b1_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
