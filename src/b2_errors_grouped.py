"""B2: top confused desk pairs for the B1 winner, sample misroutes, and a grouped re-split."""
import json

import pandas as pd

from classical import BASE, run
from config import OUT
from data import grouped_split, load, opening, stratified_split

b1 = json.loads((OUT / "b1_summary.json").read_text())
winner = b1["winner"]
params = json.loads((OUT / f"run_{winner}.json").read_text())["params"]

df = load()
train, test = stratified_split(df)
model, pred, _ = run(f"b2_{winner}_refit", params, train, test, tags={"task": "B2", "split": "stratified"})
t = test.assign(pred=pred)
wrong = t[t["desk"] != t["pred"]]

# unordered pairs, ranked by total confusion in both directions
pair = wrong.apply(lambda r: " <-> ".join(sorted([r["desk"], r["pred"]])), axis=1)
top = pair.value_counts().head(3)
samples = []
for p in top.index:
    sub = wrong[pair == p].sample(min(5, (pair == p).sum()), random_state=42)
    for _, r in sub.iterrows():
        samples.append({"pair": p, "complaint_id": r["complaint_id"], "true": r["desk"], "pred": r["pred"],
                        "narrative_start": r["narrative"][:400].replace("\n", " ")})
pd.DataFrame(samples).to_csv(OUT / "b2_confused_samples.csv", index=False)

# grouped re-split: identical first-60-char openings never straddle train/test
gtr, gte = grouped_split(df)
leak = len(set(gtr["narrative"].map(opening)) & set(gte["narrative"].map(opening)))
_, _, gres = run(f"b2_{winner}_grouped", params, gtr, gte, tags={"task": "B2", "split": "grouped_first60"})

strat_open = set(train["narrative"].map(opening))
test_shared = int(test["narrative"].map(opening).isin(strat_open).sum())

out = {"winner": winner, "top_pairs": top.to_dict(),
       "stratified": json.loads((OUT / f"run_b2_{winner}_refit.json").read_text())["test"],
       "grouped": gres["test"], "grouped_sizes": {"train": len(gtr), "test": len(gte)},
       "grouped_openings_shared_across_split": leak,
       "stratified_test_rows_whose_opening_is_in_train": test_shared}
(OUT / "b2_summary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
