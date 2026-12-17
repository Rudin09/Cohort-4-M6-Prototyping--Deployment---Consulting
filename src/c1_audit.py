"""C1: audit halden_sample.csv and write the stratified 80/20 split."""
import json

from config import OUT, DESKS
from data import load, opening, stratified_split

df = load()
n = len(df)
lengths = df["narrative"].str.len()

shares = df["desk"].value_counts(normalize=True).reindex(DESKS).round(4)
majority_desk = shares.idxmax()

openings = df["narrative"].map(opening)
open_counts = openings.map(openings.value_counts())
openings_ci = df["narrative"].str.lower().map(opening)
open_counts_ci = openings_ci.map(openings_ci.value_counts())

train, test = stratified_split(df)
train[["complaint_id"]].to_csv(OUT / "split_train_ids.csv", index=False)
test[["complaint_id"]].to_csv(OUT / "split_test_ids.csv", index=False)

top_openings = (openings[open_counts > 1].value_counts().head(5)).to_dict()

audit = {
    "rows": n,
    "desk_counts": df["desk"].value_counts().reindex(DESKS).to_dict(),
    "desk_shares": shares.to_dict(),
    "majority_desk": majority_desk,
    "majority_desk_accuracy_full": round(float(shares.max()), 4),
    "majority_desk_accuracy_test": round(float((test["desk"] == majority_desk).mean()), 4),
    "narrative_len_median": float(lengths.median()),
    "narrative_len_p99": float(lengths.quantile(0.99)),
    "narrative_len_min": int(lengths.min()),
    "narrative_len_max": int(lengths.max()),
    "share_with_XXXX": round(float(df["narrative"].str.contains("XXXX").mean()), 4),
    "narratives_sharing_first60_exact": int((open_counts > 1).sum()),
    "narratives_sharing_first60_case_insensitive": int((open_counts_ci > 1).sum()),
    "distinct_shared_openings_exact": int((openings.value_counts() > 1).sum()),
    "top_shared_openings": top_openings,
    "split": {"train": len(train), "test": len(test), "seed": 42, "stratified_by": "desk",
              "test_desk_counts": test["desk"].value_counts().reindex(DESKS).to_dict()},
}
(OUT / "c1_audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))
