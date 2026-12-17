"""C4: compare classical and LLM routers on the same eval-40."""
import json

import pandas as pd

from classical import score
from config import DESKS, EVAL40_CSV, OUT
from data import load

ev = load(EVAL40_CSV)
shares = pd.Series(json.loads((OUT / "c1_audit.json").read_text())["desk_shares"])
c2 = json.loads((OUT / "run_c2_baseline.json").read_text())

routers = {
    "Majority desk (always Credit reporting)": ev[["complaint_id", "desk"]].assign(pred="Credit reporting"),
    "Classical (TF-IDF + LR, C2 baseline)": pd.read_csv(OUT / "eval40_pred_c2_baseline.csv"),
    "LLM (gemini-3.5-flash-lite, prompt v1)": pd.read_csv(OUT / "c3_llm_answers.csv"),
}

rows, per_desk = [], {}
for name, p in routers.items():
    m = score(p["desk"], p["pred"])
    recall = p.assign(ok=p["desk"] == p["pred"]).groupby("desk")["ok"].mean().reindex(DESKS)
    per_desk[name] = recall
    # eval-40 is balanced (5 per desk); reweight per-desk recall by Halden's real desk mix
    mix_acc = float((recall * shares.reindex(DESKS)).sum())
    to_cr = int(((p["pred"] == "Credit reporting") & (p["desk"] != "Credit reporting")).sum())
    rows.append({"router": name, "eval40_accuracy": m["accuracy"], "eval40_macro_f1": m["macro_f1"],
                 "eval40_misroutes_per_1000": m["misroutes_per_1000"],
                 "mix_weighted_misroutes_per_1000": round(1000 * (1 - mix_acc), 1),
                 "wrongly_sent_to_credit_reporting": to_cr})

table = pd.DataFrame(rows)
pd_tab = pd.DataFrame(per_desk).round(2)
table.to_csv(OUT / "c4_comparison.csv", index=False)
pd_tab.to_csv(OUT / "c4_per_desk_recall.csv")

md = ["| Router | Accuracy | Macro-F1 | Misroutes / 1,000 (eval-40) | Misroutes / 1,000 (re-weighted to Halden mix) |",
      "|---|---|---|---|---|"]
for r in rows:
    md.append(f"| {r['router']} | {r['eval40_accuracy']:.3f} | {r['eval40_macro_f1']:.3f} | "
              f"{r['eval40_misroutes_per_1000']:.0f} | {r['mix_weighted_misroutes_per_1000']:.0f} |")
md.append(f"\nClassical on the 4,000-row held-out split for reference: accuracy {c2['test']['accuracy']}, "
          f"macro-F1 {c2['test']['macro_f1']}, {c2['test']['misroutes_per_1000']:.0f} misroutes / 1,000.")
md.append("\nPer-desk recall on eval-40 (5 complaints each):\n")
md.append("| Desk | " + " | ".join(pd_tab.columns) + " |")
md.append("|---|" + "---|" * len(pd_tab.columns))
for d, r in pd_tab.iterrows():
    md.append(f"| {d} | " + " | ".join(f"{v:.1f}" for v in r) + " |")
(OUT / "c4_comparison.md").write_text("\n".join(md), encoding="utf-8")

# misrouted complaints, used to choose the C5 gate example
llm = routers["LLM (gemini-3.5-flash-lite, prompt v1)"].merge(ev[["complaint_id", "narrative"]], on="complaint_id")
llm[llm["desk"] != llm["pred"]].to_csv(OUT / "c3_llm_misroutes.csv", index=False)
print("\n".join(md))
