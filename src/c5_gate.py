"""C5 gate: exact prompt + exact response for a misroute, then the corrected prompt and its response."""
import json

import mlflow

from config import EVAL40_CSV, LLM_MODEL, LLM_PROVIDER, OUT, ROOT
from data import load
from desk_map import map_desk
from llm import calls_used, llm_call
from prompts import ROUTER_V1, ROUTER_V2
from tracking import start

GATE_ID = 7552825      # Vehicle loan -> routed to Credit reporting by v1
CHECK_ID = 8633377     # second Vehicle loan misroute, same failure pattern

ev = load(EVAL40_CSV).set_index("complaint_id")
before = calls_used()
results = {}
for cid in (GATE_ID, CHECK_ID):
    user = f"Complaint:\n{ev.loc[cid, 'narrative']}"
    v1 = llm_call(LLM_PROVIDER, LLM_MODEL, ROUTER_V1, user, purpose="C3 router v1")  # cached from C3
    v2 = llm_call(LLM_PROVIDER, LLM_MODEL, ROUTER_V2, user, purpose="C5 gate v2")
    results[cid] = {"true": ev.loc[cid, "desk"], "user": user, "v1": v1.strip(), "v2": v2.strip(),
                    "v1_mapped": map_desk(v1), "v2_mapped": map_desk(v2)}

g = results[GATE_ID]
c = results[CHECK_ID]
md = f"""# LLM task gate evidence (C5)

Provider/model: `{LLM_PROVIDER}` / `{LLM_MODEL}`, temperature 0. Eval key: `rudinbose09@gmail.com`.
Complaint `{GATE_ID}` from my eval-40. True desk: **{g['true']}**. Prompt v1 routed it to **{g['v1_mapped']}** (wrong).

## 1. Exact prompt sent (v1)

**System instruction:**
```
{ROUTER_V1}
```

**User message:**
```
{g['user']}
```

## 2. Exact response (v1)
```
{g['v1']}
```

## 3. Critique of prompt v1
1. **The Credit reporting description is a keyword trap with no tie-break rule.** v1 lists "identity theft showing on a report, inquiries" under Credit reporting. This complaint is a fraudulent *auto loan application* that mentions a credit score pull, so the words "credit score" and "without my consent" match the Credit reporting description almost exactly. Nothing in the prompt says what to do when a complaint touches two desks, so the model picked the one whose description it matched most literally.
2. **It never asks the model to identify the product first.** Halden's desks are organised by product, but v1 only gives a list of topics. The product here (an auto loan from Wells Fargo) is stated in the first sentence, yet the prompt doesn't make it the deciding factor. The same failure explains 6 of the 9 v1 misroutes, which were all pulled into Credit reporting because a credit report was mentioned as a consequence.
3. *(minor)* **Vehicle loan is described too narrowly:** "auto loans or auto leases" doesn't say that *applications* for them, including fraudulent ones, belong there.

## 4. Corrected prompt (v2)

**System instruction:**
```
{ROUTER_V2}
```
(User message unchanged.)

## 5. Response to the corrected prompt
```
{g['v2']}
```
Mapped desk: **{g['v2_mapped']}** ({'correct' if g['v2_mapped'] == g['true'] else 'still wrong'}).

### Extra check on a second misroute with the same pattern
Complaint `{CHECK_ID}` (true desk **{c['true']}**, a CarMax credit-sale letter the customer never applied for):
v1 answered `{c['v1']}`, and v2 answered `{c['v2']}` ({'correct' if c['v2_mapped'] == c['true'] else 'still wrong'}).

v2 has only been tested on these two complaints here. Running it on all 40, to check it doesn't push genuine Credit reporting complaints away, is part of the B-tier prompt work.
"""
gate_dir = ROOT / "gate"
gate_dir.mkdir(exist_ok=True)
(gate_dir / "gate_evidence.md").write_text(md, encoding="utf-8")
(OUT / "c5_prompt_v2.txt").write_text(ROUTER_V2, encoding="utf-8")

start()
with mlflow.start_run(run_name="c5_gate_prompt_v2"):
    mlflow.set_tags({"router": "llm", "task": "C5"})
    mlflow.log_params({"provider": LLM_PROVIDER, "model": LLM_MODEL, "gate_complaint": GATE_ID, "check_complaint": CHECK_ID})
    mlflow.log_metrics({"gate_v1_correct": int(g["v1_mapped"] == g["true"]), "gate_v2_correct": int(g["v2_mapped"] == g["true"]),
                        "check_v2_correct": int(c["v2_mapped"] == c["true"])})
    mlflow.log_artifact(str(gate_dir / "gate_evidence.md"))
    mlflow.log_artifact(str(OUT / "c5_prompt_v2.txt"))

print(json.dumps({k: {kk: v[kk] for kk in ("true", "v1", "v2")} for k, v in results.items()}, indent=2))
print("calls this run:", calls_used() - before, "total:", calls_used())
