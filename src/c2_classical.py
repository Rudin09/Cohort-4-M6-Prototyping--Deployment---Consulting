"""C2: baseline TF-IDF + logistic regression on the stratified held-out split."""
import json

from classical import BASE, run
from config import EVAL40_CSV
from data import load, stratified_split

df = load()
train, test = stratified_split(df)
eval40 = load(EVAL40_CSV)
_, _, res = run("c2_baseline", BASE, train, test, extra_eval=eval40, tags={"task": "C2"})
print(json.dumps({k: res[k] for k in ("run", "run_id", "test")}, indent=2))
