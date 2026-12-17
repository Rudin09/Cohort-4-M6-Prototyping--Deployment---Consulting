"""TF-IDF + logistic regression router, scored and logged to MLflow."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.pipeline import Pipeline

from config import DESKS, OUT, SEED
from tracking import start


def build(params):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=tuple(params["ngram_range"]), min_df=params["min_df"],
            max_features=params["max_features"], sublinear_tf=params["sublinear_tf"],
            lowercase=True, strip_accents="unicode")),
        ("lr", LogisticRegression(
            C=params["C"], class_weight=params["class_weight"],
            max_iter=2000, random_state=SEED)),
    ])


BASE = {"ngram_range": [1, 2], "min_df": 2, "max_features": 50000,
        "sublinear_tf": True, "C": 4.0, "class_weight": None}


def score(y_true, y_pred):
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, labels=DESKS, average="macro", zero_division=0), 4),
            "misroutes_per_1000": round(1000 * (1 - accuracy_score(y_true, y_pred)), 1)}


def run(name, params, train, test, extra_eval=None, tags=None):
    start()
    model = build(params).fit(train["narrative"], train["desk"])
    pred = model.predict(test["narrative"])
    metrics = score(test["desk"], pred)
    cm = confusion_matrix(test["desk"], pred, labels=DESKS)
    cm_df = pd.DataFrame(cm, index=DESKS, columns=DESKS)

    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"router": "classical", **(tags or {})})
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_params({"n_train": len(train), "n_test": len(test), "seed": SEED})
        mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items()})
        cm_path = OUT / f"cm_{name}.csv"
        cm_df.to_csv(cm_path)
        mlflow.log_artifact(str(cm_path))
        fig, ax = plt.subplots(figsize=(9, 8))
        ConfusionMatrixDisplay(cm, display_labels=DESKS).plot(ax=ax, xticks_rotation=45, colorbar=False)
        ax.set_title(f"{name}  acc={metrics['accuracy']}  macroF1={metrics['macro_f1']}")
        fig.tight_layout()
        png = OUT / f"cm_{name}.png"
        fig.savefig(png, dpi=110)
        plt.close(fig)
        mlflow.log_artifact(str(png))
        if extra_eval is not None:
            ep = model.predict(extra_eval["narrative"])
            em = score(extra_eval["desk"], ep)
            mlflow.log_metrics({f"eval40_{k}": v for k, v in em.items()})
            metrics["eval40"] = em
            pd.DataFrame({"complaint_id": extra_eval["complaint_id"], "desk": extra_eval["desk"],
                          "pred": ep}).to_csv(OUT / f"eval40_pred_{name}.csv", index=False)
        run_id = mlflow.active_run().info.run_id

    result = {"run": name, "run_id": run_id, "params": params, "test": metrics,
              "confusion_matrix": cm_df.to_dict()}
    (OUT / f"run_{name}.json").write_text(json.dumps(result, indent=2))
    return model, pred, result
