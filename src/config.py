"""Single config for the whole project (the brief's "one config cell at the top")."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "halden_data_pack"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

SAMPLE_CSV = PACK / "halden_sample.csv"
EVAL40_CSV = PACK / "eval40.csv"
DRIFT_CSV = PACK / "drift_window.csv"
EVAL_KEY = "rudinbose09@gmail.com"  # key passed to make_eval40.py

SEED = 42
TEST_SIZE = 0.20
OPENING_CHARS = 60

DESKS = [
    "Credit reporting", "Debt collection", "Cards", "Bank and transfers",
    "Mortgage", "Student loan", "Vehicle loan", "Other lending",
]

# LLM providers (keys come from .env, never from code)
LLM_PROVIDER = "gemini"
LLM_MODEL = "gemini-3.5-flash-lite"
SECOND_PROVIDER = "groq"
SECOND_MODEL = "openai/gpt-oss-20b"
SCREEN_MODEL = "meta-llama/llama-prompt-guard-2-86m"
CALL_CAP = 150

MLFLOW_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACTS = (ROOT / "mlartifacts").as_uri()
MLFLOW_EXPERIMENT = "halden-router"
