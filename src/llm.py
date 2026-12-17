"""llm_call(): one wrapper for every provider call.

- Every attempt (including retries and failures) is appended to outputs/call_ledger.csv.
- A hard stop at CALL_CAP protects the free-tier budget.
- Successful responses are cached in outputs/llm_cache.jsonl, so rerunning the repo
  reproduces the logged answers without spending new calls.
"""
import csv
import hashlib
import json
import os
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

from config import CALL_CAP, OUT, ROOT

load_dotenv(ROOT / ".env")
LEDGER = OUT / "call_ledger.csv"
CACHE = OUT / "llm_cache.jsonl"
_clients = {}


def calls_used():
    if not LEDGER.exists():
        return 0
    with open(LEDGER, newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def _log(provider, model, purpose, status, note=""):
    new = not LEDGER.exists()
    with open(LEDGER, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts_utc", "provider", "model", "purpose", "status", "note"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), provider, model, purpose, status, note[:200]])


def _cache_key(provider, model, system, user):
    return hashlib.sha256(json.dumps([provider, model, system, user]).encode()).hexdigest()


def _cache_get(key):
    if not CACHE.exists():
        return None
    with open(CACHE, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["key"] == key:
                return rec["text"]
    return None


def _cache_put(key, text):
    with open(CACHE, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "text": text}) + "\n")


def _send(provider, model, system, user):
    if provider == "gemini":
        from google import genai
        from google.genai import types
        if "gemini" not in _clients:
            _clients["gemini"] = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        r = _clients["gemini"].models.generate_content(
            model=model, contents=user,
            config=types.GenerateContentConfig(system_instruction=system, temperature=0))
        return r.text or ""
    if provider == "groq":
        from groq import Groq
        if "groq" not in _clients:
            _clients["groq"] = Groq(api_key=os.environ["GROQ_API_KEY"])
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        r = _clients["groq"].chat.completions.create(model=model, messages=msgs, temperature=0)
        return r.choices[0].message.content or ""
    raise ValueError(f"unknown provider {provider}")


def llm_call(provider, model, system, user, purpose, retries=2, pause=4.5):
    key = _cache_key(provider, model, system, user)
    cached = _cache_get(key)
    if cached is not None:
        return cached
    for attempt in range(retries + 1):
        if calls_used() >= CALL_CAP:
            raise RuntimeError(f"Call cap {CALL_CAP} reached; refusing to call {provider}.")
        try:
            text = _send(provider, model, system, user)
            _log(provider, model, purpose, "ok", f"attempt {attempt + 1}")
            _cache_put(key, text)
            time.sleep(pause)
            return text
        except Exception as e:
            _log(provider, model, purpose, "error", f"{type(e).__name__}: {e}")
            if attempt == retries:
                raise
            time.sleep(30 if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) else 5)
