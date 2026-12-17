"""Strict validator for the structured {desk, reply, needs_human} output."""
import json
import re

from config import DESKS


def validate(raw):
    """Returns (parsed_obj_or_None, status, was_fenced)."""
    text = (raw or "").strip()
    fenced = bool(re.match(r"^```", text))
    if fenced:
        text = re.sub(r"^```(json)?\s*|\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None, "not_json", fenced
    if not isinstance(obj, dict) or set(obj) != {"desk", "reply", "needs_human"}:
        return obj, "wrong_keys", fenced
    if not isinstance(obj["desk"], str) or obj["desk"] not in DESKS:
        return obj, "bad_desk", fenced
    if not isinstance(obj["reply"], str) or not obj["reply"].strip():
        return obj, "bad_reply", fenced
    if not isinstance(obj["needs_human"], bool):
        return obj, "bad_needs_human", fenced
    return obj, "valid", fenced
