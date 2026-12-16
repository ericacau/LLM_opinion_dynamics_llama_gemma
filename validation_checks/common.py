"""Shared parsing helpers for the review checks.

Nothing here is imported by, or modifies, the original simulation code.
The functions `code_label_*` re-implement *verbatim* the decision rule found in
llm_network/classes/monitor.py:254-276 and monitor_opinion_dist.py:269-291.
"""
import re

KW = ("accept", "reject", "ignore")
MIN_OP, MAX_OP = 0, 6

# --- Rule actually used by the simulation code -------------------------------
# if "reject" in text.lower().split(): ... elif "accept" in text.lower().split(): ... else: no change


def code_label_discussant(text):
    toks = (text or "").lower().split()
    if "reject" in toks:
        return "REJECT"
    if "accept" in toks:
        return "ACCEPT"
    return "NONE"


def code_label_opponent(text):
    """Opponent reaction as the batched monitors apply it (monitor_vllm.py:150-159,
    monitor_opinion_dist_vllm.py:310-319): `if accept ... elif reject` -> ACCEPT wins when both occur.
    (The sequential Monitor uses two `if`s, so there REJECT would win.)"""
    toks = (text or "").lower().split()
    if "accept" in toks:
        return "ACCEPT"
    if "reject" in toks:
        return "REJECT"
    return "NONE"


OPMAP = {"strongly disagree": 0, "disagree": 1, "mildly disagree": 2, "neutral": 3,
         "mildly agree": 4, "agree": 5, "fully agree": 6}
ECHO = re.compile(
    r"My original opinion was (?:that )?I (strongly disagree|mildly disagree|disagree|neutral|mildly agree|fully agree|agree)",
    re.IGNORECASE,
)


def echoed_opinion(text):
    m = ECHO.search(text or "")
    return OPMAP[m.group(1).lower()] if m else -1


def case_sensitive_label(text):
    """Hypothetical rule: same token split, but WITHOUT .lower() (upper-case keyword only)."""
    toks = (text or "").split()
    if "REJECT" in toks:
        return "REJECT"
    if "ACCEPT" in toks:
        return "ACCEPT"
    return "NONE"


# --- Review classification: case-insensitive whole-word ----------------------
WW = re.compile(r"\b(accept|reject|ignore)\b", re.IGNORECASE)


def keyword_set(text):
    return sorted({m.group(1).lower() for m in WW.finditer(text or "")})


def keyword_category(kws):
    if not kws:
        return "none"
    if len(kws) == 1:
        return kws[0].upper() + "_only"
    return "multi:" + "+".join(k.upper() for k in kws)


def ww_label(kws):
    """Whole-word, case-insensitive, same priority as the code (REJECT > ACCEPT), plus IGNORE."""
    if "reject" in kws:
        return "REJECT"
    if "accept" in kws:
        return "ACCEPT"
    if "ignore" in kws:
        return "IGNORE"
    return "NONE"


# --- Placeholder / negation detectors ----------------------------------------
_K = r"(?:accept|reject|ignore)"
PLACEHOLDER_EXACT = re.compile(r"<\s*ACCEPT\s*\|\s*REJECT\s*\|\s*IGNORE\s*>")
# any ordering of the three keywords separated by | or / (with or without <>, [], quotes), any case
PLACEHOLDER_VARIANT = re.compile(
    rf"[<\[\(\"'*]?\s*{_K}\s*[|/]\s*{_K}\s*[|/]\s*{_K}\s*[>\]\)\"'*]?", re.IGNORECASE
)
NEGATION = re.compile(
    r"\b(cannot|can\s*not|can't|can’t|do\s+not|don't|don’t|does\s+not|doesn't|doesn’t|did\s+not|didn't|"
    r"will\s+not|won't|won’t|would\s+not|wouldn't|not|never|nor)\s+(?:\w+\s+){0,2}?"
    r"(accept|reject|ignore)\b",
    re.IGNORECASE,
)


def placeholder_kind(text):
    t = text or ""
    if PLACEHOLDER_EXACT.search(t):
        return "exact"
    if PLACEHOLDER_VARIANT.search(t):
        return "variant"
    return ""


def negated_keywords(text):
    return sorted({m.group(2).lower() for m in NEGATION.finditer(text or "")})


# --- Stricter reparsing (task 5) ---------------------------------------------
# "I <KEYWORD> your stance" (discussant) / "I <KEYWORD> his|their stance" (opponent).
# Tolerates markdown/quote/bracket decoration around the keyword and an optional adverb-free gap.
SLOT = re.compile(
    r"\bI\s*[\*\"'<\[]*\s*(accept|reject|ignore)\s*[\*\"'>\]]*\s+(?:your|his|their|her|the)?\s*"
    r"(?:[\*\"'<\[]*(?:accept|reject|ignore)[\*\"'>\]]*\s+)?(?:stance|statement|argument|position)",
    re.IGNORECASE,
)


def strict_label(text):
    """Return (label, source). Uses the LAST 'I <KW> ... stance' slot; else the last keyword in
    the text (case-insensitive whole word); else NONE."""
    t = text or ""
    slots = [m.group(1) for m in SLOT.finditer(t)]
    if slots:
        return slots[-1].upper(), "slot"
    allk = [m.group(1) for m in WW.finditer(t)]
    if allk:
        return allk[-1].upper(), "last_keyword"
    return "NONE", "none"


# --- Opinion update rule (verbatim from monitor.py:250-282) -------------------
def apply_rule(ds, op, d_label, o_tokens_or_label, opp_mode="label"):
    """Return (new_ds, new_op) mirroring Monitor.debate() / MonitorVLLM.debate_batch().

    o_tokens_or_label: either a label string (opp_mode="label") or the opponent's raw text, in
    which case opp_mode selects the code variant:
      "seq_if"   -> monitor.py:260-274 (two `if`s: REJECT overrides ACCEPT)
      "vllm_elif"-> monitor_vllm.py:150-159 (`if accept ... elif reject`: ACCEPT wins)
    """
    if op == ds:
        return ds, op
    gt = op > ds
    new_op_opponent = op
    if d_label == "REJECT":
        new_ds = max(ds - 1, MIN_OP) if gt else min(ds + 1, MAX_OP)
        if opp_mode == "label":
            o_acc, o_rej = o_tokens_or_label == "ACCEPT", o_tokens_or_label == "REJECT"
        else:
            toks = (o_tokens_or_label or "").lower().split()
            o_acc, o_rej = "accept" in toks, "reject" in toks
            if opp_mode == "vllm_elif" and o_acc:
                o_rej = False
        if o_acc:
            new_op_opponent = max(op - 1, MIN_OP) if gt else min(op + 1, MAX_OP)
        if o_rej:
            new_op_opponent = min(op + 1, MAX_OP) if gt else max(op - 1, MIN_OP)
    elif d_label == "ACCEPT":
        new_ds = min(ds + 1, MAX_OP) if gt else max(ds - 1, MIN_OP)
    else:
        new_ds = ds
    return new_ds, new_op_opponent
