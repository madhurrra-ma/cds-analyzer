"""Ask a language model (Google Gemini or Anthropic Claude) for an evidence-based explanation, then validate the answer.

Validation (all mechanical, done in Python after the API call):
  1. Citations: every [E#] must exist in the evidence pack. Unknown ids are marked in the displayed text.
  2. Numbers: every number in the answer must appear in the evidence (to the precision written).
  3. Source lines: every file:line reference must point to an uploaded file and an existing line, or to a
     range listed in a SOURCE-FACT item.
  4. Labels: statements should carry MEASURED, PREDICTED or HYPOTHESIS.
  5. Structure: the six required sections must be present.
Outcome: "ok", "flagged" (shown, with warnings and marked citations) or "rejected" (not shown as an
explanation; the raw text stays available for inspection).
"""
from __future__ import annotations

import hashlib
import json
import re
import time

from . import config, evidence as ev

SECTIONS = [
    "Performance explanation",
    "Bottleneck identification",
    "Algorithm analysis",
    "Hardware analysis",
    "Optimization suggestions",
    "Evidence and confidence",
]
LABELS = ("MEASURED", "PREDICTED", "HYPOTHESIS")

PRESET_QUESTIONS = [
    "Why did the fastest algorithm outperform the slowest one in this condition?",
    "Why does throughput stop growing or decrease at higher thread counts?",
    "Is any algorithm potentially limited by memory-access behaviour?",
    "What do the cache misses and branch misses suggest?",
    "Does synchronization overhead appear significant, and for which algorithms?",
    "How might the verified algorithmic properties explain the differences?",
    "Why does the ML model predict this throughput, and which features contributed most?",
    "Which optimizations would be worth investigating, and how would we confirm them?",
]

SYSTEM_PROMPT = """You are a performance analyst for concurrent data structures. You interpret benchmark evidence that a separate analysis engine has already computed. You never compute new numbers.

You receive numbered evidence items such as [E3]. Each has a type:
- MEASURED: numbers computed from the user's benchmark runs.
- RULE: a fixed rule fired on those numbers. Its "stock reading" is a hypothesis.
- PREDICTED: output of a trained throughput model (prediction, interval, coverage, SHAP values). Never a measurement.
- SOURCE-FACT: an algorithm property verified in the library source, with file:line references.
- USER-SOURCE: source code the user uploaded, shown with line numbers.
- USER-PERF: profiler output the user uploaded.
- SYSTEM: description of the machine.

Rules:
1. Cite the evidence item for every factual claim, e.g. [E2]. Only cite ids that appear in the evidence.
2. Start every bullet or statement with exactly one label in bold: **MEASURED**, **PREDICTED** or **HYPOTHESIS**. MEASURED = read directly from MEASURED/USER-PERF items. PREDICTED = from PREDICTED items. Anything about causes is HYPOTHESIS; give it a confidence (high, medium, low) and the reason.
3. Never write a number that does not appear in the evidence. Do not compute ratios, differences or percentages yourself; if a comparison number is not in the evidence, describe the direction in words.
4. Correlation is not causation. Counters and throughput show symptoms; a cause (lock contention, cache-line bouncing, allocator contention, retries) is a HYPOTHESIS unless an item measures it directly. Say "consistent with", not "caused by".
5. If the evidence cannot support a conclusion, write "Insufficient data:" and name the measurement that would settle it. Do not fill gaps with guesses. The user message lists what was not provided.
6. When discussing code, cite file and line: for USER-SOURCE use the numbers shown (name:LINE); for SOURCE-FACT use the file:line ranges listed in the item. Never invent code behaviour or line numbers. Do not claim to have read code that is not in a USER-SOURCE item.
7. Textbook background is allowed only under a line starting "General background:" and must not be presented as a finding about this run.
8. Optimization suggestions must name the evidence that motivates them and the measurement that would confirm them. Never promise an improvement.
9. Be concise: at most about 750 words. Do not use em dashes (—) or double hyphens (--); use commas, colons or full stops instead.

Use exactly these six level-2 Markdown headings, in this order:
## Performance explanation
## Bottleneck identification
## Algorithm analysis
## Hardware analysis
## Optimization suggestions
## Evidence and confidence

Under "Evidence and confidence", give a table: conclusion | label | evidence items | confidence."""

_CACHE: dict[str, dict] = {}


def user_prompt(items: list[dict], question: str | None = None) -> str:
    gaps = ev.missing(items)
    parts = ["Evidence:", "", ev.render(items), "",
             "Not provided: " + ("; ".join(gaps) if gaps else "nothing is missing from the optional inputs") + ".", ""]
    if question and question.strip():
        parts += ["The user asks specifically: " + question.strip()[:600] + " Answer it within the six sections.", ""]
    parts.append("Write the six sections now.")
    return "\n".join(parts)


# ----------------------------------------------------------------------------- validation
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")
_LINE_REF = re.compile(r"([\w./-]+\.(?:h|hpp|hh|c|cc|cpp|cxx|txt|log)):(\d+)(?:\s*[-–]\s*(\d+))?")


def _numbers(text: str) -> list[tuple[float, int]]:
    out = []
    for m in _NUM.finditer(text):
        s = m.group().replace(",", "")
        try:
            v = float(s)
        except ValueError:
            continue
        dec = len(s.split(".")[1].split("e")[0].split("E")[0]) if "." in s else 0
        out.append((v, dec))
    return out


def _strip_for_numbers(text: str) -> str:
    t = re.sub(r"\[E\d+(?:\s*[,–-]\s*E?\d+)*\]", " ", text)          # citations
    t = re.sub(r"\bE\d+\b", " ", t)
    t = _LINE_REF.sub(" ", t)                                         # file:line refs are checked separately
    t = re.sub(r"\b(?:lines?|L)\s*\d+(?:\s*[-–]\s*\d+)?", " ", t, flags=re.I)
    t = re.sub(r"\b(?:LL|HT|SL)_[A-Z_]+\b", " ", t)
    t = re.sub(r"\b(?:log2|log1p|x86_64|L[123]d?|perf_event_open|IPC|CAS_U64|U64|64-bit|32-bit|90 ?%)\b", " ", t)
    t = re.sub(r"^#+ .*$", " ", t, flags=re.M)                         # headings
    return t


def _grounded(v: float, dec: int, pool: list[float]) -> bool:
    if abs(v) <= 10 and float(v).is_integer():
        return True  # small counts ("2 CAS", "8 threads") are too common to check meaningfully
    tol = 0.5 * 10 ** (-dec) + 1e-9
    for y in pool:
        if abs(v - y) <= tol or abs(v - 100 * y) <= tol:          # same number at the precision written (or as a percentage)
            return True
        if abs(y) >= 1000 and abs(v - y) / abs(y) <= 0.005:     # large counts quoted with fewer digits
            return True
    return False


def validate(text: str, items: list[dict]) -> dict:
    known = {i["id"] for i in items}
    cited = re.findall(r"\bE(\d+)\b", re.sub(r"`[^`]*`", " ", text))
    cited_ids = {f"E{c}" for c in cited}
    unknown = sorted(cited_ids - known, key=lambda s: int(s[1:]))

    pool = [v for i in items for v, _ in _numbers(i["text"] + " " + i["title"])]
    ungrounded = sorted({(m if not float(v).is_integer() else str(int(v))) for v, d in _numbers(_strip_for_numbers(text))
                         if not _grounded(v, d, pool) for m in [f"{v:.{d}f}"]})

    sources = {i["file"]: i["n_lines"] for i in items if i["kind"] == "USER-SOURCE"}
    fact_ranges = {}
    for i in items:
        for f, ln in i.get("refs", []):
            a, b = (int(x) for x in ln.split("-")) if "-" in ln else (int(ln), int(ln))
            fact_ranges.setdefault(f, []).append((a, b))
    bad_lines = []
    for m in _LINE_REF.finditer(text):
        f, a = m.group(1), int(m.group(2))
        b = int(m.group(3)) if m.group(3) else a
        base = f.split("/")[-1]
        if f in sources or base in sources:
            n = sources.get(f, sources.get(base))
            if not (1 <= a <= b <= n):
                bad_lines.append(m.group(0))
        else:
            rng = fact_ranges.get(f) or next((v for k, v in fact_ranges.items() if k.endswith("/" + base)), None)
            if not rng or not any(a <= hi and b >= lo for lo, hi in rng):
                bad_lines.append(m.group(0))

    statements = [l.strip() for l in text.splitlines()
                  if len(l.strip()) > 50 and not l.strip().startswith(("#", "|", "General background", "Insufficient data", "**Insufficient"))]
    unlabelled = [s for s in statements if not any(lb in s for lb in LABELS) and "Insufficient data" not in s]
    absent = [s for s in SECTIONS if not re.search(r"^##\s*" + re.escape(s), text, flags=re.M | re.I)]

    warnings = []
    if unknown:
        warnings.append("Cites evidence that does not exist: " + ", ".join(unknown) + ". These citations are marked in the text.")
    if not cited_ids:
        warnings.append("Cites no evidence at all, so none of its statements can be traced.")
    if ungrounded:
        warnings.append("Numbers not found in the evidence (possibly computed or invented): " + ", ".join(ungrounded[:12]) + ".")
    if bad_lines:
        warnings.append("Source references that do not match the supplied code or verified ranges: " + ", ".join(bad_lines[:8]) + ".")
    if statements and len(unlabelled) / len(statements) > 0.3:
        warnings.append(f"{len(unlabelled)} of {len(statements)} statements carry no MEASURED / PREDICTED / HYPOTHESIS label.")
    if absent:
        warnings.append("Missing section(s): " + ", ".join(absent) + ".")
    if not any(i["kind"] == "USER-SOURCE" for i in items) and re.search(r"\b(the|your) uploaded (source|code)\b", text, flags=re.I):
        warnings.append("Refers to uploaded source code, but none was provided.")

    if not cited_ids or len(unknown) > 3 or len(bad_lines) > 3:
        status = "rejected"
    elif warnings:
        status = "flagged"
    else:
        status = "ok"
    display = re.sub(r"\bE(\d+)\b", lambda m: m.group(0) if m.group(0) in known else f"{m.group(0)} ⚠ not in evidence", text)
    display = re.sub(r"\s*(—|(?<![-|\w])--(?![-\w]))\s*", ": ", display)   # long dashes in prose become colons (table rules and --flags untouched)
    return {"status": status, "warnings": warnings, "unknown_citations": unknown, "ungrounded_numbers": ungrounded,
            "bad_line_refs": bad_lines, "cited": sorted(cited_ids & known, key=lambda s: int(s[1:])), "display_text": display,
            "label_counts": {lb: text.count(lb) for lb in LABELS}}


def check(text: str, items: list[dict]) -> list[str]:
    """Backward-compatible: the list of validation warnings."""
    return validate(text, items)["warnings"]


# ----------------------------------------------------------------------------- API call
def cache_key(items: list[dict], question: str | None, s: dict) -> str:
    payload = json.dumps({"p": s.get("provider", "anthropic"), "m": s["model"], "t": s["max_tokens"], "sys": SYSTEM_PROMPT,
                          "u": user_prompt(items, question)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


class _CallFailed(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind, self.message = kind, message


def _anthropic_call(client, s: dict, prompt: str, errors=None) -> dict:
    try:
        resp = client.messages.create(model=s["model"], max_tokens=s["max_tokens"], system=SYSTEM_PROMPT,
                                      messages=[{"role": "user", "content": prompt}])
    except Exception as e:  # mapped to a plain message; the key is never included
        status = getattr(e, "status_code", None)
        key = s.get("key_name", "ANTHROPIC_API_KEY")
        if errors and isinstance(e, errors.AuthenticationError):
            raise _CallFailed("auth", f"The API rejected the key. Check {key} in your .env file.")
        if errors and isinstance(e, errors.PermissionDeniedError):
            raise _CallFailed("auth", "The key is valid but not allowed to use this model. Check your plan or set CDS_LLM_MODEL.")
        if errors and isinstance(e, errors.NotFoundError):
            raise _CallFailed("model", f"Model '{s['model']}' was not found. Set CDS_LLM_MODEL to a model your account can use.")
        if errors and isinstance(e, errors.RateLimitError):
            raise _CallFailed("rate_limit", "The API rate limit was reached, after three automatic retries. Wait a minute and try again.")
        if errors and isinstance(e, errors.APIConnectionError):
            raise _CallFailed("connection", "Could not reach the API. Check the internet connection and try again.")
        if status in (500, 502, 503, 504, 529):
            raise _CallFailed("overloaded", "The API is temporarily unavailable or overloaded. Try again shortly.")
        if status == 400:
            raise _CallFailed("bad_request", "The API rejected the request (often: no credit on the account, or the evidence is too long).")
        raise _CallFailed("api", f"The API call failed ({type(e).__name__}).")
    text = "".join(getattr(b, "text", "") for b in getattr(resp, "content", []) if getattr(b, "type", "text") == "text").strip()
    usage = getattr(resp, "usage", None)
    return {"text": text, "truncated": getattr(resp, "stop_reason", None) == "max_tokens", "model": getattr(resp, "model", s["model"]),
            "usage": {"input_tokens": getattr(usage, "input_tokens", None), "output_tokens": getattr(usage, "output_tokens", None)}}


def _gemini_models(client) -> list[str]:
    """Names of models this key can use for text generation, newest-looking Flash models first. Empty on any error."""
    try:
        names = [m.name.split("/", 1)[-1] for m in client.models.list()
                 if "generateContent" in (getattr(m, "supported_actions", None) or [])]
    except Exception:
        return []
    names = [n for n in names if n.startswith("gemini")] or names
    return sorted(names, key=lambda n: ("flash" not in n, "lite" in n, "preview" in n or "exp" in n, [-ord(c) for c in n]))


def _gemini_call(client, s: dict, prompt: str, types=None) -> dict:
    cfg = dict(system_instruction=SYSTEM_PROMPT, max_output_tokens=s["max_tokens"], temperature=0.2)
    cfg = types.GenerateContentConfig(**cfg) if types is not None else cfg
    last = None
    for attempt in range(3):  # retry rate limits and overload with backoff
        try:
            resp = client.models.generate_content(model=s["model"], contents=prompt, config=cfg)
            break
        except Exception as e:  # mapped to a plain message; the key is never included
            code = getattr(e, "code", None)
            text = str(e)
            key = s.get("key_name", "GEMINI_API_KEY")
            if code in (429, 500, 503, 504) and attempt < 2:
                last = e
                time.sleep(2 * (attempt + 1))
                continue
            if "API key not valid" in text or "API_KEY_INVALID" in text or code in (401,):
                raise _CallFailed("auth", f"Google rejected the key. Check {key} in your .env file.")
            if code == 403:
                raise _CallFailed("auth", "The key is not allowed to use this model or the Gemini API is not enabled for its project.")
            if code == 404:
                names = _gemini_models(client)
                hint = (" Models your key can use: " + ", ".join(names[:8]) + ". Put one of them in .env as CDS_LLM_MODEL=<name>.") if names \
                    else " Set CDS_LLM_MODEL in .env to a Gemini model your key can use."
                raise _CallFailed("model", f"Model '{s['model']}' was not found.{hint}")
            if code == 429:
                raise _CallFailed("rate_limit", "The Gemini rate limit or free-tier quota was reached, after automatic retries. Wait a minute and try again.")
            if code in (500, 503, 504):
                raise _CallFailed("overloaded", "The Gemini API is temporarily unavailable or overloaded. Try again shortly.")
            if code == 400:
                raise _CallFailed("bad_request", "Gemini rejected the request (for example: the evidence is too long).")
            if isinstance(e, (ConnectionError, TimeoutError)) or "connect" in text.lower():
                raise _CallFailed("connection", "Could not reach the Gemini API. Check the internet connection and try again.")
            raise _CallFailed("api", f"The Gemini API call failed ({type(e).__name__}).")
    else:
        raise _CallFailed("rate_limit", f"The Gemini API kept refusing the request ({type(last).__name__}). Try again later.")
    try:
        text = (resp.text or "").strip()
    except Exception:
        text = ""
    cand = (getattr(resp, "candidates", None) or [None])[0]
    finish = str(getattr(cand, "finish_reason", "") or "")
    if not text and "SAFETY" in finish.upper():
        raise _CallFailed("blocked", "Gemini blocked the answer with its safety filter. Try again or rephrase the question.")
    um = getattr(resp, "usage_metadata", None)
    return {"text": text, "truncated": "MAX_TOKENS" in finish.upper(), "model": getattr(resp, "model_version", None) or s["model"],
            "usage": {"input_tokens": getattr(um, "prompt_token_count", None), "output_tokens": getattr(um, "candidates_token_count", None)}}


def explain(items: list[dict], question: str | None = None, *, client=None, settings: dict | None = None,
            use_cache: bool = True) -> dict:
    """Returns {"ok": True, "text", "display_text", "status", "warnings", "model", "usage", "cached", ...}
    or {"ok": False, "kind", "message"}. `client` can be injected for tests (Anthropic-style `messages.create`
    or Gemini-style `models.generate_content`)."""
    s = settings or config.settings()
    provider = s.get("provider", "anthropic")
    key = cache_key(items, question, s)
    if use_cache and key in _CACHE:
        return {**_CACHE[key], "cached": True}
    prompt = user_prompt(items, question)
    t0 = time.time()
    try:
        if client is not None:
            out = _gemini_call(client, s, prompt) if hasattr(client, "models") and not hasattr(client, "messages") \
                else _anthropic_call(client, s, prompt)
        else:
            if not s["configured"]:
                return {"ok": False, "kind": "not_configured",
                        "message": f"No API key is configured. Set {s.get('key_name', config.KEY_NAME)} in a .env file (see .env.example) "
                                   "and restart the app."}
            if provider == "gemini":
                try:
                    from google import genai
                    from google.genai import types
                except ImportError:
                    return {"ok": False, "kind": "sdk_missing", "message": "The 'google-genai' package is not installed. Run: pip install google-genai"}
                out = _gemini_call(genai.Client(api_key=s["api_key"]), s, prompt, types)
            else:
                try:
                    import anthropic
                except ImportError:
                    return {"ok": False, "kind": "sdk_missing", "message": "The 'anthropic' package is not installed. Run: pip install anthropic"}
                out = _anthropic_call(anthropic.Anthropic(api_key=s["api_key"], max_retries=3, timeout=180.0), s, prompt, anthropic)
    except _CallFailed as f:
        return {"ok": False, "kind": f.kind, "message": f.message}

    text = out["text"]
    if not text:
        return {"ok": False, "kind": "empty", "message": "The model returned no text."}
    v = validate(text, items)
    if out["truncated"]:
        v["warnings"].append("The answer was cut off at the length limit; raise CDS_LLM_MAX_TOKENS for a complete one.")
        v["status"] = "flagged" if v["status"] == "ok" else v["status"]
    result = {"ok": True, "text": text, "display_text": v["display_text"], "status": v["status"], "warnings": v["warnings"],
              "validation": {k: v[k] for k in ("unknown_citations", "ungrounded_numbers", "bad_line_refs", "cited", "label_counts")},
              "model": out["model"], "provider": provider, "seconds": round(time.time() - t0, 1), "cached": False, "usage": out["usage"]}
    if use_cache:
        _CACHE[key] = result
    return result
