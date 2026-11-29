"""Parse text output from Linux perf so it can be shown and cited as structured evidence.

Supported:
  * `perf report --stdio`  (the default table: overhead, command, shared object, [.]/[k] symbol)
  * `perf stat`             (human-readable `value  event` lines, and `-x,` CSV lines)

The parser is tolerant of extra columns and comment lines. It was written against perf's documented
formats and tested on hand-made samples, not yet on output captured on the cluster.
"""
from __future__ import annotations

import re

import pandas as pd

# Symbol categories: what a hotspot in that kind of function usually indicates. Matching is by name only,
# so the category is a hint for the reader, not a diagnosis.
CATEGORIES = [
    ("lock / spin wait", r"lock|spin|ticket|tas_|ttas|mcs|clh|futex|pthread_mutex|optik_(lock|trylock|unlock|revert)"),
    ("memory allocation", r"malloc|free|calloc|realloc|aligned_alloc|ssmem|_int_malloc|_int_free|tcache|arena"),
    ("list traversal / operation", r"search|insert|remove|find|delete|parse_validate|list_search|harris|linkedlist|ll_"),
    ("benchmark driver", r"test_loop|main_test|getticks|rand|zipf|marsaglia|barrier"),
    ("kernel", r"^\[k\]|do_syscall|entry_|page_fault|schedule|irq|__sched|native_"),
]


def _category(symbol: str, kind: str) -> str:
    s = symbol.lower()
    if kind == "k":
        return "kernel"
    for name, pat in CATEGORIES:
        if re.search(pat, s):
            return name
    return "other"


_REPORT_ROW = re.compile(r"^\s*(?P<ovh>\d+(?:\.\d+)?)%\s+(?:(?P<children>\d+(?:\.\d+)?)%\s+)?(?P<rest>.+?)\s*$")
_SYMBOL = re.compile(r"\[(?P<kind>[.kgu])\]\s+(?P<sym>.+)$")


def parse_report(text: str, top: int = 25) -> pd.DataFrame:
    """Rows of a `perf report --stdio` table. Columns: overhead_percent, command, shared_object, kind, symbol, category."""
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = _REPORT_ROW.match(line)
        if not m:
            continue
        rest = m.group("rest")
        sm = _SYMBOL.search(rest)
        if not sm:
            continue
        head = rest[: sm.start()].split()
        command = head[0] if head else ""
        shared = " ".join(head[1:]) if len(head) > 1 else ""
        kind = "k" if sm.group("kind") == "k" else "u"
        sym = sm.group("sym").strip()
        rows.append({"overhead_percent": float(m.group("ovh")), "command": command, "shared_object": shared,
                     "kind": "kernel" if kind == "k" else "user", "symbol": sym, "category": _category(sym, kind)})
    df = pd.DataFrame(rows, columns=["overhead_percent", "command", "shared_object", "kind", "symbol", "category"])
    return df.sort_values("overhead_percent", ascending=False).head(top).reset_index(drop=True)


def summarize_report(df: pd.DataFrame) -> pd.DataFrame:
    """Total overhead per category among the parsed rows."""
    if df.empty:
        return pd.DataFrame(columns=["category", "overhead_percent", "symbols"])
    g = df.groupby("category").agg(overhead_percent=("overhead_percent", "sum"), symbols=("symbol", "count")).reset_index()
    return g.sort_values("overhead_percent", ascending=False).reset_index(drop=True)


_STAT_HUMAN = re.compile(r"^\s*(?P<val>[\d,.]+|<not counted>|<not supported>)\s+(?P<unit>msec\s+)?(?P<event>[A-Za-z][\w\-./:=,]*)")


def parse_stat(text: str) -> pd.DataFrame:
    """Counter values from `perf stat` output (human-readable or `-x,`). Columns: event, value."""
    rows = []
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.count(",") >= 2 and not re.search(r"\d,\d{3}", line.split(",")[0] + "," + line.split(",")[1]):
            parts = line.split(",")
            try:
                val = float(parts[0])
            except ValueError:
                continue
            event = parts[2].strip()
        else:
            m = _STAT_HUMAN.match(line)
            if not m or m.group("val").startswith("<"):
                continue
            try:
                val = float(m.group("val").replace(",", ""))
            except ValueError:
                continue
            event = m.group("event")
        event = re.sub(r":[ukhG]+$", "", event)
        if event and not event.startswith("seconds"):
            rows.append({"event": event, "value": val})
    return pd.DataFrame(rows, columns=["event", "value"]).drop_duplicates("event", keep="first").reset_index(drop=True)


def detect(text: str) -> str:
    """'report', 'stat' or 'unknown'."""
    if not parse_report(text, top=5).empty:
        return "report"
    if not parse_stat(text).empty:
        return "stat"
    return "unknown"
