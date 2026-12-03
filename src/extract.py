"""Deterministic extraction of value constraints from a parameter description.

This is the detector half of the repairer (src/repair.py). Each rule returns a JSON Schema fragment only when
the prose states the constraint in a machine-checkable form; vague cues ("maximum depth of the tree",
"e.g. 'fastest'", "format it as City, State") are reported as `cue_only` and left alone.

Design rule: prefer missing a constraint over inventing one. A wrong `enum` or `maximum` rejects valid calls,
which is worse for the agent than the original defect.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

Q = r"""(?:'([^'\n]{1,80})'|"([^"\n]{1,80})"|`([^`\n]{1,80})`)"""
NUM = r"-?\d+(?:\.\d+)?(?!\.?\d)"  # no backtracking into "12.57" -> "12"
QUOTED_RE = re.compile(Q)

NON_EXHAUSTIVE = re.compile(r"\b(etc\b|e\.g\b|eg\b|such as|for example|for instance|like\b|including|include[sd]?\b)", re.I)

# ---------- default ----------
DEFAULT_RE = re.compile(
    r"\bdefaults?(?:\s+value)?(?:\s+(?:is|to|of|will be|=))?\s*[:=]?\s*"
    rf"(?:{Q}|(?P<empty>''|\"\")|(?P<num>{NUM}(?:[eE][-+]?\d+)?)\b|(?P<lit>true|false)\b)",
    re.I,
)

# ---------- enum ----------
ENUM_TRIGGER = re.compile(
    r"\b(one of|must be(?: either)?|should be(?: either)?|can be(?: either)?|either|possible values(?: are)?|"
    r"valid values(?: are)?|allowed values(?: are)?|accepted values(?: are)?|supported values(?: are)?|"
    r"options(?: are)?|choose from|select from|values?:|choices(?: are)?)\b\s*[:\-]?\s*",
    re.I,
)
LIST_SEP = re.compile(r"^\s*(?:,\s*(?:or\s+|and\s+)?|\s+or\s+|\s+and\s+|\s*/\s*|\s*\|\s*)")

# ---------- range ----------
RANGE_PATTERNS = [
    (re.compile(rf"\(\s*(?P<lo>{NUM})\s*(?:-|–|to)\s*(?P<hi>{NUM})\b"), "both"),
    (re.compile(rf"\bbetween\s+(?P<lo>{NUM})\s+(?:and|to)\s+(?P<hi>{NUM})\b", re.I), "both"),
    (re.compile(rf"\brange(?:s)?(?:\s+(?:of|is|from))?\s*[:]?\s*\[?(?P<lo>{NUM})\s*(?:-|–|to|,)\s*(?P<hi>{NUM})\]?", re.I), "both"),
    (re.compile(rf"\bfrom\s+(?P<lo>{NUM})\s+to\s+(?P<hi>{NUM})\b", re.I), "both"),
    (re.compile(rf"\b(?:max|maximum)(?:\s+(?:of|is|value(?: is)?))?\s*[:=]?\s*(?P<hi>{NUM})\b", re.I), "hi"),
    (re.compile(rf"\b(?:min|minimum)(?:\s+(?:of|is|value(?: is)?))?\s*[:=]?\s*(?P<lo>{NUM})\b", re.I), "lo"),
    (re.compile(rf"\b(?:up to|at most|no more than|not (?:to )?exceed(?:ing)?)\s+(?P<hi>{NUM})\b", re.I), "hi"),
    (re.compile(rf"\bat least\s+(?P<lo>{NUM})\b", re.I), "lo"),
]
POSITIVE_RE = re.compile(r"\b(must be positive|positive (?:integer|number|value)|greater than (?:0|zero))\b", re.I)
NONNEG_RE = re.compile(r"\b(non-?negative|zero or (?:more|greater)|greater than or equal to (?:0|zero))\b", re.I)
LENGTH_UNIT = re.compile(r"\b(char(?:acter)?s?|letters?)\b", re.I)
ITEMS_UNIT = re.compile(r"\b(items?|elements?|entries|values)\b", re.I)

# ---------- format ----------
DATE_TOKEN = re.compile(r"\b(?:YYYY|yyyy|YY|yy|MM|mm|DD|dd|HH|hh|SS|ss)(?:[-/.:T ](?:YYYY|yyyy|YY|yy|MM|mm|DD|dd|HH|hh|SS|ss))+(?:\b|(?=Z\b))")
ISO_DATETIME = re.compile(r"\bISO[ -]?8601\b.*?\b(date[- ]?time|date and time|timestamp)\b|\b(date[- ]?time|date and time|timestamp)\b.*?\bISO[ -]?8601\b", re.I)
ISO_DATE = re.compile(r"\bISO[ -]?8601\b", re.I)
EMAIL_RE = re.compile(r"\be-?mail address\b", re.I)
FORMAT_CUE = re.compile(r"(\bformat(?:ted)?\b|\bin the form\b)", re.I)

# ---------- required ----------
REQUIRED_RE = re.compile(r"(^\s*\(?required\)?\s*[.:,\-)]|\(required\)|\b(?:this|the) (?:parameter|field|argument) is required\b|^\s*required\s*$)", re.I)
# "Required when …", "Used by: set (required), add (required)" — presence depends on another argument
CONDITIONAL_REQUIRED = re.compile(r"\brequired\s*\)?\s*(?:when|if|for|only|unless|in case)\b|\bused by\b|\brequired for\b|\bfor ['\"`][\w/]+['\"`]", re.I)
OPTIONAL_RE = re.compile(r"(^\s*\(?optional\)?[\s.:,-]|\(optional\)|\bis optional\b|\boptional\.\s*$)", re.I)


# a documented out-of-domain value ("Use 0 to indicate 'dontcare'", "Select 'any' for…") makes range/format unsafe
SENTINEL_RE = re.compile(
    rf"\b(?:use|set(?: it)? to|specify|select|enter|pass|provide)\s+(?:{NUM}|{Q})\s+(?:to|for|if|when)\b|"
    r"dont ?care|don't care|\bif set to\b|\bnull\b|\bnone\b", re.I)
# prose that explicitly allows free-form values next to a format
FREEFORM_RE = re.compile(r"\b(natural language|or relative|relative (?:date|time)s?|human[- ]readable|or any other)\b", re.I)
UNIT_AFTER = re.compile(
    r"\s*(?:%|percent|ms\b|milliseconds?|seconds?|secs?\b|minutes?|mins?\b|hours?|hrs?\b|days?|weeks?|months?|"
    r"years?|km\b|miles?|meters?|kb\b|mb\b|gb\b|bytes?)", re.I)


@dataclass
class Extraction:
    keywords: dict = field(default_factory=dict)        # JSON Schema keywords to add
    required: bool | None = None                        # True: prose says required
    optional_conflict: bool = False                     # prose says optional, schema says required
    cues: set = field(default_factory=set)              # constraint types hinted but not extractable
    spans: dict = field(default_factory=dict)           # constraint type -> matched text


def _quoted(m: re.Match) -> str:
    return next(g for g in m.groups()[:3] if g is not None)


def _coerce(value: str, jtype: str | None):
    if jtype == "integer":
        try:
            f = float(value)
        except ValueError:
            return None
        return int(f) if f.is_integer() else None
    if jtype == "number":
        try:
            return float(value) if ("." in value or "e" in value.lower()) else int(value)
        except ValueError:
            return None
    if jtype == "boolean":
        low = value.lower()
        return {"true": True, "false": False}.get(low)
    return value


def _num(s: str):
    return float(s) if ("." in s or "e" in s.lower()) else int(s)


UNQUOTED_DEFAULT = [
    re.compile(r"\(\s*defaults?(?:\s+(?:is|to))?\s*[:=]?\s*(?P<w>[A-Za-z][\w.\-]{0,40})\s*\)", re.I),
    re.compile(r"\bdefaults?(?:\s+(?:is|to|value is)\s*:?|\s*[:=])\s*(?P<w>[A-Za-z][\w.\-]{0,40}?)\s*(?=[.),;]|$|\s+if not\b|\s+\()", re.I),
]
MARKED_DEFAULT = re.compile(r"(?P<w>[\w\-]+)=[^;,(=]{0,40}\(\s*default\s*\)|['\"`]?(?P<w2>[\w\-]+)['\"`]?\s*\(\s*default\s*(?:,[^)]{0,30})?\)", re.I)
BY_DEFAULT_BOOL = re.compile(r"\bby default(?:,)?\s+(?:this|it)\s+is\s+(?:set to\s+)?(?P<b>true|false)\b", re.I)
QUOTED_LIST_DEFAULT = re.compile(r"\bdefaults?(?:\s+(?:is|to))?\s*[:=]?\s*(?P<l>\[[^\[\]]{0,200}\])", re.I)
# a description scoped to one action of a multi-action tool: "[log] …", "import_graph: …", "Used by: …", "On poll calls: …"
ACTION_SCOPE = re.compile(r"^\s*\[[^\]]{1,30}\]\s|^\s*[a-z][a-z0-9]*_[a-z0-9_]+\s*:\s|\bused by\s*:|^\s*on \w+ calls?\b|^\s*for \w+ (?:action|mode)s?\b|\bfor (?:the )?['\"`]?\w+['\"`]? (?:operation|action|mode|command)s?\b", re.I)
EMPTY_ARRAY_DEFAULT = re.compile(r"\bdefaults?(?:\s+(?:is|to))?\s*[:=]?\s*(?:an?\s+)?empty(?:\s+(?:list|array))?\s*(?=[.),;]|$)", re.I)


def _default_fallback(desc: str, jtype: str | None, enum: list | None, ex: Extraction) -> bool:
    """Defaults written without quotes: "(default: ethereum)", "When true (default)", "Default is empty list"."""
    if jtype == "boolean":
        m = BY_DEFAULT_BOOL.search(desc)
        if m:
            ex.keywords["default"] = m.group("b").lower() == "true"
            ex.spans["default"] = m.group(0)
            return True
    if jtype == "array":
        m = QUOTED_LIST_DEFAULT.search(desc)
        if m:
            try:
                val = json.loads(m.group("l").replace("'", '"'))
            except json.JSONDecodeError:
                val = None
            if isinstance(val, list) and all(isinstance(v, str) for v in val) and (not enum or all(v in enum for v in val)):
                ex.keywords["default"] = val
                ex.spans["default"] = m.group(0)
                return True
            return False
        m = EMPTY_ARRAY_DEFAULT.search(desc)
        if m:
            ex.keywords["default"] = []
            ex.spans["default"] = m.group(0)
            return True
        return False
    m = MARKED_DEFAULT.search(desc)
    if m:
        w = m.group("w") or m.group("w2")
        if jtype == "boolean" and w.lower() in ("true", "false"):
            ex.keywords["default"] = w.lower() == "true"
        elif jtype == "string" and enum and w in enum:
            ex.keywords["default"] = w
        else:
            w = None
        if w is not None:
            ex.spans["default"] = m.group(0)
            return True
    if jtype != "string" or not enum:
        return False  # without an enum an unquoted word is too often descriptive ("defaults to root", "default sender")
    for rx in UNQUOTED_DEFAULT:
        m = rx.search(desc)
        if not m:
            continue
        w = m.group("w").rstrip(".")
        if w not in enum:  # an enum member is a literal even when it looks like a stopword ('auto', 'none')
            return False
        ex.keywords["default"] = w
        ex.spans["default"] = m.group(0)
        return True
    return False


def extract_default(desc: str, jtype: str | None, ex: Extraction, enum: list | None = None) -> None:
    if ACTION_SCOPE.search(desc) or len(re.findall(r"\bdefault", desc, re.I)) > 1 and re.search(r"\(default[^)]*\).*\(default", desc, re.I):
        if re.search(r"\bdefault", desc, re.I):
            ex.cues.add("default")  # the default belongs to one action or there are several
        return
    m = None
    for cand in DEFAULT_RE.finditer(desc):
        if cand.start() > 0 and desc[cand.start() - 1] in "'\"`-":
            continue  # the word "default" is itself a quoted example value ('non-default', 'default')
        m = cand
        break
    if not m:
        if _default_fallback(desc, jtype, enum, ex):
            return
        if re.search(r"\bdefaults?\b|\bif not (specified|provided|given)\b", desc, re.I):
            ex.cues.add("default")
        return
    if m.group("num") is not None:
        raw = m.group("num")
        tail = desc[m.end():m.end() + 12]
        unit = UNIT_AFTER.match(desc, m.end())
        unit_declared = unit and re.search(rf"\b(?:in|measured in|unit:?)\s+{re.escape(unit.group(0).strip())}", desc[:m.start()], re.I)
        if re.match(r"\s*[x×*]\s*10|:\d", tail) or (unit and not unit_declared) \
                or re.match(r"\s*(?:ago|from|before|after)\b", tail):
            ex.cues.add("default")  # "8.854 x 10^-12", "1 hour ago", "7 days from start date"
            return
    elif m.group("lit") is not None:
        raw = m.group("lit")
    elif m.group("empty") is not None:
        if jtype != "string":
            ex.cues.add("default")
            return
        ex.keywords["default"] = ""
        ex.spans["default"] = m.group(0)
        return
    else:
        raw = _quoted(m)
        if not re.search(r"\w", raw):
            ex.cues.add("default")  # "', '" between two quoted list items is not a value
            return
    tail = desc[m.end():m.end() + 30]
    if re.match(rf"\s*/\s*{NUM}", tail) or re.match(r"\s+(?:on|for|when|in|unless)\s", tail) \
            or re.match(r"\s+if\s+(?!not\b|omitted|unspecified|none|no\b)", tail):
        ex.cues.add("default")  # "default 100 / 500", "Defaults to true on first run"
        return
    if jtype in (None, "array", "object"):
        ex.cues.add("default")
        return
    if raw.lower() in ("none", "null", "") and jtype != "string":
        ex.cues.add("default")
        return
    val = _coerce(raw, jtype)
    if val is None or (isinstance(val, str) and re.search(r"\{[^}]*\}|<[^>]+>", val)):
        ex.cues.add("default")  # a template such as "CSV · {filename}" is not one value
        return
    ex.keywords["default"] = val
    ex.spans["default"] = m.group(0)


def _read_list(text: str, with_end: bool = False):
    """Read a list of >= 2 quoted values from the start of `text` (and, if asked, where the last value ends)."""
    values = []
    pos = end = 0
    while True:
        m = QUOTED_RE.match(text, pos)
        if not m:
            break
        values.append(_quoted(m))
        pos = end = m.end()
        sep = LIST_SEP.match(text[pos:])
        if not sep:
            break
        pos += sep.end()
    out = values if len(values) >= 2 else None
    return (out, end) if with_end else out


def extract_enum(desc: str, jtype: str | None, ex: Extraction, name: str = "") -> None:
    for trig in ENUM_TRIGGER.finditer(desc):
        values, list_end = _read_list(desc[trig.end():], with_end=True)
        if not values:
            continue
        sentence_end = desc.find(".", trig.end() + sum(len(v) + 4 for v in values))
        window = desc[max(0, trig.start() - 30): sentence_end if sentence_end != -1 else len(desc)]
        if NON_EXHAUSTIVE.search(window):
            ex.cues.add("enum")
            return
        if name and name.split(".")[-1].rstrip("[]") in values:
            ex.cues.add("enum")  # "Either 'location' or 'bbox' must be provided" lists parameters, not values
            return
        if jtype not in ("string", "integer", "number", "array"):
            ex.cues.add("enum")
            return
        coerced = [_coerce(v, jtype if jtype != "array" else "string") for v in values]
        if any(c is None for c in coerced):
            ex.cues.add("enum")
            return
        ex.keywords["enum" if jtype != "array" else "items.enum"] = list(dict.fromkeys(coerced))
        ex.spans["enum"] = desc[trig.start(): trig.end() + list_end]
        return
    if re.search(r"\b(one of|possible values|valid values|allowed values|options|either)\b", desc, re.I):
        ex.cues.add("enum")


def extract_range(desc: str, jtype: str | None, ex: Extraction, items_type: str | None = None) -> None:
    lo = hi = None
    span = []
    stripped = re.sub(r"\s*\((?![^()]*\d\s*(?:-|–|to)\s*\d)[^()]{1,40}\)", "", desc)
    for rx, kind in RANGE_PATTERNS:
        m = rx.search(desc)
        text = desc
        if not m and stripped != desc:
            m = rx.search(stripped)  # "from 0.0 (most accessible) to 1.0 (least accessible)"
            text = stripped
        if not m:
            continue
        desc_m = text
        before = desc_m[max(0, m.start() - 12): m.start()].lower()
        if "e.g" in before or "example" in before:
            continue
        if re.search(r"\b(typically|usually|generally|normally|recommended|ideally|often)\b", desc_m[max(0, m.start() - 25): m.start()], re.I):
            ex.cues.add("range")  # "typically ranges from 1 to 8" is advice, not a bound
            continue
        if UNIT_AFTER.match(desc_m, m.end()) or re.match(r"[eE][-+]?\d|\s*[x×*]\s*10", desc_m[m.end():m.end() + 8]):
            ex.cues.add("range")  # "must not exceed 730 days" on a parameter counted in seconds
            continue
        if re.match(rf"[^.;]{{0,40}}\bor\s+{NUM}", desc_m[m.end():]):
            ex.cues.add("range")  # conditional bound: "Minimum 100 chars (standard) or 50 chars"
            continue
        if kind in ("both", "lo") and lo is None:
            lo = _num(m.group("lo"))
        if kind in ("both", "hi") and hi is None:
            hi = _num(m.group("hi"))
        span.append(m.group(0))
    exclusive_lo = None
    if lo is None and POSITIVE_RE.search(desc):
        exclusive_lo = 0
        span.append(POSITIVE_RE.search(desc).group(0))
    if lo is None and exclusive_lo is None and NONNEG_RE.search(desc):
        lo = 0
        span.append(NONNEG_RE.search(desc).group(0))
    if (lo is not None or hi is not None or exclusive_lo is not None) and SENTINEL_RE.search(desc):
        ex.cues.add("range")
        return
    if lo is None and hi is None and exclusive_lo is None:
        if re.search(r"\b(between|range|at least|at most|maximum|minimum|up to|positive|exceed)\b", desc, re.I):
            ex.cues.add("range")
        return
    if lo is not None and hi is not None and lo > hi:
        ex.cues.add("range")
        return
    if jtype in ("integer", "number"):
        if jtype == "integer" and exclusive_lo == 0:
            lo, exclusive_lo = 1, None
        if lo is not None:
            ex.keywords["minimum"] = lo
        if hi is not None:
            ex.keywords["maximum"] = hi
        if exclusive_lo is not None:
            ex.keywords["exclusiveMinimum"] = exclusive_lo
    elif jtype == "string" and LENGTH_UNIT.search(desc) and exclusive_lo is None:
        if lo is not None:
            ex.keywords["minLength"] = int(lo)
        if hi is not None:
            ex.keywords["maxLength"] = int(hi)
    elif jtype == "array" and items_type in ("integer", "number"):
        # "list of decimal numbers between 0 and 1" bounds the items, not the list length
        if lo is not None:
            ex.keywords["items.minimum"] = lo
        if hi is not None:
            ex.keywords["items.maximum"] = hi
        if exclusive_lo is not None:
            ex.keywords["items.exclusiveMinimum"] = exclusive_lo
    elif jtype == "array" and exclusive_lo is None and re.search(rf"{NUM}\s+{ITEMS_UNIT.pattern}", desc, re.I):
        if lo is not None:
            ex.keywords["minItems"] = int(lo)
        if hi is not None:
            ex.keywords["maxItems"] = int(hi)
    else:
        ex.cues.add("range")
        return
    ex.spans["range"] = " | ".join(span)


FIELD_RE = {
    "YYYY": r"\d{4}", "YY": r"\d{2}",
    "MONTH": r"(?:0[1-9]|1[0-2])", "DD": r"(?:0[1-9]|[12]\d|3[01])",
    "HH": r"(?:[01]\d|2[0-3])", "MIN": r"[0-5]\d", "SS": r"[0-5]\d",
}


def date_token_to_pattern(token: str) -> str:
    """'MM/DD/YYYY' -> month/day/year with value ranges, so the pattern tells MM/DD from DD/MM where it can.

    MM is a month in the date part and minutes in the time part (after HH, a 'T' or a space, or next to ':').
    """
    zulu = token.endswith("Z")
    parts = re.split(r"([-/.:T ])", token[:-1] if zulu else token)
    out, time_part = [], False
    for i, p in enumerate(parts):
        u = p.upper()
        if u in ("T", " "):
            time_part = True
            out.append(re.escape(p))
        elif u == "YYYY" or u == "YY" or u == "DD" or u == "SS":
            out.append(FIELD_RE[u])
        elif u == "HH":
            time_part = True
            out.append(FIELD_RE["HH"])
        elif u == "MM":
            near_colon = (i > 0 and parts[i - 1] == ":") or (i + 1 < len(parts) and parts[i + 1] == ":")
            out.append(FIELD_RE["MIN"] if (time_part or near_colon) else FIELD_RE["MONTH"])
        else:
            out.append(re.escape(p))
    return "^" + "".join(out) + ("Z" if zulu else "") + "$"


def extract_format(desc: str, jtype: str | None, name: str, ex: Extraction) -> None:
    if jtype != "string":
        if FORMAT_CUE.search(desc) or DATE_TOKEN.search(desc):
            ex.cues.add("format")
        return
    if "format" in name.lower() or "pattern" in name.lower():
        # the parameter *is* a format string ("Default is 'MM-DD-YYYY'"); its value is not a date
        if FORMAT_CUE.search(desc) or DATE_TOKEN.search(desc):
            ex.cues.add("format")
        return
    if FREEFORM_RE.search(desc) or re.search(r"\bdate ?/ ?time\b|\bdate or (?:date-?)?time\b", desc, re.I):
        if FORMAT_CUE.search(desc) or DATE_TOKEN.search(desc) or ISO_DATE.search(desc):
            ex.cues.add("format")
        return
    if re.search(r"\b(typically|usually|often|generally|normally|ideally|recommended)\b[^.]{0,40}(?:format|\b(?:YYYY|HH|MM)\b)", desc, re.I) \
            or re.search(r"\b(?:such as|for example|for instance)\b[^.]{0,40}\bformat\b", desc, re.I):
        ex.cues.add("format")  # "typically / such as a timestamp in the format …" is advice or an example
        return
    tokens = []
    for m in DATE_TOKEN.finditer(desc):
        if desc[max(0, m.start() - 1):m.start()] == "=":
            ex.cues.add("format")  # "(id=YYYY-MM)" describes another value
            return
        tok = m.group(0)
        nxt = desc[m.end():m.end() + 2]
        if nxt[:1] == "Z" and not nxt[1:2].isalpha():
            if re.search(r"time ?zone (?:is )?not included|without (?:a )?time ?zone|no time ?zone", desc, re.I):
                ex.cues.add("format")  # the example shows 'Z', the prose says there is no zone
                return
            tok += "Z"  # 'YYYY-MM-DDTHH:MM:SSZ'
        elif re.match(r"[-/.:]?[A-Za-z]", nxt):
            ex.cues.add("format")  # truncated or misspelled token such as 'MM-DD-YYY'
            return
        tokens.append(tok)
    distinct = list(dict.fromkeys(tokens))
    if tokens and re.search(r"\bor\b|\b(?:YYYYMMDD|DDMMYYYY|MMDDYYYY)\b", desc):
        ex.cues.add("format")  # "YYYYMMDD or YYYY-MM-DD": several formats are accepted
        return
    if tokens and (len(tokens) > 1 or SENTINEL_RE.search(desc)):
        ex.cues.add("format")  # 'YYYY-MM-DD to YYYY-MM-DD', or a documented sentinel such as 'dontcare'
        return
    if len(distinct) == 1:
        tok = distinct[0]
        if tok.upper() == "YYYY-MM-DD":
            ex.keywords["format"] = "date"
        else:
            ex.keywords["pattern"] = date_token_to_pattern(tok)
        ex.spans["format"] = tok
        return
    if len(distinct) > 1:
        ex.cues.add("format")
        return
    if SENTINEL_RE.search(desc) and (ISO_DATE.search(desc) or EMAIL_RE.search(desc)):
        ex.cues.add("format")
        return
    has_offset = re.search(r"\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})\b|\bUTC\b|time ?zone|offset|RFC ?3339", desc, re.I)
    no_offset_example = re.search(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?![\d:.Z+-])", desc)
    if ISO_DATETIME.search(desc) and (not has_offset or no_offset_example):
        ex.cues.add("format")  # RFC 3339 date-time requires an offset; the prose does not promise one
        return
    if ISO_DATETIME.search(desc):
        ex.keywords["format"] = "date-time"
        ex.spans["format"] = ISO_DATETIME.search(desc).group(0)
        return
    if ISO_DATE.search(desc) and re.search(r"\d{4}-\d{2}-\d{2}T\d{2}", desc) and has_offset and not no_offset_example:
        ex.keywords["format"] = "date-time"  # the example shows a time part
        ex.spans["format"] = ISO_DATE.search(desc).group(0)
        return
    if re.search(r"\bISO[ -]?8601 date\b(?![- ]?time)|\bdate (?:\()?in ISO[ -]?8601\b|\bdate \(ISO[ -]?8601\)", desc, re.I) \
            and not re.search(r"time", name, re.I):
        ex.keywords["format"] = "date"
        ex.spans["format"] = ISO_DATE.search(desc).group(0)
        return
    if re.search(r"\b(?:in|a|valid|as an?)\s+UUID(?:\s+format)?\b|\bUUID format\b", desc) and \
            not re.search(r"\b(typically|usually|often|e\.g|such as|or)\b[^.]{0,20}UUID", desc, re.I):
        ex.keywords["format"] = "uuid"
        ex.spans["format"] = "UUID"
        return
    email_stated = re.search(r"\bvalid e-?mail(?: address)?\b|\be-?mail format\b|\bformat[^.]{0,25}\be-?mail\b", desc, re.I)
    if email_stated and "<" not in desc:
        ex.keywords["format"] = "email"
        ex.spans["format"] = EMAIL_RE.search(desc).group(0)
        return
    if re.search(r"\b24-?hour(?: clock)? format\b", desc, re.I) and re.search(r"['\"]\d{2}:\d{2}['\"]", desc) \
            and not re.search(r"\d{2}:\d{2}:\d{2}", desc):
        ex.keywords["pattern"] = date_token_to_pattern("HH:MM")
        ex.spans["format"] = "HH:MM"
        return
    if FORMAT_CUE.search(desc):
        ex.cues.add("format")


def has_kw(node: dict, *keys: str) -> bool:
    """True if any key is set on the node itself or on one of its anyOf/oneOf/allOf branches."""
    if any(k in node for k in keys):
        return True
    for comb in ("anyOf", "oneOf", "allOf"):
        for b in node.get(comb, []) or []:
            if isinstance(b, dict) and any(k in b for k in keys):
                return True
    return False


def node_type(node: dict) -> str | None:
    """The single non-null type of a node: "string", ["string", "null"] and anyOf [{string}, {null}] all give "string"."""
    t = node.get("type")
    if isinstance(t, str):
        return t
    types = t if isinstance(t, list) else [b.get("type") for b in node.get("anyOf", []) if isinstance(b, dict)]
    types = [x for x in types if isinstance(x, str) and x != "null"]
    return types[0] if len(set(types)) == 1 else None


def extract(name: str, node: dict, is_required: bool) -> Extraction:
    """Extract constraints stated in `node['description']` that are not yet schema keywords."""
    desc = node.get("description") or ""
    jtype = node_type(node)
    ex = Extraction()
    if not has_kw(node, "default"):
        extract_default(desc, jtype, ex, node.get("enum") or (node.get("items") or {}).get("enum"))
    if not has_kw(node, "enum", "const") and not (isinstance(node.get("items"), dict) and "enum" in node["items"]):
        extract_enum(desc, jtype, ex, name)
    if not has_kw(node, "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
                  "minLength", "maxLength", "minItems", "maxItems", "enum", "const"):
        items = node.get("items") if isinstance(node.get("items"), dict) else {}
        extract_range(desc, jtype, ex, items.get("type"))
    if not has_kw(node, "format", "pattern"):
        extract_format(desc, jtype, name, ex)
    if REQUIRED_RE.search(desc) and not is_required and not CONDITIONAL_REQUIRED.search(desc):
        ex.required = True
        ex.spans["required"] = REQUIRED_RE.search(desc).group(0)
    if OPTIONAL_RE.search(desc) and is_required:
        ex.optional_conflict = True
    return ex
