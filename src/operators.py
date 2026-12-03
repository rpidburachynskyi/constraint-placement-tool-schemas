"""Defect operators: place one constraint of one parameter in a controlled way.

For a parameter whose constraint C is known exactly (a schema keyword, or a keyword the extractor took from prose),
every condition starts from the same *base*: the original node with C removed both from the keywords and from the
description text. Then:

    KW     base + keyword(s) of C                    constraint only in the schema
    BOTH   base + keyword(s) + canonical sentence    what the repairer produces (keyword next to the prose)
    PROSE  base + canonical sentence                 constraint only in the description
    NONE   base                                      constraint absent

The canonical sentence is rendered from the keyword, so KW, BOTH and PROSE carry the same information by
construction. NATURAL (the untouched original) is kept as a reference condition. All other parameters and all other
functions of the task stay as in BFCL.
"""

from __future__ import annotations

import copy
import json
import re

from jsonschema import Draft202012Validator

from src.extract import extract

CONDITIONS = ["NATURAL", "KW", "BOTH", "PROSE", "NONE"]

TYPE_KEYWORDS = {
    "enum": ("enum", "items.enum"),
    "format": ("format", "pattern"),
    "range": ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength",
              "minItems", "maxItems", "items.minimum", "items.maximum", "items.exclusiveMinimum"),
    "default": ("default",),
}

FORMAT_TEXT = {"date": "YYYY-MM-DD", "date-time": "an ISO 8601 date-time such as 2024-01-31T09:00:00Z",
               "email": "an email address", "uuid": "a UUID"}


def _fmt_value(v) -> str:
    if isinstance(v, str):
        return f"'{v}'"
    if isinstance(v, bool):
        return "true" if v else "false"
    return json.dumps(v)


def canonical_sentence(ctype: str, kw: dict, template: str | None = None) -> str | None:
    if ctype == "enum":
        vals = kw.get("enum") or kw.get("items.enum")
        joined = ", ".join(_fmt_value(v) for v in vals)
        return f"Must be one of {joined}." if "enum" in kw else f"Each item must be one of {joined}."
    if ctype == "format":
        if "format" in kw:
            t = FORMAT_TEXT.get(kw["format"])
            return f"Use the format {t}." if t and kw["format"] in ("date",) else (f"Must be {t}." if t else None)
        return f"Use the format {template}." if template else None
    if ctype == "range":
        parts = []
        lo = kw.get("minimum", kw.get("items.minimum"))
        hi = kw.get("maximum", kw.get("items.maximum"))
        exlo = kw.get("exclusiveMinimum", kw.get("items.exclusiveMinimum"))
        subject = "Each item must be" if any(k.startswith("items.") for k in kw) else "Must be"
        if "minLength" in kw or "maxLength" in kw:
            a, b = kw.get("minLength"), kw.get("maxLength")
            if a is not None and b is not None:
                return f"Must be {a} to {b} characters long."
            return f"Must be at least {a} characters long." if a is not None else f"Must be at most {b} characters long."
        if "minItems" in kw or "maxItems" in kw:
            a, b = kw.get("minItems"), kw.get("maxItems")
            if a is not None and b is not None:
                return f"Must contain {a} to {b} items."
            return f"Must contain at least {a} items." if a is not None else f"Must contain at most {b} items."
        if lo is not None and hi is not None:
            return f"{subject} between {_fmt_value(lo)} and {_fmt_value(hi)} inclusive."
        if lo is not None:
            parts.append(f"{subject} at least {_fmt_value(lo)}.")
        if hi is not None:
            parts.append(f"{subject} at most {_fmt_value(hi)}.")
        if exlo is not None:
            parts.append(f"{subject} greater than {_fmt_value(exlo)}.")
        return " ".join(parts) or None
    if ctype == "default":
        return f"Default is {_fmt_value(kw['default'])}."
    return None


_SENT = re.compile(r"[^.!?]*(?:[.!?](?=\s|$)|$)")


def strip_span(desc: str, span: str) -> str | None:
    """Remove the clause that states `span` from `desc`. Returns None when the span is not found."""
    pos = desc.find(span)
    if pos < 0:
        return None
    end = pos + len(span)
    # 1) inside parentheses: drop the whole parenthetical
    open_p = desc.rfind("(", 0, pos)
    close_p = desc.find(")", end)
    if open_p != -1 and close_p != -1 and desc.rfind(")", open_p, pos) == -1:
        out = desc[:open_p].rstrip() + desc[close_p + 1:]
        return _tidy(out)
    # locate the sentence
    s_start = max(desc.rfind(". ", 0, pos) + 2 if desc.rfind(". ", 0, pos) != -1 else 0, 0)
    s_end_m = re.search(r"[.!?](?=\s|$)", desc[end:])
    s_end = end + s_end_m.end() if s_end_m else len(desc)
    sentence = desc[s_start:s_end]
    rel = pos - s_start
    # 2) in a trailing comma clause: drop from that comma to the sentence end
    comma = sentence.rfind(",", 0, rel)
    if comma != -1:
        out = desc[:s_start + comma] + ("." if sentence.rstrip().endswith(".") else "") + desc[s_end:]
        return _tidy(out)
    # 3) otherwise drop the sentence
    return _tidy(desc[:s_start] + desc[s_end:])


_LEAD = r"(?:,?\s*(?:ranging|with a scale|on a scale|in the range|range)\s+)?"


def remove_span(desc: str, span: str) -> str | None:
    """Like strip_span, but also finds spans the extractor read from text with parentheticals removed
    ("from 1.0 (very bad) to 5.0 (excellent)") and the synthesised 24-hour template; those are cut out directly."""
    if span in desc:
        return strip_span(desc, span)
    if span == "HH:MM":
        m = re.search(r"\s*(?:in\s+)?(?:a\s+)?24-hour format(?:,?\s*(?:such as|e\.g\.,?|like|for example)\s*'[^']*')?", desc, re.I)
    else:
        words = [re.escape(w) for w in span.split()]
        m = re.search(_LEAD + r"(?:\s*\([^)]*\))?\s+".join(words) + r"(?:\s*\([^)]*\))?", desc, re.I)
    if not m:
        return None
    return _tidy(desc[:m.start()] + desc[m.end():])


def _tidy(s: str) -> str:
    s = re.sub(r"\s+([.,;:])", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = re.sub(r"\.\.+", ".", s)
    s = re.sub(r",\s*\.", ".", s)
    return s.strip(" ,;")


def _apply_kw(node: dict, kw: dict) -> dict:
    node = copy.deepcopy(node)
    for k, v in kw.items():
        if k.startswith("items."):
            node.setdefault("items", {"type": "string"})[k.split(".", 1)[1]] = v
        else:
            node[k] = v
    return node


def _remove_kw(node: dict, ctype: str) -> tuple[dict, dict]:
    node = copy.deepcopy(node)
    removed = {}
    for k in TYPE_KEYWORDS[ctype]:
        if k.startswith("items."):
            items = node.get("items")
            sub = k.split(".", 1)[1]
            if isinstance(items, dict) and sub in items:
                removed[k] = items.pop(sub)
        elif k in node:
            removed[k] = node.pop(k)
    return node, removed


class NotManipulable(Exception):
    pass


def build_conditions(name: str, node: dict, is_required: bool, ctype: str) -> dict:
    """Return {condition: (node, required_flag)} plus metadata for one parameter and one constraint type.

    Raises NotManipulable when the constraint cannot be isolated cleanly (then the item is excluded and logged).
    """
    if ctype == "required":
        return _build_required(name, node, is_required)
    base, kw = _remove_kw(node, ctype)
    desc = node.get("description") or ""
    source = "schema" if kw else None
    if not kw:
        ex = extract(name, node, is_required)
        kw = {k: v for k, v in ex.keywords.items() if k in TYPE_KEYWORDS[ctype]}
        if not kw:
            raise NotManipulable("no constraint of this type")
        source = "prose"
        span = ex.spans.get(ctype)
        stripped = remove_span(desc, span.split(" | ")[0]) if span else None
        if stripped is None:
            raise NotManipulable("span not found in description")
        # the other range spans, if several
        if span and " | " in span:
            for extra in span.split(" | ")[1:]:
                stripped = remove_span(stripped, extra) or stripped
        base_desc = stripped
    else:
        # the schema has the keyword; the prose may repeat it, which must go too
        ex = extract(name, {k: v for k, v in base.items()}, is_required)
        span = ex.spans.get(ctype)
        base_desc = remove_span(desc, span.split(" | ")[0]) if span else desc
        if base_desc is None:
            base_desc = desc
    # check that the base no longer states the constraint
    check = extract(name, dict(base, description=base_desc), is_required)
    if any(k in TYPE_KEYWORDS[ctype] for k in check.keywords):
        raise NotManipulable("constraint still extractable from the base description")
    template = ex.spans.get("format") if ctype == "format" and "pattern" in kw and source == "prose" else None
    sentence = canonical_sentence(ctype, kw, template)
    if sentence is None:
        raise NotManipulable("no canonical sentence")
    base_node = dict(base, description=base_desc)
    prose_desc = (base_desc + " " + sentence).strip() if base_desc else sentence
    conds = {
        "NATURAL": (copy.deepcopy(node), is_required),
        "KW": (_apply_kw(base_node, kw), is_required),
        "BOTH": (_apply_kw(dict(base_node, description=prose_desc), kw), is_required),
        "PROSE": (dict(base_node, description=prose_desc), is_required),
        "NONE": (base_node, is_required),
    }
    for c, (n, _) in conds.items():
        Draft202012Validator.check_schema(n)
    return {"conditions": conds, "keywords": kw, "sentence": sentence, "source": source}


def _build_required(name: str, node: dict, is_required: bool) -> dict:
    """Presence: KW = listed in `required`; PROSE = 'Required.' in text only; BOTH; NONE = neither."""
    desc = node.get("description") or ""
    base_desc = re.sub(r"^\s*\(?required\)?\s*[.:,\-)]\s*|\s*\(required\)", " ", desc, flags=re.I).strip()
    if not is_required and not extract(name, node, is_required).required:
        raise NotManipulable("parameter is not required")
    base_node = dict(node, description=base_desc)
    sentence = "Required."
    prose_node = dict(node, description=(sentence + " " + base_desc).strip())
    return {"conditions": {
        "NATURAL": (copy.deepcopy(node), is_required),
        "KW": (base_node, True),
        "BOTH": (prose_node, True),
        "PROSE": (prose_node, False),
        "NONE": (base_node, False),
    }, "keywords": {"required": True}, "sentence": sentence, "source": "schema" if is_required else "prose"}
