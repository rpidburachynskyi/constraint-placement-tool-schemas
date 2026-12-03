"""Reissue the requests whose stored response has finish_reason="error" and keep the whole raw response, because
src.run stored only a few fields and the cause was lost. Writes cache/runs/diag_finish_error.jsonl; the main runs stay
as they are.

    OPENROUTER_API_KEY=... python -m src.diag_finish_error
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import threading
import urllib.error
import urllib.request

from src.run import RUNS, URL, ROOT, build_tools, messages

RUNS_TO_CHECK = {"main_gpt-oss-20b": "openai/gpt-oss-20b:Groq", "main_qwen3-14b": "qwen/qwen3-14b:DeepInfra"}
OUT = os.path.join(RUNS, "diag_finish_error.jsonl")
_lock = threading.Lock()


def raw_call(body: dict, key: str) -> dict:
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return {"http": 200, "body": json.load(r)}
    except urllib.error.HTTPError as ex:
        return {"http": ex.code, "body": ex.read()[:3000].decode(errors="replace")}
    except Exception as ex:  # noqa: BLE001  the diagnostic records whatever happened
        return {"http": None, "body": str(ex)[:500]}


def main() -> None:
    key = os.environ["OPENROUTER_API_KEY"]
    pool = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(ROOT, "results", "pool.jsonl"), encoding="utf-8")}
    jobs = []
    for run, spec in RUNS_TO_CHECK.items():
        model, _, provider = spec.partition(":")
        for line in open(os.path.join(RUNS, run + ".jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if r["response"].get("finish_reason") == "error":
                jobs.append((run, model, provider, r))

    def one(job):
        run, model, provider, r = job
        tools, _ = build_tools(pool[r["item"]], r["cond"])
        body = {"model": model, "messages": messages(pool[r["item"]]), "tools": tools, "max_tokens": 4096,
                "usage": {"include": True}, "reasoning": {"effort": "low"},
                "provider": {"order": [provider], "allow_fallbacks": False}}
        res = raw_call(body, key)
        with _lock, open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps({"run": run, "key": r["key"], "item": r["item"], "cond": r["cond"], "rep": r["rep"], **res},
                               ensure_ascii=False) + "\n")

    with cf.ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))
    print(len(jobs))


if __name__ == "__main__":
    main()
