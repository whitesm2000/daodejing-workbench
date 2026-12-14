"""Polite MediaWiki API fetcher for zh.wikisource.org -> data/raw/."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

from . import sources as S

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

_last_call = 0.0


def _get_json(params: dict) -> dict:
    """One paced, gzip-enabled API call. Only ever talks to S.API_URL."""
    global _last_call
    wait = S.MIN_INTERVAL_SECONDS - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    q = dict(params)
    q.update({"format": "json", "formatversion": "2"})
    url = S.API_URL + "?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(
        url, headers={"User-Agent": S.USER_AGENT, "Accept-Encoding": "gzip"}
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
            if resp.headers.get("Content-Encoding") == "gzip":
                data = gzip.decompress(data)
    finally:
        _last_call = time.monotonic()
    out = json.loads(data.decode("utf-8"))
    if "error" in out:
        raise RuntimeError(f"API error for {params}: {out['error']}")
    return out


def fetch_wikitext(title: str) -> tuple[str, int, str]:
    d = _get_json(
        {
            "action": "query",
            "prop": "revisions",
            "rvprop": "content|ids|timestamp",
            "rvslots": "main",
            "titles": title,
            "redirects": "1",
        }
    )
    page = d["query"]["pages"][0]
    if page.get("missing"):
        raise RuntimeError(f"page missing: {title}")
    rev = page["revisions"][0]
    return rev["slots"]["main"]["content"], int(rev["revid"]), rev.get("timestamp", "")


def fetch_parsed(title: str) -> tuple[str, int, str]:
    d = _get_json(
        {"action": "parse", "page": title, "prop": "text|revid", "redirects": "1",
         "disablelimitreport": "1"}
    )
    p = d["parse"]
    revid = int(p["revid"])
    ts = ""
    try:
        t = _get_json(
            {"action": "query", "prop": "revisions", "rvprop": "ids|timestamp",
             "revids": str(revid)}
        )
        ts = t["query"]["pages"][0]["revisions"][0].get("timestamp", "")
    except Exception:  # timestamp is advisory metadata only
        pass
    return p["text"], revid, ts


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def fetch_all(raw_dir: Path = RAW_DIR, only: list[str] | None = None) -> dict:
    manifest: dict = {}
    mpath = raw_dir / "manifest.json"
    if mpath.exists():
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for src in S.SOURCES:
        if only and src.source_id not in only:
            continue
        print(f"fetching {src.source_id}: {src.page_title}", flush=True)
        if src.fetch_mode == S.WIKITEXT:
            text, revid, ts = fetch_wikitext(src.page_title)
        else:
            text, revid, ts = fetch_parsed(src.page_title)
        data = text.replace("\r\n", "\n").encode("utf-8")
        _atomic_write(raw_dir / src.filename, data)
        manifest[src.source_id] = {
            "source_id": src.source_id,
            "page_title": src.page_title,
            "fetch_mode": src.fetch_mode,
            "revid": revid,
            "timestamp": ts,
            "url": src.url,
            "license": S.LICENSE,
            "file": src.filename,
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    manifest = dict(sorted(manifest.items()))
    _atomic_write(
        mpath,
        (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )
    return manifest
