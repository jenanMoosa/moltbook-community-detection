#!/usr/bin/env python3
"""
collect_bluesky.py (version 3) - build a pseudonymised Bluesky reply network for one time
window, by snowball sampling through Bluesky's public APIs (no login, no API key).

Version 3 crawls WORKERS accounts at a time (at most REQ_PER_SEC requests per second to any
one server). Like version 2, it jumps straight to the window: each account's posts are read from its own data
server (com.atproto.repo.listRecords), starting at the window's end date, instead of paging
back from today. Every account prints one progress line.

What it stores, per reply post in the window, and nothing else:
    post_id, author, parent_author, parent_post, root_post  -> hashed (HMAC-SHA256)
    created_utc, self_reply
No post text, profiles, likes or follows. Real identifiers appear only in the local resume
file (bluesky_state.json), which must never be shared.

Sampling (snowball in both directions, to avoid biasing towards popular accounts):
    1. Start from the seed handles in seeds.txt (one per line).
    2. For each account, read its posts in the window; every reply gives an edge
       account -> author of the post it replies to.
    3. For up to THREADS_PER_USER of its posts in the window that received replies, read the
       direct replies to discover accounts that reply TO it.
    4. New accounts from both directions join the queue, breadth-first.
    5. Stop at TARGET active accounts (at least one post in the window).

Window: created_at in [2026-01-28, 2026-02-27) UTC (the MoltGraph window).
Usage:   python collect_bluesky.py [--target 9000]     (Ctrl+C is safe; run again to resume)
Output:  bluesky_edges.csv.gz, bluesky_nodes.csv.gz   (pseudonymised output)
         bluesky_state.json, bluesky_salt.txt         (keep private, never share)
Needs only Python 3.9+ (standard library).
"""
import argparse
import concurrent.futures as cf
import csv
import threading
import gzip
import hashlib
import hmac
import json
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path

VERSION = 2
APPVIEW = "https://public.api.bsky.app/xrpc/"
START = datetime(2026, 1, 28, tzinfo=timezone.utc)
END = datetime(2026, 2, 27, tzinfo=timezone.utc)
THREADS_PER_USER = 5       # most-replied posts per account whose direct repliers are read
MAX_PAGES = 30             # safety cap per account (100 records per page)
REQ_PER_SEC = 5            # per data server (accounts are spread over many of these)
SHARED_RATE = {"public.api.bsky.app": 8, "plc.directory": 8}   # shared servers, under their limits
WORKERS = 6                # accounts crawled at the same time
HERE = Path(__file__).resolve().parent
STATE, SALT = HERE / "bluesky_state.json", HERE / "bluesky_salt.txt"
EDGES, NODES = HERE / "bluesky_edges.csv.gz", HERE / "bluesky_nodes.csv.gz"
EDGE_FIELDS = ["post_id", "author", "parent_author", "parent_post", "root_post",
               "created_utc", "self_reply"]
B32 = "234567abcdefghijklmnopqrstuvwxyz"
_next_slot, _pace_lock = {}, threading.Lock()


def _pace(host):
    """At most REQ_PER_SEC requests per second to any one server, across all workers."""
    with _pace_lock:
        now = time.time()
        slot = max(now, _next_slot.get(host, 0.0))
        _next_slot[host] = slot + 1.0 / SHARED_RATE.get(host, REQ_PER_SEC)
    if slot > now:
        time.sleep(slot - now)


def fetch(url):
    """GET a URL as JSON, pacing requests per server and backing off on rate limits; None if unavailable."""
    host = urllib.parse.urlparse(url).netloc
    for attempt in range(6):
        _pace(host)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "academic-research-network-study"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            return None
        except (urllib.error.URLError, TimeoutError, ConnectionError, ValueError):
            time.sleep(min(60, 5 * 2 ** attempt))
    return None


def xrpc(base, method, **params):
    return fetch(base + method + "?" + urllib.parse.urlencode(params, doseq=True))


def tid(dt):
    """Record key (TID) for a moment in time: records are keyed by creation time."""
    n = (int(dt.timestamp() * 1_000_000) << 10)
    s = ""
    for _ in range(13):
        s = B32[n & 31] + s
        n >>= 5
    return s


def tid_time(key):
    n = 0
    for ch in key:
        if ch not in B32:
            return None
        n = n * 32 + B32.index(ch)
    try:
        return datetime.fromtimestamp((n >> 10) / 1_000_000, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def parse_time(s):
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def did_of(uri):
    return uri.split("/")[2] if uri and uri.startswith("at://") else None


_pds, _pds_lock = {}, threading.Lock()


def resolve(actor):
    if actor.startswith("did:"):
        return actor
    r = xrpc(APPVIEW, "com.atproto.identity.resolveHandle", handle=actor)
    return r.get("did") if r else None


def pds_of(did):
    with _pds_lock:
        if did in _pds:
            return _pds[did]
    if did.startswith("did:plc:"):
        doc = fetch("https://plc.directory/" + did)
    elif did.startswith("did:web:"):
        doc = fetch("https://" + did[8:] + "/.well-known/did.json")
    else:
        doc = None
    url = None
    for s in (doc or {}).get("service", []):
        if s.get("id", "").endswith("#atproto_pds"):
            url = s.get("serviceEndpoint", "").rstrip("/") + "/xrpc/"
    with _pds_lock:
        _pds[did] = url
    return url


def work(did):
    """Everything fetched for one account (runs in a worker thread; writes nothing)."""
    t0 = time.time()
    out, own, n_in = crawl_account(did)
    found = repliers(own) if n_in else []
    return out, n_in, found, time.time() - t0


def crawl_account(did):
    """Returns (replies_out, own_post_uris_in_window, n_posts_in_window)."""
    base = pds_of(did)
    if not base:
        return [], [], 0
    out, own, n_in = [], [], 0
    cursor = tid(END + timedelta(days=1))
    for _ in range(MAX_PAGES):
        page = xrpc(base, "com.atproto.repo.listRecords", repo=did,
                    collection="app.bsky.feed.post", limit=100, cursor=cursor)
        recs = (page or {}).get("records", [])
        if not recs:
            break
        oldest = None
        for r in recs:
            uri, val = r.get("uri", ""), r.get("value", {})
            rk = uri.rsplit("/", 1)[-1]
            kt = tid_time(rk)
            if kt and (oldest is None or kt < oldest):
                oldest = kt
            t = parse_time(val.get("createdAt"))
            if t is None or not (START <= t < END):
                continue
            n_in += 1
            reply = val.get("reply")
            if reply:
                out.append({"uri": uri, "parent": reply.get("parent", {}).get("uri"),
                            "root": reply.get("root", {}).get("uri"), "t": t})
            own.append(uri)
        cursor = page.get("cursor")
        if not cursor or (oldest and oldest < START - timedelta(days=2)):
            break
    return out, own, n_in


def repliers(own_uris):
    """Accounts replying to the account's most-replied posts in the window."""
    counts = []
    for i in range(0, min(len(own_uris), 100), 25):
        r = xrpc(APPVIEW, "app.bsky.feed.getPosts", uris=own_uris[i:i + 25])
        for p in (r or {}).get("posts", []):
            if p.get("replyCount", 0) > 0:
                counts.append((p["replyCount"], p["uri"]))
    found = []
    for _, uri in sorted(counts, reverse=True)[:THREADS_PER_USER]:
        th = xrpc(APPVIEW, "app.bsky.feed.getPostThread", uri=uri, depth=1, parentHeight=0)
        for rp in ((th or {}).get("thread", {}).get("replies") or []):
            d = rp.get("post", {}).get("author", {}).get("did")
            if d:
                found.append(d)
    return found


def load_salt():
    if SALT.exists():
        return SALT.read_text().strip().encode()
    s = secrets.token_hex(32)
    SALT.write_text(s + "\n")
    print(f"created secret salt in {SALT.name} - keep it private, never send it", flush=True)
    return s.encode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", type=int, default=9000)
    ap.add_argument("--seeds", default=str(HERE / "seeds.txt"))
    args = ap.parse_args()
    salt = load_salt()
    h = lambda x: hmac.new(salt, x.encode(), hashlib.sha256).hexdigest()[:20] if x else ""

    st = json.loads(STATE.read_text()) if STATE.exists() else None
    if st and st.get("version") != VERSION:
        print("old version-1 run found: starting fresh (its files are replaced)", flush=True)
        st = None
        for f in (EDGES, NODES):
            if f.exists():
                f.unlink()
    if st:
        print(f"resuming: {len(st['done'])} crawled, {st['active']} active, {len(st['queue'])} queued", flush=True)
    else:
        seeds = [l.strip().lstrip("@") for l in open(args.seeds, encoding="utf-8") if l.strip()]
        st = {"version": VERSION, "queue": [], "done": {}, "seen": [], "active": 0}
        for s in seeds:
            d = resolve(s)
            print(f"seed {s}: {'ok' if d else 'NOT FOUND - check spelling'}", flush=True)
            if d and d not in st["seen"]:
                st["queue"].append([d, 0])
                st["seen"].append(d)
        if not st["queue"]:
            sys.exit("no seed could be resolved - check seeds.txt")
        if EDGES.exists():
            EDGES.unlink()
    queue, seen = deque(st["queue"]), set(st["seen"])

    new_file = not EDGES.exists()
    with gzip.open(EDGES, "at", newline="", encoding="utf-8") as fe:
        we = csv.writer(fe)
        if new_file:
            we.writerow(EDGE_FIELDS)
        pool = cf.ThreadPoolExecutor(max_workers=WORKERS)
        running = {}                     # future -> (did, depth); unfinished ones go back to the queue
        try:
            while (queue or running) and st["active"] < args.target:
                while queue and len(running) < WORKERS and st["active"] < args.target:
                    did, depth = queue.popleft()
                    if did in st["done"] or any(d == did for d, _ in running.values()):
                        continue
                    running[pool.submit(work, did)] = (did, depth)
                if not running:
                    break
                finished, _ = cf.wait(list(running), return_when=cf.FIRST_COMPLETED)
                for fut in finished:
                    did, depth = running.pop(fut)
                    out, n_in, found_rep, secs = fut.result()
                    st["done"][did] = depth
                    found = []
                    if n_in:
                        st["active"] += 1
                        for e in out:
                            pa = did_of(e["parent"])
                            we.writerow([h(e["uri"]), h(did), h(pa), h(e["parent"]), h(e["root"]),
                                         int(e["t"].timestamp()), int(pa == did)])
                            if pa:
                                found.append(pa)
                        found += found_rep
                    new = 0
                    for d in found:
                        if d not in seen:
                            seen.add(d)
                            queue.append([d, depth + 1])
                            new += 1
                    print(time.strftime("%H:%M:%S"), f"account {len(st['done'])}: {n_in} posts, {len(out)} replies in window, "
                          f"+{new} new | active {st['active']}/{args.target}, queued {len(queue)} ({secs:.1f}s)",
                          flush=True)
                    if len(st["done"]) % 20 == 0:
                        fe.flush()
                        st["queue"] = [list(v) for v in running.values()] + list(queue)
                        st["seen"] = list(seen)
                        STATE.write_text(json.dumps(st))
        except KeyboardInterrupt:
            print("\nstopping - finishing the accounts in progress is skipped; they will be redone on resume", flush=True)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            st["queue"] = [list(v) for v in running.values()] + list(queue)   # unfinished accounts first
            st["seen"] = list(seen)
            STATE.write_text(json.dumps(st))
            fe.flush()

    with gzip.open(NODES, "wt", newline="", encoding="utf-8") as fn:
        wn = csv.writer(fn)
        wn.writerow(["account", "depth"])
        for k, dep in st["done"].items():
            wn.writerow([h(k), dep])
    print(f"wrote {EDGES.name} and {NODES.name}: {len(st['done'])} accounts crawled, {st['active']} active", flush=True)
    if st["active"] >= args.target:
        print("target reached - send bluesky_edges.csv.gz and bluesky_nodes.csv.gz", flush=True)


if __name__ == "__main__":
    main()
