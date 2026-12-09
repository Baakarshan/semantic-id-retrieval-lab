"""Rebuild the MiniOneRec 5-core panel with immutable compound item text."""

import datetime
import hashlib
import json
import os
from pathlib import Path
from prepare import atomic, panel, upstream, UPSTREAM


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(4 << 20):
            h.update(chunk)
    return h.hexdigest()


def category_text(row):
    parts = []

    def collect(value):
        if isinstance(value, list):
            for part in value:
                collect(part)
        elif isinstance(value, str) and value.strip() and value not in parts:
            parts.append(value)

    collect(row.get("main_category"))
    collect(row.get("categories"))
    return " > ".join(parts)


def main():
    dest = Path("work/data")
    raw = Path(os.environ.get("CF_AMAZON_DIR", "work/assets/amazon"))
    lock = json.loads(Path("configs/hub-lock.json").read_text())
    files = {}
    for spec in lock:
        if spec["group"] != "amazon":
            continue
        path = raw / Path(spec["path"]).name
        if path.stat().st_size != spec["size"] or sha(path) != spec["digest"]:
            raise ValueError(f"Amazon source differs from pinned file {path.name}")
        files[path.name] = spec["digest"]
    if len(files) != 2:
        raise ValueError("Expected two frozen Amazon files")
    if (dest / "complete.json").exists():
        saved = json.loads((dest / "complete.json").read_text())
        if saved.get("raw_sha256") == files and all(
            sha(dest / f) == s for f, s in saved["hash"].items()
        ):
            return
    module = upstream()
    start, end = [
        int(datetime.datetime(*d, tzinfo=datetime.timezone.utc).timestamp())
        for d in [(2018, 10, 1), (2023, 9, 1)]
    ]
    events = []
    for line in (raw / "Industrial_and_Scientific.jsonl").open():
        r = json.loads(line)
        ts = r["timestamp"] // 1000
        if r.get("user_id") and r.get("parent_asin") and start <= ts <= end:
            events.append(
                dict(
                    user_id=r["user_id"],
                    asin=r["parent_asin"],
                    timestamp=ts,
                    ms=r["timestamp"],
                )
            )
    eligible = {r["asin"] for r in events}
    metadata = {}
    for line in (raw / "meta_Industrial_and_Scientific.jsonl").open():
        r = json.loads(line)
        asin = r.get("parent_asin")
        if asin not in eligible:
            continue
        title = module.clean_text(r.get("title") or "")
        if title:
            description = r.get("description") or ""
            if isinstance(description, list):
                description = " ".join(map(str, description))
            metadata[asin] = (
                title,
                module.clean_text(category_text(r)),
                module.clean_text(description),
            )
    reviews, uc, ic = module.k_core_filter_amazon23(
        events, metadata, K=5, start_timestamp=start, end_timestamp=end
    )
    if min(uc.values()) < 5 or min(ic.values()) < 5:
        raise ValueError("Invalid 5-core")
    user_ids, item_ids, rows = {}, {}, []
    for r in reviews:
        user = user_ids.setdefault(r["user_id"], len(user_ids))
        item = item_ids.setdefault(r["asin"], len(item_ids))
        rows.append((user, item, r["ms"]))
    items = [
        dict(
            item=i,
            asin=a,
            title=metadata[a][0],
            category=metadata[a][1],
            description=metadata[a][2],
        )
        for a, i in item_ids.items()
    ]
    splits = panel(rows, items)
    train_items = sorted(
        {i for row in splits["train"] for i in [*row["history"], row["item"]]}
    )
    bounds = {s: [rs[0]["timestamp"], rs[-1]["timestamp"]] for s, rs in splits.items()}
    if (
        not bounds["train"][1]
        < bounds["valid"][0]
        <= bounds["valid"][1]
        < bounds["test"][0]
    ):
        raise ValueError("Overlapping timestamp windows")
    atomic(dest / "items.jsonl", items, True)
    atomic(dest / "train_items.json", train_items)
    for s, rs in splits.items():
        atomic(dest / (s + ".jsonl"), rs, True)
    summary = dict(
        upstream=UPSTREAM,
        raw_sha256=files,
        time_unit="unix_milliseconds",
        min_user=min(uc.values()),
        min_item=min(ic.values()),
        history_max=10,
        bounds=bounds,
        records={s: len(v) for s, v in splits.items()},
        items=len(items),
        users=len(uc),
        train_catalog=len(train_items),
        category_present=sum(bool(i["category"]) for i in items),
        hash={
            p.name: sha(p)
            for p in sorted(dest.glob("*.json*"))
            if p.name != "complete.json"
        },
    )
    atomic("experiments/data_summary.json", summary)
    atomic(dest / "complete.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
