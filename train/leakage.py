#!/usr/bin/env python3
"""Fail-closed zero-overlap leakage gate against the locked GR benchmark manifest.

Pure Python 3 standard library. Checks every candidate or finalized training
image against all 80 `human_scenes` (and optionally `rgbd_scenes` SHA-256s) in
`manifest.json` by:
  1. Image ID (raw, stripped prefix, zero-padded 12-digit COCO, unpadded int)
  2. File SHA-256 (both cached PNG `image_sha256` and raw `upstream_sha256`)
  3. Flickr photo ID (parsed from `staticflickr.com` and `flickr.com/photos/` URLs)
  4. Flickr owner ID / slug (from `flickr.com/photos/<owner>/...` and
     `AuthorProfileUrl`) and normalized author display name
  5. Exact normalized `source_url` and `landing_url`

Note on COCO provenance: COCO 2017 annotation JSON provides `flickr_url`
(`staticflickr.com/<server>/<photo_id>_<secret>_z.jpg`), which carries the
Flickr photo ID but not the Flickr owner ID or author name (matching the
benchmark's `author: null` for `coco_val2017`). Open Images provides both
Flickr owner slug and author display name, and both are enforced strictly.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

STATIC_FLICKR_RE = re.compile(
    r"static\.?flickr\.com/\d+/(\d+)_[0-9a-zA-Z]+", re.IGNORECASE
)
FLICKR_PHOTO_PAGE_RE = re.compile(
    r"flickr\.com/photos/([^/?#]+)/(\d+)", re.IGNORECASE
)
FLICKR_OWNER_RE = re.compile(
    r"flickr\.com/(?:photos|people)/([^/?#]+)", re.IGNORECASE
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SHA256_PREFIX_RE = re.compile(r"^[0-9a-f]{32,64}$")


def norm_url(url: Optional[str]) -> str:
    if not url:
        return ""
    u = url.strip().lower()
    u = re.sub(r"^https?://", "", u)
    return u.rstrip("/")


def norm_text(val: Optional[str]) -> str:
    if not val:
        return ""
    return re.sub(r"\s+", " ", val.strip().lower())


def extract_flickr_photo_id(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    m = FLICKR_PHOTO_PAGE_RE.search(url)
    if m:
        return m.group(2)
    m = STATIC_FLICKR_RE.search(url)
    if m:
        return m.group(1)
    return None


def extract_flickr_owner(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    m = FLICKR_OWNER_RE.search(url)
    if m:
        owner = m.group(1).strip().lower()
        return owner if owner else None
    return None


def expand_image_ids(raw_id: str) -> set[str]:
    s = raw_id.strip().lower()
    if not s:
        return set()
    out = {s}
    for prefix in ("coco_", "oi_"):
        if s.startswith(prefix):
            s = s[len(prefix) :]
            out.add(s)
    if s.isdigit():
        n = str(int(s))
        out.add(n)
        out.add(n.zfill(12))
        out.add(f"coco_{n.zfill(12)}")
    elif re.fullmatch(r"[0-9a-f]{16}", s):
        out.add(f"oi_{s}")
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Blocklist:
    manifest_sha256: str
    split_lock_sha256: str
    human_scene_count: int
    rgbd_scene_count: int
    image_ids: frozenset[str]
    sha256s: frozenset[str]
    rgbd_sha256s: frozenset[str]
    flickr_photo_ids: frozenset[str]
    flickr_owners: frozenset[str]
    authors: frozenset[str]
    urls: frozenset[str]
    _sha_prefixes_32: frozenset[str] = field(repr=False)

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> "Blocklist":
        raw = manifest_path.read_bytes()
        manifest_sha = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw.decode("utf-8"))
        human_scenes = data.get("human_scenes")
        if not isinstance(human_scenes, list) or len(human_scenes) != 80:
            raise ValueError(
                f"expected 80 human_scenes in {manifest_path}, "
                f"got {len(human_scenes) if isinstance(human_scenes, list) else None}"
            )
        split_lock = str(
            (data.get("split_policy") or {}).get("split_lock_sha256", "")
        )

        image_ids: set[str] = set()
        sha256s: set[str] = set()
        flickr_photo_ids: set[str] = set()
        flickr_owners: set[str] = set()
        authors: set[str] = set()
        urls: set[str] = set()

        for scene in human_scenes:
            image_ids.update(expand_image_ids(str(scene["id"])))
            for key in ("image_sha256", "upstream_sha256"):
                val = (scene.get(key) or "").strip().lower()
                if not SHA256_RE.fullmatch(val):
                    raise ValueError(
                        f"scene {scene['id']} missing valid {key}: {val!r}"
                    )
                sha256s.add(val)
            for key in ("source_url", "landing_url"):
                u = scene.get(key)
                nu = norm_url(u)
                if nu:
                    urls.add(nu)
                pid = extract_flickr_photo_id(u)
                if pid:
                    flickr_photo_ids.add(pid)
                own = extract_flickr_owner(u)
                if own:
                    flickr_owners.add(own)
            auth = norm_text(scene.get("author"))
            if auth:
                authors.add(auth)

        rgbd_scenes = data.get("rgbd_scenes") or []
        rgbd_sha256s: set[str] = set()
        for scene in rgbd_scenes:
            val = (scene.get("image_sha256") or "").strip().lower()
            if SHA256_RE.fullmatch(val):
                rgbd_sha256s.add(val)

        all_shas = sha256s | rgbd_sha256s
        return cls(
            manifest_sha256=manifest_sha,
            split_lock_sha256=split_lock,
            human_scene_count=len(human_scenes),
            rgbd_scene_count=len(rgbd_scenes),
            image_ids=frozenset(image_ids),
            sha256s=frozenset(sha256s),
            rgbd_sha256s=frozenset(rgbd_sha256s),
            flickr_photo_ids=frozenset(flickr_photo_ids),
            flickr_owners=frozenset(flickr_owners),
            authors=frozenset(authors),
            urls=frozenset(urls),
            _sha_prefixes_32=frozenset(s[:32] for s in all_shas),
        )

    def check_record(
        self,
        *,
        image_id: str,
        sha256_hex: Optional[str] = None,
        flickr_photo_id: Optional[str] = None,
        flickr_owner: Optional[str] = None,
        author: Optional[str] = None,
        source_url: Optional[str] = None,
        landing_url: Optional[str] = None,
        author_profile_url: Optional[str] = None,
        allow_sha_prefix: bool = False,
    ) -> Optional[str]:
        """Return a collision reason string, or None if strictly disjoint."""
        if not image_id or not image_id.strip():
            return "missing_image_id"
        if expand_image_ids(image_id) & self.image_ids:
            return "image_id"

        if sha256_hex is not None and sha256_hex != "":
            sh = sha256_hex.strip().lower()
            if allow_sha_prefix:
                if not SHA256_PREFIX_RE.fullmatch(sh):
                    return "invalid_sha256"
                if sh[:32] in self._sha_prefixes_32:
                    if any(b.startswith(sh) for b in self.sha256s):
                        return "sha256_human"
                    if any(b.startswith(sh) for b in self.rgbd_sha256s):
                        return "sha256_rgbd"
            else:
                if not SHA256_RE.fullmatch(sh):
                    return "invalid_sha256"
                if sh in self.sha256s:
                    return "sha256_human"
                if sh in self.rgbd_sha256s:
                    return "sha256_rgbd"

        pids: set[str] = set()
        if flickr_photo_id:
            pids.add(flickr_photo_id.strip())
        for u in (source_url, landing_url):
            p = extract_flickr_photo_id(u)
            if p:
                pids.add(p)
        if pids & self.flickr_photo_ids:
            return "flickr_photo_id"

        owners: set[str] = set()
        if flickr_owner:
            owners.add(flickr_owner.strip().lower())
        for u in (source_url, landing_url, author_profile_url):
            o = extract_flickr_owner(u)
            if o:
                owners.add(o)
        if owners & self.flickr_owners:
            return "flickr_owner"

        na = norm_text(author)
        if na and na in self.authors:
            return "author"

        for u in (source_url, landing_url):
            nu = norm_url(u)
            if nu and nu in self.urls:
                return "url"

        return None

    def summary(self) -> dict:
        return {
            "manifest_sha256": self.manifest_sha256,
            "split_lock_sha256": self.split_lock_sha256,
            "human_scene_count": self.human_scene_count,
            "rgbd_scene_count": self.rgbd_scene_count,
            "blocked_image_id_tokens": len(self.image_ids),
            "blocked_human_sha256s": len(self.sha256s),
            "blocked_rgbd_sha256s": len(self.rgbd_sha256s),
            "blocked_flickr_photo_ids": len(self.flickr_photo_ids),
            "blocked_flickr_owners": len(self.flickr_owners),
            "blocked_authors": len(self.authors),
            "blocked_urls": len(self.urls),
        }


def verify_jsonl(bl: Blocklist, path: Path) -> dict:
    checked = 0
    seen_ids: set[tuple[str, str]] = set()
    by_dataset: dict[str, int] = {}
    by_license: dict[str, int] = {}
    with_owner = 0
    with_photo_id = 0
    with path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ds = str(rec["dataset"])
            iid = str(rec["image_id"])
            if (ds, iid) in seen_ids:
                raise SystemExit(f"FAIL: duplicate record {(ds, iid)} at {path}:{lineno}")
            seen_ids.add((ds, iid))
            sh = rec.get("raw_sha256", "")
            if not SHA256_RE.fullmatch(sh):
                raise SystemExit(f"FAIL: missing/invalid raw_sha256 at {path}:{lineno}")
            reason = bl.check_record(
                image_id=iid,
                sha256_hex=sh,
                flickr_photo_id=rec.get("flickr_photo_id"),
                flickr_owner=rec.get("flickr_owner"),
                author=rec.get("author"),
                source_url=rec.get("source_url"),
                landing_url=rec.get("landing_url"),
                author_profile_url=rec.get("author_profile_url"),
                allow_sha_prefix=False,
            )
            if reason is not None:
                raise SystemExit(
                    f"FAIL: leakage ({reason}) for {ds}:{iid} at {path}:{lineno}"
                )
            checked += 1
            by_dataset[ds] = by_dataset.get(ds, 0) + 1
            lic = str(rec.get("license", "unknown"))
            by_license[lic] = by_license.get(lic, 0) + 1
            if rec.get("flickr_owner"):
                with_owner += 1
            if rec.get("flickr_photo_id"):
                with_photo_id += 1
    if checked == 0:
        raise SystemExit(f"FAIL: empty training index {path}")
    return {
        "checked_records": checked,
        "overlaps": 0,
        "sha256_mode": "full_256bit",
        "records_with_flickr_photo_id": with_photo_id,
        "records_with_flickr_owner": with_owner,
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_license": dict(sorted(by_license.items())),
        "index_sha256": sha256_file(path),
    }


def verify_tsv_shards(bl: Blocklist, paths: Iterable[Path]) -> dict:
    shard_list = sorted(paths)
    if not shard_list:
        raise SystemExit("FAIL: no TSV index shards supplied")
    checked = 0
    seen_ids: set[tuple[str, str]] = set()
    by_dataset: dict[str, int] = {}
    by_license: dict[str, int] = {}
    with_owner = 0
    with_photo_id = 0
    full_sha = True
    digest = hashlib.sha256()
    for path in shard_list:
        digest.update(path.read_bytes())
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
            for lineno, row in enumerate(reader, 2):
                ds = row["dataset"].strip()
                iid = row["image_id"].strip()
                if (ds, iid) in seen_ids:
                    raise SystemExit(
                        f"FAIL: duplicate record {(ds, iid)} at {path}:{lineno}"
                    )
                seen_ids.add((ds, iid))
                sh = row["raw_sha256"].strip().lower()
                if len(sh) != 64:
                    full_sha = False
                if not SHA256_PREFIX_RE.fullmatch(sh):
                    raise SystemExit(
                        f"FAIL: invalid raw_sha256 at {path}:{lineno}: {sh!r}"
                    )
                pid = row.get("flickr_photo_id", "").strip() or None
                own = row.get("flickr_owner", "").strip() or None
                auth = row.get("author", "").strip() or None
                reason = bl.check_record(
                    image_id=iid,
                    sha256_hex=sh,
                    flickr_photo_id=pid,
                    flickr_owner=own,
                    author=auth,
                    allow_sha_prefix=True,
                )
                if reason is not None:
                    raise SystemExit(
                        f"FAIL: leakage ({reason}) for {ds}:{iid} at {path}:{lineno}"
                    )
                checked += 1
                by_dataset[ds] = by_dataset.get(ds, 0) + 1
                lic = row.get("license", "unknown").strip()
                by_license[lic] = by_license.get(lic, 0) + 1
                if own:
                    with_owner += 1
                if pid:
                    with_photo_id += 1
    if checked == 0:
        raise SystemExit("FAIL: zero records across TSV shards")
    return {
        "checked_records": checked,
        "shard_count": len(shard_list),
        "overlaps": 0,
        "sha256_mode": "full_256bit" if full_sha else "prefix_ge_128bit",
        "records_with_flickr_photo_id": with_photo_id,
        "records_with_flickr_owner": with_owner,
        "by_dataset": dict(sorted(by_dataset.items())),
        "by_license": dict(sorted(by_license.items())),
        "shards_concat_sha256": digest.hexdigest(),
    }


def run_self_test(bl: Blocklist, manifest_path: Path) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenes = data["human_scenes"]
    # Verify every single one of the 80 scenes is blocked on ID and both hashes.
    for s in scenes:
        assert bl.check_record(image_id=s["id"]) == "image_id", s["id"]
        assert (
            bl.check_record(image_id="999999999999", sha256_hex=s["image_sha256"])
            == "sha256_human"
        )
        assert (
            bl.check_record(image_id="999999999999", sha256_hex=s["upstream_sha256"])
            == "sha256_human"
        )
        assert (
            bl.check_record(
                image_id="999999999999",
                sha256_hex=s["upstream_sha256"][:32],
                allow_sha_prefix=True,
            )
            == "sha256_human"
        )
        pid = extract_flickr_photo_id(s.get("landing_url"))
        if pid:
            assert (
                bl.check_record(image_id="999999999999", flickr_photo_id=pid)
                == "flickr_photo_id"
            )
        own = extract_flickr_owner(s.get("landing_url"))
        if own:
            assert (
                bl.check_record(image_id="999999999999", flickr_owner=own.upper())
                == "flickr_owner"
            )
        if s.get("author"):
            assert (
                bl.check_record(image_id="999999999999", author=s["author"])
                == "author"
            )
    # Check unpadded COCO integer ID collision.
    coco_s = next(s for s in scenes if s["dataset"] == "coco_val2017")
    unpadded = str(int(coco_s["id"].split("_", 1)[1]))
    assert bl.check_record(image_id=unpadded) == "image_id"
    # Check clean synthetic record passes and malformed hash fails closed.
    assert (
        bl.check_record(
            image_id="999999999999",
            sha256_hex="0" * 64,
            flickr_photo_id="000000000001",
            flickr_owner="nonexistent_owner_xyz",
        )
        is None
    )
    assert bl.check_record(image_id="999999999999", sha256_hex="deadbeef") == "invalid_sha256"
    assert bl.check_record(image_id="") == "missing_image_id"
    print(
        f"LEAKAGE SELF-TEST OK: 80/80 scenes fail-closed on id/png_sha/raw_sha/"
        f"flickr_photo ({len(bl.flickr_photo_ids)})/flickr_owner ({len(bl.flickr_owners)})/"
        f"author ({len(bl.authors)})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-manifest", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path)
    ap.add_argument("--train-tsv-dir", type=Path)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()

    bl = Blocklist.from_manifest(args.bench_manifest)
    if args.self_test:
        run_self_test(bl, args.bench_manifest)

    result: dict = {"blocklist": bl.summary()}
    if args.train_jsonl is not None:
        result["jsonl_check"] = verify_jsonl(bl, args.train_jsonl)
        print(
            f"LEAKAGE JSONL OK: {result['jsonl_check']['checked_records']} records, "
            f"0 overlaps (full 256-bit SHA-256)"
        )
    if args.train_tsv_dir is not None:
        shards = sorted(args.train_tsv_dir.glob("train_ids_*.tsv"))
        result["tsv_check"] = verify_tsv_shards(bl, shards)
        print(
            f"LEAKAGE TSV OK: {result['tsv_check']['checked_records']} records "
            f"across {len(shards)} shards, 0 overlaps "
            f"({result['tsv_check']['sha256_mode']})"
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if not (args.self_test or args.train_jsonl or args.train_tsv_dir):
        print(json.dumps(result, indent=2))
        sys.exit(0)


if __name__ == "__main__":
    main()
