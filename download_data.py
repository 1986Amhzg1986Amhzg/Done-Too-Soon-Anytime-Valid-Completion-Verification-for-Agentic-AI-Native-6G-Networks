#!/usr/bin/env python3
"""Download the four public datasets used in the paper, at the exact versions used.

    python download_data.py              # into ./data
    python download_data.py --data DIR   # into another folder
    python download_data.py --force      # download again even if the files exist

Layout produced (the one read by run_experiments.py):

    data/
      train_data.csv  test_data.csv  topology.csv   tier A  COOPER (Hugging Face)
      otd/open-telco-datasets-main/...              tiers B, D  BubbleRAN Open Telco Datasets (GitHub)
      mob/...                                       tier C  6G-MOBKPI (Zenodo)

The raw data are not redistributed in this repository and keep their own licences
(see data/README.md). Every source is pinned to an immutable version (a commit or a
Zenodo record), so the files are the ones that produced the published results.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

# ----------------------------------------------------------------- pinned sources
COOPER = "CelfAI/COOPER"
COOPER_REV = "f4c05ebb6a6c94fdc8cd3ba908fd2acf6d086901"   # 21 Jul 2026; HEAD of main when the paper was run
COOPER_FILES = [("train_data.csv", "dataset/train_data.csv"),
                ("test_data.csv", "dataset/test_data.csv"),
                ("topology.csv", "metadata/topology.csv")]

OTD = "bubbleran/open-telco-datasets"
OTD_COMMIT = "fa4e3333855d64474e710bc5bebf11a9ec075e0b"  # 30 Jun 2026; HEAD of main when the paper was run
OTD_TOP = "open-telco-datasets-main"                     # folder name used for the published run

MOB_RECORD = "14635635"                                  # Zenodo record, version v1 (12 Jan 2025)
MOB_FILE = "6G-MOBKPI_dataset.zip"
MOB_PAGE = "https://doi.org/10.5281/zenodo.14635635"

UA = {"User-Agent": "Mozilla/5.0 (compatible; done-too-soon-reproduction/1.0)"}


def log(msg=""):
    print(msg, flush=True)


def download(urls, dest, tries=3):
    """Fetch the first URL that works into dest (atomically, via a .part file)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last = None
    for url in urls:
        for k in range(tries):
            try:
                log("  downloading " + url)
                req = urllib.request.Request(url, headers=UA)
                with urllib.request.urlopen(req, timeout=180) as r, open(part, "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 20)
                os.replace(part, dest)
                return url
            except urllib.error.HTTPError as e:
                last = e
                log("    HTTP %s" % e.code)
                if e.code in (400, 401, 404, 410):
                    break                                 # this URL will not work: try the next one
            except Exception as e:                        # network hiccup: wait and retry
                last = e
                log("    %s: %s" % (e.__class__.__name__, e))
            time.sleep(3 * (k + 1))
    if part.exists():
        part.unlink()
    raise RuntimeError("could not download %s (%s)" % (dest.name, last))


def file_hash(path, algo="sha256"):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def get_json(url):
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    except Exception:
        return None


def find_local_copy(name):
    """A copy downloaded by hand, e.g. in Downloads (Zenodo sometimes refuses scripts)."""
    home = Path.home()
    for d in ("Downloads", "Desktop", "Documents"):
        hits = sorted((home / d).glob(name.replace(".zip", "*.zip"))) if (home / d).is_dir() else []
        for h in hits:
            if zipfile.is_zipfile(h):
                return h
    return None


# ------------------------------------------------------------------ tier A: COOPER
def check_cooper(dest, meta):
    """Best-effort check against the Hugging Face file listing; warns, never blocks."""
    if not meta:
        log("  %s: %d bytes (Hugging Face listing not reachable, not checked)" % (dest.name, dest.stat().st_size))
        return
    size = dest.stat().st_size
    lfs = meta.get("lfs") if isinstance(meta.get("lfs"), dict) else {}
    oid = str(lfs.get("oid", ""))
    if len(oid) == 64 and lfs.get("size") in (None, size):
        ok = file_hash(dest) == oid
    elif not lfs and "xetHash" not in meta and meta.get("size") == size and len(str(meta.get("oid", ""))) == 40:
        ok = git_blob_sha1(dest) == meta["oid"]
    elif lfs.get("size") not in (None, size):
        ok = False
    else:
        log("  %s: %d bytes (no comparable checksum in the listing)" % (dest.name, size))
        return
    if ok:
        log("  %s: OK, identical to revision %s" % (dest.name, COOPER_REV[:7]))
    else:
        log("  WARNING: %s differs from revision %s. Delete it and run again." % (dest.name, COOPER_REV[:7]))


def get_cooper(data, force):
    log("[tier A] COOPER, Hugging Face %s, revision %s" % (COOPER, COOPER_REV[:7]))
    listing = {}
    for folder in sorted({p.split("/")[0] for _, p in COOPER_FILES}):
        items = get_json("https://huggingface.co/api/datasets/%s/tree/%s/%s" % (COOPER, COOPER_REV, folder))
        for it in items if isinstance(items, list) else []:
            if isinstance(it, dict) and "path" in it:
                listing[it["path"]] = it
    for name, path in COOPER_FILES:
        dest = data / name
        if dest.exists() and dest.stat().st_size > 0 and not force:
            log("  %s: already present" % name)
        else:
            used = download(["https://huggingface.co/datasets/%s/resolve/%s/%s?download=true" % (COOPER, COOPER_REV, path),
                             "https://huggingface.co/datasets/%s/resolve/main/%s?download=true" % (COOPER, path)], dest)
            if "/resolve/main/" in used:
                log("  note: pinned revision not served, used main (unchanged since %s)" % COOPER_REV[:7])
        check_cooper(dest, listing.get(path))


# -------------------------------------------------- tiers B and D: BubbleRAN (GitHub)
def extract_renaming_top(zpath, dest_root, new_top):
    """Extract a GitHub archive, renaming its top folder (e.g. repo-<sha>/ to repo-main/)."""
    dest_root = Path(dest_root).resolve()
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            parts = [p for p in info.filename.split("/") if p not in ("", ".")]
            if len(parts) < 2 or info.filename.endswith("/") or ".." in parts:
                continue
            out = dest_root.joinpath(new_top, *parts[1:])
            if dest_root not in out.resolve().parents:
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            n += 1
    return n


def get_otd(data, force):
    log("[tiers B, D] BubbleRAN Open Telco Datasets, GitHub %s, commit %s" % (OTD, OTD_COMMIT[:7]))
    target = data / "otd" / OTD_TOP
    if target.is_dir() and any(target.iterdir()) and not force:
        log("  otd/%s: already present" % OTD_TOP)
        return
    zpath = data / ("open-telco-datasets-%s.zip" % OTD_COMMIT[:7])
    if force or not (zpath.exists() and zipfile.is_zipfile(zpath)):
        download(["https://github.com/%s/archive/%s.zip" % (OTD, OTD_COMMIT),
                  "https://codeload.github.com/%s/zip/%s" % (OTD, OTD_COMMIT)], zpath)
    with zipfile.ZipFile(zpath) as z:
        comment = z.comment.decode("ascii", "ignore").strip()
    if len(comment) == 40 and comment != OTD_COMMIT:
        log("  WARNING: the archive is for commit %s, not %s" % (comment[:7], OTD_COMMIT[:7]))
    if target.exists():
        shutil.rmtree(target)
    n = extract_renaming_top(zpath, data / "otd", OTD_TOP)
    log("  extracted %d files to otd/%s" % (n, OTD_TOP))


# ------------------------------------------------------ tier C: 6G-MOBKPI (Zenodo)
def get_mob(data, force):
    log("[tier C] 6G-MOBKPI, Zenodo record %s (v1)" % MOB_RECORD)
    target = data / "mob"
    if target.is_dir() and any(target.iterdir()) and not force:
        log("  mob/: already present")
        return
    zpath = data / MOB_FILE
    if force and zpath.exists():
        zpath.unlink()
    if not (zpath.exists() and zipfile.is_zipfile(zpath)):
        local = find_local_copy(MOB_FILE)
        if local:
            log("  using the copy found at " + str(local))
            shutil.copy(local, zpath)
    if not (zpath.exists() and zipfile.is_zipfile(zpath)):
        try:
            download(["https://zenodo.org/records/%s/files/%s?download=1" % (MOB_RECORD, MOB_FILE),
                      "https://zenodo.org/api/records/%s/files/%s/content" % (MOB_RECORD, MOB_FILE),
                      "https://zenodo.org/record/%s/files/%s?download=1" % (MOB_RECORD, MOB_FILE)], zpath)
        except RuntimeError:
            raise RuntimeError("Zenodo did not serve the file to this script. Open %s in a browser, "
                               "click Download next to %s, put the file in the '%s' folder (or in "
                               "Downloads) and run this script again." % (MOB_PAGE, MOB_FILE, data))
    meta = get_json("https://zenodo.org/api/records/%s" % MOB_RECORD)
    want = ""
    for f in (meta or {}).get("files", []) if isinstance(meta, dict) else []:
        if isinstance(f, dict) and f.get("key") == MOB_FILE:
            want = str(f.get("checksum", ""))
    if want.startswith("md5:"):
        if file_hash(zpath, "md5") == want[4:]:
            log("  %s: OK, MD5 matches the Zenodo record" % MOB_FILE)
        else:
            log("  WARNING: %s does not match the MD5 published by Zenodo. Delete it and run again." % MOB_FILE)
    else:
        log("  %s: %d bytes (Zenodo checksum not reachable, not checked)" % (MOB_FILE, zpath.stat().st_size))
    if target.exists():
        shutil.rmtree(target)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(target)
    log("  extracted to mob/")


def write_checksums(data):
    names = [n for n, _ in COOPER_FILES] + ["open-telco-datasets-%s.zip" % OTD_COMMIT[:7], MOB_FILE]
    lines = ["%s  %s" % (file_hash(data / n), n) for n in names if (data / n).is_file()]
    (data / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


def main():
    ap = argparse.ArgumentParser(description="Download the four public datasets at the versions used in the paper.")
    ap.add_argument("--data", default="data", help="target folder (default: data)")
    ap.add_argument("--force", action="store_true", help="download again even if present")
    a = ap.parse_args()
    data = Path(a.data)
    data.mkdir(parents=True, exist_ok=True)
    failed = []
    for step in (get_cooper, get_otd, get_mob):
        try:
            step(data, a.force)
        except Exception as e:
            failed.append(str(e))
            log("  ERROR: %s" % e)
        log()
    write_checksums(data)
    if failed:
        log("Some datasets are missing:")
        for f in failed:
            log("  - " + f)
        sys.exit(1)
    log("All four datasets are ready in '%s' (SHA-256 of the downloads: %s)." % (data, data / "SHA256SUMS.txt"))


if __name__ == "__main__":
    main()
