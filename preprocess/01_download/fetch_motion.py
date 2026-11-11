"""Pull only the small motion files out of the remote DexH2R per-subject zips via HTTP range requests.

The zips are 50-80 GB each (mostly camera images); the files we need are ~40 KB per sequence. zipfile
only needs a seekable file object, so we give it one backed by Range requests to Google Drive.
Stdlib only.

usage: python -I fetch_motion.py <subject_ids.txt (subj:drive_id per line)> <out_root> [subj ...]
"""
import io
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

KEEP = ("qpos.pt", "left_mano.pt", "right_mano.pt", "obj_pose.pt", "motion_info.yaml", "forearm_pos.pt")
KEEP_DIRS = ("/calibration/",)  # tiny json extrinsics, kept for completeness
URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"


class QuotaError(RuntimeError):
    pass


class HTTPRangeRaw(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos, self.n_req, self.n_bytes = url, 0, 0, 0
        self.size = int(self._get(0, 0)[1].split("/")[-1])

    def _get(self, start, end):
        for attempt in range(8):
            req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "dexh2r-fetch"})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206 or "text/html" in r.headers.get("Content-Type", ""):
                        raise QuotaError(f"status {r.status} type {r.headers.get('Content-Type')}: {r.read(300)!r}")
                    data = r.read()
                    self.n_req += 1
                    self.n_bytes += len(data)
                    return data, r.headers["Content-Range"]
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if isinstance(e, urllib.error.HTTPError) and e.code in (403, 404):
                    raise QuotaError(f"HTTP {e.code}: {e.read(300)!r}")
                wait = 2 ** attempt
                print(f"  retry {attempt} after {e!r}; sleeping {wait}s", flush=True)
                time.sleep(wait)
        raise RuntimeError("too many retries")

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = self._get(self.pos, self.pos + n - 1)[0]
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def wanted(name):
    return name.endswith(KEEP) or any(d in name for d in KEEP_DIRS) and not name.endswith("/")


def fetch(subj, drive_id, out_root):
    done = out_root / f".done_{subj}"
    if done.exists():
        print(f"subject {subj}: already done")
        return
    raw = HTTPRangeRaw(URL.format(drive_id))
    f = io.BufferedReader(raw, buffer_size=1 << 20)
    t0 = time.time()
    zf = zipfile.ZipFile(f)
    infos = zf.infolist()
    sel = [i for i in infos if wanted(i.filename)]
    print(f"subject {subj}: zip {raw.size / 1e9:.1f} GB, {len(infos)} entries, {len(sel)} wanted; "
          f"index read in {time.time() - t0:.0f}s ({raw.n_bytes / 1e6:.1f} MB)", flush=True)
    for i in sel:
        # strip the authors' absolute prefix: .../DexH2R_dataset/<subj>/<obj>/<seq>/...
        rel = i.filename.split("DexH2R_dataset/", 1)[-1]
        dst = out_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(i) as src, open(dst, "wb") as out:
            shutil.copyfileobj(src, out)
    n_seq = len({str(Path(i.filename).parent) for i in sel if i.filename.endswith("qpos.pt")})
    print(f"subject {subj}: {n_seq} sequences, {raw.n_req} requests, {raw.n_bytes / 1e6:.1f} MB transferred, "
          f"{time.time() - t0:.0f}s", flush=True)
    done.touch()


def main():
    ids = dict(l.strip().split(":") for l in open(sys.argv[1]) if l.strip())
    out_root = Path(sys.argv[2])
    subs = sys.argv[3:] or sorted(ids, key=int)
    for s in subs:
        try:
            fetch(s, ids[s], out_root)
        except QuotaError as e:
            print(f"subject {s}: QUOTA/ACCESS ERROR {e}", flush=True)
        except Exception as e:  # keep going with other subjects
            print(f"subject {s}: FAILED {e!r}", flush=True)


if __name__ == "__main__":
    main()
