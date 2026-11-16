"""Collect a model's metadata bundle (file list, configs, checkpoint headers) from a local dir or the HF Hub.

Stdlib only: this file and ``formats.py`` are also shipped verbatim to a remote host over SSH (``remote.py``), so no
package imports beyond the guarded one below. Tensor data is never read.
"""
from __future__ import annotations

import json
import os
import re
import urllib.parse
import urllib.request

try:  # package import; when shipped over SSH the names are already defined above this file
    from .formats import read_gguf_header, read_safetensors_header
except ImportError:  # pragma: no cover
    pass

TEXT_MAX = 2 * 1024 * 1024
CARD_MAX = 256 * 1024
TEXT_SKIP = {"tokenizer.json", "vocab.json", "merges.txt", "tokenizer.model", "spm.model"}
TEXT_EXT = (".json", ".yaml", ".yml")
PICKLE_EXT = (".bin", ".pt", ".pth", ".ckpt", ".nemo", ".pkl")


def resolve_hf_cache_dir(path):
    """models--org--name/ -> (snapshot dir, repo id, revision). Plain dirs pass through."""
    path = os.path.abspath(os.path.expanduser(path))
    snap_root = os.path.join(path, "snapshots")
    m = re.match(r"(models|datasets)--(.+)$", os.path.basename(path.rstrip("/")))
    if os.path.isdir(snap_root):
        rev = None
        ref = os.path.join(path, "refs", "main")
        if os.path.isfile(ref):
            rev = open(ref).read().strip()
        snaps = sorted(os.listdir(snap_root))
        if rev not in snaps:
            rev = snaps[-1] if snaps else None
        repo = m.group(2).replace("--", "/") if m else None
        return os.path.join(snap_root, rev), repo, rev
    parts = path.split(os.sep)
    if len(parts) >= 3 and parts[-2] == "snapshots":
        m2 = re.match(r"(models|datasets)--(.+)$", parts[-3])
        return path, (m2.group(2).replace("--", "/") if m2 else None), parts[-1]
    return path, None, None


class LocalFS:
    kind = "local"

    def __init__(self, path):
        self.root, self.repo, self.revision = resolve_hf_cache_dir(path)

    def files(self):
        out = []
        for dp, dns, fns in os.walk(self.root, followlinks=False):
            dns[:] = sorted(d for d in dns if not d.startswith("."))
            for fn in sorted(fns):
                full = os.path.join(dp, fn)
                try:
                    size = os.stat(full).st_size  # follows HF cache symlinks to blobs
                except OSError:
                    continue
                out.append({"path": os.path.relpath(full, self.root), "size": size})
        return out

    def read_at(self, rel, offset, size):
        with open(os.path.join(self.root, rel), "rb") as f:
            f.seek(offset)
            return f.read(size)

    def read_text(self, rel, limit):
        return self.read_at(rel, 0, limit).decode("utf-8", "replace")

    def provenance(self):
        return {"kind": self.kind, "hf_repo": self.repo, "revision": self.revision}


class HubFS:
    """Hugging Face Hub over HTTPS. Uses HF_TOKEN from the environment if set; only ranges of headers are fetched."""
    kind = "hf"

    def __init__(self, spec, endpoint="https://huggingface.co"):
        repo, _, rev = spec.partition("@")
        self.repo, self.endpoint = repo, endpoint
        info = self._json(f"/api/models/{repo}/revision/{urllib.parse.quote(rev or 'main', safe='')}")
        self.revision = info["sha"]
        self.card = {k: info.get(k) for k in ("pipeline_tag", "library_name", "tags", "gated", "lastModified")}
        self._tree = self._json(f"/api/models/{repo}/tree/{self.revision}?recursive=1")

    def _req(self, url, headers=None):
        h = {"User-Agent": "mynah-inspect/0.1"}
        tok = os.environ.get("HF_TOKEN")
        if tok:
            h["Authorization"] = f"Bearer {tok}"
        h.update(headers or {})
        return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60)

    def _json(self, path):
        with self._req(self.endpoint + path) as r:
            return json.loads(r.read().decode())

    def files(self):
        out = []
        for e in self._tree:
            if e.get("type") != "file":
                continue
            item = {"path": e["path"], "size": e.get("size")}
            lfs = e.get("lfs") or {}
            if lfs.get("oid"):
                item["sha256"] = lfs["oid"]
            out.append(item)
        return sorted(out, key=lambda x: x["path"])

    def read_at(self, rel, offset, size):
        url = f"{self.endpoint}/{self.repo}/resolve/{self.revision}/{urllib.parse.quote(rel)}"
        with self._req(url, {"Range": f"bytes={offset}-{offset + size - 1}"}) as r:
            data = r.read(size + 1)
        if len(data) > size:
            raise IOError("server ignored the Range header; refusing to download the whole file")
        return data

    def read_text(self, rel, limit):
        return self.read_at(rel, 0, limit).decode("utf-8", "replace")

    def provenance(self):
        return {"kind": self.kind, "hf_repo": self.repo, "revision": self.revision, "hub": self.card}


SAMPLE_PER_DIR = 2
MANY_PER_DIR = 8
_SHARD_RX = re.compile(r"-\d{5}-of-\d{5}\.safetensors$")


def _sampled_out(files):
    """Directories with many unrelated .safetensors (voice presets, embeddings): keep SAMPLE_PER_DIR of them."""
    per_dir = {}
    for f in files:
        if f["path"].endswith(".safetensors") and not _SHARD_RX.search(f["path"]):
            per_dir.setdefault(os.path.dirname(f["path"]), []).append(f["path"])
    drop = {}
    for d, ps in per_dir.items():
        if len(ps) > MANY_PER_DIR:
            for p in sorted(ps)[SAMPLE_PER_DIR:]:
                drop[p] = d
    return drop


def collect(fs):
    files = fs.files()
    by_path = {f["path"]: f for f in files}
    texts, checkpoints, skipped = {}, [], []
    drop = _sampled_out(files)
    dropped = {}
    for p, d in drop.items():
        dropped[d] = dropped.get(d, 0) + 1
    for d, n in sorted(dropped.items()):
        skipped.append({"file": (d or ".") + "/*.safetensors",
                        "reason": f"{n} more similar files in this directory not parsed (sampled {SAMPLE_PER_DIR})"})
    for f in files:
        p, base = f["path"], os.path.basename(f["path"])
        size = f["size"] or 0
        if p in drop:
            continue
        if p.endswith(".safetensors"):
            try:
                tensors, meta, hsha = read_safetensors_header(lambda o, n: fs.read_at(p, o, n))
                checkpoints.append({"file": p, "format": "safetensors", "size": size, "sha256": f.get("sha256"),
                                    "header_sha256": hsha, "metadata": meta, "tensors": tensors})
            except Exception as e:  # noqa: BLE001 - record and continue
                skipped.append({"file": p, "reason": f"safetensors header unreadable: {e}"})
        elif p.endswith(".gguf"):
            try:
                tensors, meta = read_gguf_header(lambda o, n: fs.read_at(p, o, n))
                checkpoints.append({"file": p, "format": "gguf", "size": size, "sha256": f.get("sha256"),
                                    "metadata": meta, "tensors": tensors})
            except Exception as e:  # noqa: BLE001
                skipped.append({"file": p, "reason": f"gguf header unreadable: {e}"})
        elif p.endswith(PICKLE_EXT):
            skipped.append({"file": p, "reason": "pickle/archive checkpoint: not parsed (would require loading)"})
        elif base in TEXT_SKIP:
            continue
        elif p.endswith(TEXT_EXT) and size <= TEXT_MAX:
            texts[p] = fs.read_text(p, TEXT_MAX)
        elif base.lower() == "readme.md":
            texts[p] = fs.read_text(p, CARD_MAX)
        elif p.endswith(".py") and size <= TEXT_MAX:
            texts[p] = None  # remote code: listed, never imported or executed
    for p, body in texts.items():  # sharded checkpoints whose shards are absent (partial local download)
        if p.endswith(".safetensors.index.json") and body:
            try:
                shards = sorted(set(json.loads(body).get("weight_map", {}).values()))
            except ValueError:
                continue
            base = os.path.dirname(p)
            missing = [s for s in shards if os.path.join(base, s) not in by_path]
            if missing:
                skipped.append({"file": p, "reason": f"{len(missing)} of {len(shards)} shards listed in the index "
                                                     f"are not present: tensors for them are not in this report"})
    return {"source": fs.provenance(), "files": files, "texts": texts, "checkpoints": checkpoints,
            "skipped": skipped, "_n_files": len(by_path)}
