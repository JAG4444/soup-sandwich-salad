"""Vector store: gensim used once at cache build, numpy-only at runtime.

Cache layout (model_cache/<model>/): vectors.npy (unit float32),
vocab.txt (one word per row, row order), cache_meta.json (versions).
Built atomically: written to a .tmp dir then os.replace'd into place.
"""

import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_ROOT = PROJECT_ROOT / "model_cache"
DEFAULT_MODEL = "glove-wiki-gigaword-100"


class VectorStore:
    def __init__(self, vocab, matrix, model_name):
        self.vocab = vocab
        self.matrix = matrix
        self.model_name = model_name
        self.dim = int(matrix.shape[1])


def cache_dir(model_name):
    return CACHE_ROOT / model_name


def load_cached(model_name):
    d = cache_dir(model_name)
    try:
        meta = json.loads((d / "cache_meta.json").read_text())
        if meta.get("model") != model_name:
            return None
        matrix = np.load(d / "vectors.npy")
        words = (d / "vocab.txt").read_text(encoding="utf-8").splitlines()
        if len(words) != matrix.shape[0]:
            return None
        vocab = {w: i for i, w in enumerate(words)}
        return VectorStore(vocab, matrix, model_name)
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def build_cache(model_name, status):
    """Download + parse with gensim, write numpy cache. status is a dict
    mutated in place: state, progress, detail."""
    os.environ.setdefault("GENSIM_DATA_DIR", str(CACHE_ROOT / "download"))
    import gensim.downloader as api

    info = api.info(model_name)
    expected = int(info.get("file_size") or 0)

    status.update(state="downloading", progress=0.0, detail=None)
    stop_poll = threading.Event()

    def poll_download():
        target = Path(os.environ["GENSIM_DATA_DIR"]) / model_name
        while not stop_poll.wait(0.5):
            try:
                have = sum(f.stat().st_size for f in target.glob("*") if f.is_file())
                if expected:
                    status["progress"] = min(have / expected, 1.0)
            except OSError:
                pass

    poller = threading.Thread(target=poll_download, daemon=True)
    poller.start()
    try:
        path = api.load(model_name, return_path=True)
    finally:
        stop_poll.set()

    status.update(state="parsing", progress=None)
    from gensim.models import KeyedVectors
    kv = KeyedVectors.load_word2vec_format(path, binary=False)

    status.update(state="caching")
    norms = np.linalg.norm(kv.vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    matrix = (kv.vectors / norms).astype(np.float32)
    words = kv.index_to_key

    final = cache_dir(model_name)
    tmp = final.with_suffix(".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    np.save(tmp / "vectors.npy", matrix)
    (tmp / "vocab.txt").write_text("\n".join(words), encoding="utf-8")
    import gensim
    (tmp / "cache_meta.json").write_text(json.dumps({
        "model": model_name,
        "dim": int(matrix.shape[1]),
        "count": int(matrix.shape[0]),
        "gensim": gensim.__version__,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))
    if final.exists():
        shutil.rmtree(final)
    os.replace(tmp, final)

    vocab = {w: i for i, w in enumerate(words)}
    return VectorStore(vocab, matrix, model_name)


class ModelManager:
    """Loads the store on a daemon thread; publishes it once, fully built."""

    def __init__(self, model_name=DEFAULT_MODEL):
        self.model_name = model_name
        self.status = {"state": "starting", "progress": None,
                       "model": model_name, "detail": None}
        self._store = None
        self.ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        try:
            store = load_cached(self.model_name)
            if store is None:
                store = build_cache(self.model_name, self.status)
            self._store = store
            self.status.update(state="ready", progress=None, detail=None)
            self.ready.set()
        except Exception as exc:
            hint = ""
            if "checksum" in str(exc).lower() or "download" in str(exc).lower():
                hint = " Try deleting model_cache/download and rerunning."
            self.status.update(state="error", progress=None,
                               detail=f"{type(exc).__name__}: {exc}.{hint}")

    def store(self):
        return self._store if self.ready.is_set() else None
