"""Build a single self-contained HTML file: no Python, no server, no network.

Embeds an int8-quantized subset of the embedding space plus a JS port of the
scoring logic. Vocabulary = the top N most frequent alphabetic words, unioned
with the "food region" of the space (nearest neighbors of the anchors and the
food lexicon), so rare-but-delicious words survive the cut.

Run: python3 scripts/build_standalone.py [--base 60000] [--neighbors 150]
"""

import argparse
import base64
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import judge as J
from vectors import DEFAULT_MODEL, load_cached

WORD_RE = re.compile(r"^[a-z][a-z'-]{1,19}$")
OUT = ROOT / "dist" / "soup-sandwich-salad.html"


def select_vocab(store, base, neighbors):
    words = sorted(store.vocab, key=lambda w: store.vocab[w])
    M = store.matrix

    seeds = [w for w in list(J.ANCHORS) + J.LEXICON if w in store.vocab]
    S = np.stack([M[store.vocab[w]] for w in seeds])
    keep = set()
    for row in S @ M.T:
        keep.update(np.argpartition(-row, neighbors)[:neighbors].tolist())
    keep = {i for i in keep if WORD_RE.match(words[i])}
    keep.update(i for i in range(base) if WORD_RE.match(words[i]))
    # Anchors and lexicon are load-bearing; never let the filter drop them.
    for w in seeds:
        keep.add(store.vocab[w])
    return sorted(keep), words


def quantize(V):
    """int8 per-row. Scales are intentionally not stored: cosine similarity is
    invariant to per-vector scale, and the JS renormalizes each row on read."""
    scale = np.abs(V).max(axis=1, keepdims=True)
    scale[scale == 0] = 1e-8
    return np.clip(np.rint(V / scale * 127.0), -127, 127).astype(np.int8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=int, default=32000)
    ap.add_argument("--neighbors", type=int, default=200)
    args = ap.parse_args()

    store = load_cached(DEFAULT_MODEL)
    if store is None:
        raise SystemExit("No model cache. Run the app once first.")
    court = J.Judge(store)

    idx, all_words = select_vocab(store, args.base, args.neighbors)
    vocab_words = [all_words[i] for i in idx]
    Q = quantize(store.matrix[idx])
    print(f"vocab: {len(vocab_words)} words, matrix {Q.shape}")

    data_b64 = base64.b64encode(Q.tobytes()).decode("ascii")
    config = {
        "anchors": list(J.ANCHORS),
        "dim": int(store.dim),
        "modelName": store.model_name,
        "anchorBias": [float(x) for x in court.anchor_bias],
        "temperature": J.TEMPERATURE,
        "tierDecisive": J.TIER_DECISIVE,
        "tierClear": J.TIER_CLEAR,
        "balancedEps": J.BALANCED_EPS,
        "jurisdictionMin": J.JURISDICTION_MIN,
        "foodDistant": J.FOOD_DISTANT,
        "maxChars": J.MAX_CHARS,
        "maxTokens": J.MAX_TOKENS,
        "stopwords": sorted(J.STOPWORDS),
        "lexicon": court.lexicon_words,
        "tierLabels": J.TIER_LABELS,
        "partialNote": J.PARTIAL_NOTE,
        "distantNote": J.DISTANT_NOTE,
        "quips": {f"{k[0]}|{k[1]}": v for k, v in J.QUIPS.items()},
    }

    html = (ROOT / "templates" / "index.html").read_text()
    css = (ROOT / "static" / "style.css").read_text()
    engine = (ROOT / "standalone" / "engine.js").read_text()
    ui = (ROOT / "standalone" / "ui.js").read_text()

    html = html.replace('<link rel="stylesheet" href="/static/style.css">',
                        "<style>\n" + css + "\n</style>")
    html = html.replace('<p id="loading-line">Formalizing lunch…</p>',
                        '<p id="loading-line">Admitting the corpus to the record…</p>')
    payload = (
        "<script>\n"
        f"const CONFIG = {json.dumps(config)};\n"
        f'const VOCAB_TEXT = "{chr(92)}n".join([]);\n'  # placeholder, replaced below
        "</script>\n"
    )
    # Vocabulary as one newline-joined string keeps the payload compact.
    vocab_js = json.dumps("\n".join(vocab_words))
    payload = (
        "<script>\n"
        f"const CONFIG = {json.dumps(config)};\n"
        f"const VOCAB_TEXT = {vocab_js};\n"
        f'const VECTOR_DATA = "{data_b64}";\n'
        "</script>\n"
        "<script>\n" + engine + "\n</script>\n"
        "<script>\n" + ui + "\n</script>\n"
    )
    html = html.replace('<script src="/static/app.js"></script>', payload)

    assert "/static/" not in html, "unresolved local asset reference"
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    mb = OUT.stat().st_size / 1e6
    print(f"wrote {OUT} ({mb:.1f}MB)")

    # Artifact variant: the publish wrapper supplies doctype/head/body, so emit
    # bare page content with <title> first and fonts + style inline.
    fonts = "\n".join(re.findall(r'<link rel="preconnect"[^>]*>|<link href="https://fonts[^>]*>', html))
    style = html[html.index("<style>"):html.index("</style>") + len("</style>")]
    body = html[html.index('<body data-theme="none">') + len('<body data-theme="none">'):html.index("</body>")]
    artifact = ("<title>Soup, Sandwich, or Salad?</title>\n" + fonts + "\n" + style + body)
    art_path = OUT.parent / "artifact.html"
    art_path.write_text(artifact, encoding="utf-8")
    print(f"wrote {art_path} ({art_path.stat().st_size / 1e6:.1f}MB)")

    # Fidelity check against the Python implementation.
    kept = set(vocab_words)
    probes = [w for w in ["cheesecake", "ramen", "taco", "cereal", "hotdog", "sushi",
                          "coleslaw", "gravy", "democracy", "photosynthesis", "tiramisu",
                          "kimchi", "pizza", "oatmeal", "lasagna", "burrito"] if w in kept]
    print("\npython reference verdicts (compare against browser check):")
    for w in probes:
        r = court.judge(w)
        s = {x["category"]: round(x["share"] * 100) for x in r["scores"]}
        print(f"  {w:16s} {r['verdict']['winner']:9s} {r['verdict']['tier']:12s} "
              f"thm {r['verdict']['theorem']:8s} "
              f"{s['soup']:3d}/{s['salad']:3d}/{s['sandwich']:3d}")
    (ROOT / "dist" / "reference_verdicts.json").write_text(json.dumps(
        {w: {"winner": court.judge(w)["verdict"]["winner"],
             "tier": court.judge(w)["verdict"]["tier"],
             "theorem": court.judge(w)["verdict"]["theorem"],
             "shares": [round(x["share"], 4) for x in court.judge(w)["scores"]]}
         for w in probes}, indent=2))


if __name__ == "__main__":
    main()
