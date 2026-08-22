# Soup, Sandwich, or Salad?

The Institute for Culinary Topology accepts any term and classifies it, with
total mathematical finality, as a soup, a salad, or a sandwich. Cheesecake is,
to first order, a sandwich (Thm. 4.4.14). Ramen is a soup, beyond dispute.
Photosynthesis lies outside the domain.

A local web app: Flask backend, GloVe word embeddings, zero build steps.

## Run

```bash
python3 app.py
```

Opens http://127.0.0.1:5317 in your browser. The first run downloads the
embedding corpus (128MB, one time) and builds a local cache in `model_cache/`;
later launches start in about a second. Flags: `--port N`, `--no-browser`,
`--model NAME` (any gensim-downloader keyed-vectors model; default
glove-wiki-gigaword-100).

## Method

For input term x with unit embedding v(x), and anchors a in {soup, salad,
sandwich}:

1. cos_a = v(x) . v(a) on unit-normalized GloVe-100 vectors. Multi-word input
   averages in-vocabulary token vectors (stopwords dropped; typos, plurals,
   accents, and hyphens handled by a fallback chain).
2. Calibration: b_a = mean cosine of anchor a over a 183-food lexicon, removing
   per-anchor hubness. Reported shares are softmax((cos - b) / T), T = 0.05.
3. Verdict tiers key on calibrated-cosine margins (top1 - top2), not shares, so
   T can be retuned for drama without reclassifying foods: decisive >= 0.12,
   clear >= 0.05, split >= 0.02, else degenerate. Inputs whose best calibrated
   cosine falls below -0.45 lie outside the domain and are not classified.
4. Theorem numbers and remarks are deterministic in the input (sha256 seed), so
   every term receives the same theorem forever. That is what makes it science.

Constants were tuned with `python3 scripts/calibrate.py` (prints anchor bias,
margin distributions, and share spreads over the lexicon). Appendix A in the
UI shows raw cosines, calibrated values, and token provenance per result.

## Tests

```bash
python3 -m pytest tests/
```

Runs on a stub vocabulary; no model download needed.

## Files

- `app.py` server and CLI, `judge.py` pure scoring logic, `vectors.py` cache
  build (gensim, once) and numpy-only runtime loading
- `templates/index.html`, `static/style.css`, `static/app.js` frontend
- `scripts/calibrate.py` dev-only tuning report
- `NOTES.md` progress notes

## Later

Sharing beyond localhost (the iMessage idea): host this on a small box with OG
tags so links unfurl, or add a rendered verdict-card image to text directly. A
native iMessage app needs a Swift extension; not planned yet.
