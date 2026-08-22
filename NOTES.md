# Progress notes

Updated 2026-08-21.

## State: working end to end

App runs at 127.0.0.1:5317 (`python3 app.py`). Model cache built
(400k x 100 GloVe vectors in `model_cache/`, gitignored). 21 unit tests green.
Frontend verified in browser: desktop + mobile layouts, verdict ceremony,
live preview while typing, permalinks (?food=), history chips, precedent
chips, appendix drawer, OOV and outside-the-domain states.

## Decisions

- GloVe-100 over Word2Vec GoogleNews (cased + underscore phrases would break
  the lowercase pipeline; upgrade path is glove-300 via --model).
- Framing pivoted mid-build from courtroom to formal-proof vibe at Joshua's
  request: Institute for Culinary Topology, theorem numbers, QED tombstone,
  proof-style remarks. Visual game-show stage kept (dark set, palettes,
  confetti).
- Scoring: shares = softmax((cos - b)/T), b = per-anchor mean cosine over the
  food lexicon (hubness correction). Plain mean-centering is a softmax no-op;
  the per-anchor offset is the correct axis. Tiers threshold on calibrated
  margins, not shares.
- Runtime is numpy-only; gensim touches only the one-time cache build
  (load_word2vec_format via api.load(return_path=True), no shim execution).
- Category colors #d95926/#199e70/#c98500 validated for CVD separation on the
  dark surface with the dataviz skill validator (gold vs tan failed; tomato
  orange for soup fixed it).

## Lessons / gotchas

- JURISDICTION_MIN: food and non-food calibrated-cosine ranges overlap badly
  (bibimbap -0.32 sits below jazz -0.25). Any mid threshold rejects real food
  before catching non-food, so the refusal is extreme-only (-0.45) and rare
  words instead get the "distant relative of food" N.B. at -0.25.
- calibrate.py measurements: anchor bias ~ (0.457, 0.455, 0.433); lexicon
  margin median 0.053; T=0.05 gives median winner share 0.67, 6% above 0.95.
- Salad starvation: hubness offsets alone left general-vocab win rates at
  31/22/47 (sandwich is a common polysemous word, so it sits nearer arbitrary
  inputs). Fixed with a balance pass in Judge init that shifts offsets until
  win rates over a deterministic 7,500-word general sample are uniform
  (now 33/33/34 held-out). Post-balance bias ~ (0.455, 0.440, 0.450).
  Side effect worth knowing: taco is a sandwich but tacos is a salad.
- Flask static/template caching: restart server after editing frontend files
  (debug/reloader intentionally off; reloader would double-load the model).
- The in-app browser pane injects Enter keys with empty e.key; real browsers
  are fine. Explicit keydown handler added anyway alongside form submit.
- CSS entrance animations must not gate opacity: hidden/background tabs can
  screenshot before animations play, leaving elements invisible. Pop-in is
  transform-only.
- macOS AirPlay squats port 5000; app uses 5317.

## TODO / next

- Phase 2 sharing: host + OG unfurl or verdict-card image for iMessage.
- Optional: --model glove-wiki-gigaword-300 taste test (recalibrate T via
  scripts/calibrate.py if adopted).
- Loading theater (download progress UI) exercised only via terminal build;
  UI path code-reviewed but not visually observed (cache already existed).
