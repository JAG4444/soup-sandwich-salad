"""Dev-only: inspect anchor cosine distributions over the lexicon and the
implied shares/tiers at candidate temperatures. Used to pick TEMPERATURE and
tier thresholds in judge.py. Requires the model cache (run the app once).

Run: python3 scripts/calibrate.py
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from judge import ANCHORS, LEXICON, Judge, softmax
from vectors import DEFAULT_MODEL, load_cached

PROBES = ["cheesecake", "cereal", "ramen", "taco", "lasagna", "sushi",
          "burrito", "oatmeal", "nachos", "pizza", "hotdog", "gumbo",
          "coleslaw", "ice", "gravy", "casserole", "photosynthesis",
          "democracy", "tuesday", "beyonce"]


def main():
    store = load_cached(DEFAULT_MODEL)
    if store is None:
        raise SystemExit("No cache. Run the app once to build it.")
    court = Judge(store)

    missing = [w for w in LEXICON if w not in store.vocab]
    print(f"lexicon: {len(court.lexicon_words)} in vocab, missing: {missing or 'none'}")
    print(f"anchor_bias (soup, salad, sandwich): {np.round(court.anchor_bias, 4)}")

    cals = court.lexicon_matrix @ court.anchor_vecs.T - court.anchor_bias
    print("\ncalibrated cosine spread over lexicon (per anchor):")
    for i, a in enumerate(ANCHORS):
        col = cals[:, i]
        print(f"  {a:9s} min {col.min():+.3f}  p25 {np.percentile(col, 25):+.3f}  "
              f"med {np.median(col):+.3f}  p75 {np.percentile(col, 75):+.3f}  max {col.max():+.3f}")

    sorted_cals = np.sort(cals, axis=1)[:, ::-1]
    margins = sorted_cals[:, 0] - sorted_cals[:, 1]
    print(f"\nlexicon top1-top2 margins: med {np.median(margins):.3f}  "
          f"p25 {np.percentile(margins, 25):.3f}  p75 {np.percentile(margins, 75):.3f}  "
          f"max {margins.max():.3f}")
    print(f"lexicon max-calibrated: min {sorted_cals[:, 0].min():+.3f}  "
          f"p5 {np.percentile(sorted_cals[:, 0], 5):+.3f}  med {np.median(sorted_cals[:, 0]):+.3f}")

    for T in (0.03, 0.05, 0.08, 0.12):
        shares = np.array([softmax(row / T) for row in cals])
        winner = shares.max(axis=1)
        print(f"\nT={T}: winner share med {np.median(winner):.2f}  "
              f"p25 {np.percentile(winner, 25):.2f}  p75 {np.percentile(winner, 75):.2f}  "
              f"share>0.95: {(winner > 0.95).mean():.0%}")

    print("\nper-tier counts over lexicon (current judge.py constants):")
    tiers = Counter()
    for w in court.lexicon_words:
        tiers[court.judge(w)["verdict"]["tier"]] += 1
    print(" ", dict(tiers))

    print("\nprobe words (current constants):")
    for w in PROBES:
        r = court.judge(w)
        if "error" in r:
            print(f"  {w:16s} OOV")
            continue
        v = r["verdict"]
        s = {x["category"]: x["share"] for x in r["scores"]}
        print(f"  {w:16s} {v['winner']:8s} {v['tier']:12s} "
              f"soup {s['soup']:.2f}  salad {s['salad']:.2f}  sandwich {s['sandwich']:.2f}  "
              f"margin {v['margin_cosine']:+.3f}")


if __name__ == "__main__":
    main()
