"""Pure scoring logic for Soup, Sandwich, or Salad. No Flask, no gensim.

A Judge wraps a vector store (vocab dict + unit-vector matrix) and rules on
any input string. Scores are softmax((cosine - anchor_bias) / TEMPERATURE),
where anchor_bias corrects per-anchor hubness (mean cosine over the food
lexicon). Verdict tiers key on calibrated-cosine margins, not shares, so
TEMPERATURE can be retuned for drama without reclassifying foods.
"""

import hashlib
import re
import unicodedata

import numpy as np

ANCHORS = ("soup", "salad", "sandwich")

# Tuned via scripts/calibrate.py on glove-wiki-gigaword-100, 2026-08-21.
# T=0.05 gives median winner share 0.67 over the lexicon, 6% above 0.95.
# Jurisdiction is deliberately extreme: food and non-food max-calibrated
# distributions overlap (bibimbap -0.32 vs jazz -0.25), so the court only
# refuses truly alien words (photosynthesis -0.47) and otherwise rules.
TEMPERATURE = 0.05
TIER_DECISIVE = 0.12   # top1 - top2 calibrated cosine
TIER_CLEAR = 0.05
TIER_SPLIT = 0.02      # below this and above balanced eps
BALANCED_EPS = 0.02    # top1 - top3
JURISDICTION_MIN = -0.45  # max calibrated cosine below this: court declines
FOOD_DISTANT = -0.25      # below this: still ruled, with a wink

MAX_CHARS = 200
MAX_TOKENS = 15

STOPWORDS = {
    "a", "an", "the", "of", "with", "and", "or", "on", "in", "for",
    "au", "aux", "de", "la", "le", "du", "al", "alla", "con", "di",
}

_PUNCT_RE = re.compile(r"[^\w\s\-/]", re.UNICODE)

# Curated single-word foods used for anchor calibration and precedents.
LEXICON = [
    "ramen", "pho", "chowder", "bisque", "gumbo", "minestrone", "broth",
    "stew", "goulash", "borscht", "gazpacho", "chili", "curry", "congee",
    "udon", "noodles", "burger", "hamburger", "cheeseburger", "sub",
    "hoagie", "panini", "blt", "gyro", "shawarma", "taco", "burrito",
    "quesadilla", "hotdog", "coleslaw", "slaw", "vinaigrette", "lettuce",
    "arugula", "spinach", "kale", "cabbage", "tabbouleh", "pizza",
    "lasagna", "spaghetti", "macaroni", "ravioli", "gnocchi", "risotto",
    "paella", "sushi", "sashimi", "tempura", "dumpling", "wonton",
    "samosa", "falafel", "hummus", "guacamole", "salsa", "nachos",
    "enchilada", "tamale", "ceviche", "cereal", "oatmeal", "porridge",
    "granola", "yogurt", "smoothie", "milkshake", "pancake", "waffle",
    "crepe", "toast", "bagel", "croissant", "muffin", "scone", "biscuit",
    "donut", "brownie", "cookie", "cake", "cheesecake", "pie", "tart",
    "pudding", "custard", "gelato", "sorbet", "tiramisu", "baklava",
    "fudge", "caramel", "chocolate", "candy", "popcorn", "pretzel",
    "cracker", "chips", "fries", "poutine", "steak", "brisket",
    "meatloaf", "meatball", "kebab", "sausage", "bacon", "ham", "turkey",
    "chicken", "duck", "lamb", "pork", "beef", "salmon", "tuna", "cod",
    "shrimp", "crab", "lobster", "oyster", "clam", "scallop", "tofu",
    "egg", "omelette", "quiche", "casserole", "potato", "tomato",
    "cucumber", "carrot", "onion", "garlic", "mushroom", "pepper",
    "corn", "peas", "beans", "lentils", "chickpeas", "quinoa", "rice",
    "bread", "baguette", "ciabatta", "focaccia", "tortilla", "pita",
    "naan", "cheese", "mozzarella", "cheddar", "parmesan", "brie",
    "feta", "butter", "cream", "milk", "honey", "jam", "syrup",
    "ketchup", "mustard", "mayonnaise", "relish", "pickle", "olive",
    "avocado", "mango", "banana", "apple", "orange", "grape",
    "strawberry", "blueberry", "watermelon", "peach", "pear",
    "pineapple", "cherry", "lemon", "lime", "coconut",
]

TIER_LABELS = {
    "decisive": "PROVEN · BEYOND DISPUTE",
    "clear": "PROVEN · RIGOROUSLY",
    "split": "PROVEN · TO FIRST ORDER",
    "balanced": "DEGENERATE CASE",
    "jurisdiction": "OUTSIDE THE DOMAIN",
}

QUIPS = {
    ("soup", "decisive"): [
        "The proof is immediate. Viscosity is conserved; the spoon exists.",
        "By Lemma 1 (warmth) and Lemma 2 (wetness), we are done.",
        "Applying the broth axiom, the result follows without loss of generality.",
        "Every eigenvector points toward the bowl.",
    ],
    ("soup", "clear"): [
        "The liquid term dominates at every order of the expansion.",
        "Convergence to broth is monotone and absolute.",
        "Even the most conservative estimator reaches for a ladle.",
    ],
    ("soup", "split"): [
        "Soup, though the confidence interval brushes against bread.",
        "The margin is thin, as is the broth. The theorem stands.",
        "A one-crouton perturbation could not overturn this result.",
    ],
    ("salad", "decisive"): [
        "The ingredients form an unordered set. Nothing further is required.",
        "Tossedness is invariant under permutation. This outcome was inevitable.",
        "The dressing term is orthogonal and may be safely ignored. Salad.",
    ],
    ("salad", "clear"): [
        "The mixture converges and no hierarchy emerges. Salad.",
        "Under every reasonable metric, the greens carry the norm.",
        "Composition without structure. The classification follows.",
    ],
    ("salad", "split"): [
        "Salad, at the boundary of the feasible region.",
        "The proof holds, though two referees requested croutons.",
        "Marginally salad. The error bars are dressed accordingly.",
    ],
    ("sandwich", "decisive"): [
        "Something lies between something else. The proof writes itself.",
        "The layering operator is closed under this input. Sandwich.",
        "Boundedness above and below is established. We rest.",
        "Bread need not exist to be implied. See Axiom 3.",
    ],
    ("sandwich", "clear"): [
        "The stacking term dominates at every order.",
        "Enclosure is demonstrated to the referees' satisfaction.",
        "Structurally supported from above and below. Sandwich.",
    ],
    ("sandwich", "split"): [
        "Sandwich, though the soup term refuses to vanish.",
        "The layers hold, if barely. Publish.",
        "Sandwich, by a margin visible only under magnification.",
    ],
    ("*", "balanced"): [
        "The three components are linearly indistinguishable. A degenerate, beautiful case.",
        "Equipoise. The Institute records the result and sits quietly for a moment.",
        "All three at once. The taxonomy weeps; the mathematics does not.",
    ],
    ("*", "jurisdiction"): [
        "The input lies outside the convex hull of cuisine. Classification is refused.",
        "No food-valued interpretation exists. The Institute declines, formally.",
        "The subject is not measurable in the culinary sigma-algebra.",
        "Beyond the domain. The Institute suggests lunch, then another attempt.",
    ],
}

PARTIAL_NOTE = "Derived under incomplete information; unrecognized terms were dropped from the model."
DISTANT_NOTE = "N.B. The subject sits far from the culinary manifold. The Institute proceeds regardless."


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def normalize_input(raw):
    text = unicodedata.normalize("NFC", str(raw)).strip().lower()
    return re.sub(r"\s+", " ", text)


def _fold(token):
    decomposed = unicodedata.normalize("NFKD", token)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _deplural_forms(token):
    forms = []
    if token.endswith("ies") and len(token) > 4:
        forms.append(token[:-3] + "y")
    if token.endswith("es") and len(token) > 3:
        forms.append(token[:-2])
    if token.endswith("s") and len(token) > 2:
        forms.append(token[:-1])
    return forms


def _candidates(token):
    """Ordered (form, via) candidates; first one found in vocab wins."""
    out = [(token, "exact")]
    stripped = _PUNCT_RE.sub("", token)
    if stripped and stripped != token:
        out.append((stripped, "punctuation"))
    base_forms = {form for form, _ in out}
    for base in list(base_forms):
        folded = _fold(base)
        if folded and folded not in base_forms:
            out.append((folded, "unfolded"))
            base_forms.add(folded)
    for base in list(base_forms):
        for plural in _deplural_forms(base):
            if plural not in base_forms:
                out.append((plural, "depluralized"))
                base_forms.add(plural)
    return out


class Judge:
    """Rules on words. Store needs .vocab (word -> row), .matrix (unit vectors),
    .model_name, .dim. Lexicon overridable for tests."""

    def __init__(self, store, lexicon=None):
        self.store = store
        self.vocab = store.vocab
        self.matrix = store.matrix
        missing = [a for a in ANCHORS if a not in self.vocab]
        if missing:
            raise ValueError(f"anchors missing from vocab: {missing}")
        self.anchor_vecs = np.stack([self._vec(a) for a in ANCHORS])

        words = [w for w in (lexicon or LEXICON) if w in self.vocab and w not in ANCHORS]
        self.lexicon_words = words
        self.lexicon_matrix = np.stack([self._vec(w) for w in words]) if words else np.zeros((0, store.dim))
        # Per-anchor hubness offsets: mean cosine of each anchor over the lexicon.
        if words:
            self.anchor_bias = self.lexicon_matrix @ self.anchor_vecs.T
            self.anchor_bias = self.anchor_bias.mean(axis=0)
        else:
            self.anchor_bias = np.zeros(len(ANCHORS))
        # Balance pass: equalize win rates over the input population. "sandwich"
        # is a common polysemous word that sits closer to arbitrary vocabulary,
        # so without this it wins ~47% of general words and salad ~22%.
        if self.matrix.shape[0] >= 60000:
            sample = self.matrix[0:60000:8]
        else:
            sample = self.lexicon_matrix
        if len(sample):
            self._balance(sample)
        self.precedent_verdicts = [self._score_only(v) for v in self.lexicon_matrix]

    def _balance(self, sample, iters=400, lr=0.02):
        target = np.full(len(ANCHORS), 1.0 / len(ANCHORS))
        sims = sample @ self.anchor_vecs.T
        for t in range(iters):
            freq = np.bincount((sims - self.anchor_bias).argmax(axis=1),
                               minlength=len(ANCHORS)) / len(sample)
            self.anchor_bias += lr * (1 - t / iters) * (freq - target)

    def _vec(self, word):
        return self.matrix[self.vocab[word]]

    def _score_only(self, unit_vec):
        cos = self.anchor_vecs @ unit_vec
        shares = softmax((cos - self.anchor_bias) / TEMPERATURE)
        idx = int(np.argmax(shares))
        return {"winner": ANCHORS[idx], "share": float(shares[idx])}

    def resolve_tokens(self, normalized):
        """Token resolution with per-token provenance."""
        raw_tokens = [t for t in re.split(r"[\s/]+", normalized) if t]
        if len(raw_tokens) > MAX_TOKENS:
            raise ValueError("too_long")
        results = []
        content_tokens = [t for t in raw_tokens if _PUNCT_RE.sub("", t) not in STOPWORDS]
        drop_stopwords = len(content_tokens) > 0
        for token in raw_tokens:
            bare = _PUNCT_RE.sub("", token)
            if drop_stopwords and bare in STOPWORDS:
                results.append({"token": token, "used": False, "via": "dropped_stopword", "form": None})
                continue
            resolved = None
            for form, via in _candidates(token):
                if form in self.vocab:
                    resolved = {"token": token, "used": True, "via": via, "form": form}
                    break
            if resolved is None and "-" in token:
                parts = [p for p in token.split("-") if p]
                sub_forms = []
                for part in parts:
                    for form, _ in _candidates(part):
                        if form in self.vocab:
                            sub_forms.append(form)
                            break
                if sub_forms:
                    resolved = {"token": token, "used": True, "via": "split", "form": sub_forms}
            results.append(resolved or {"token": token, "used": False, "via": "oov", "form": None})
        return results

    def judge(self, raw):
        normalized = normalize_input(raw)
        if not normalized:
            raise ValueError("empty_input")
        if len(normalized) > MAX_CHARS:
            raise ValueError("too_long")
        tokens = self.resolve_tokens(normalized)

        forms = []
        for t in tokens:
            if not t["used"]:
                continue
            forms.extend(t["form"] if isinstance(t["form"], list) else [t["form"]])
        if not forms:
            attempted = sorted({via for f, via in _candidates(normalized.replace(" ", ""))} | {"split"})
            return {"error": {"code": "out_of_vocabulary",
                              "message": "No word the court recognizes.",
                              "attempted": attempted},
                    "input": raw, "normalized": normalized,
                    "tokens": [self._public_token(t) for t in tokens]}

        vec = np.mean([self._vec(f) for f in forms], axis=0)
        norm = np.linalg.norm(vec)
        vec = vec / norm if norm > 0 else vec

        cos = self.anchor_vecs @ vec
        calibrated = cos - self.anchor_bias
        shares = softmax(calibrated / TEMPERATURE)

        order = np.argsort(calibrated)[::-1]
        margin12 = float(calibrated[order[0]] - calibrated[order[1]])
        margin13 = float(calibrated[order[0]] - calibrated[order[2]])
        winner = ANCHORS[int(order[0])]

        if float(calibrated.max()) < JURISDICTION_MIN:
            tier = "jurisdiction"
        elif margin13 < BALANCED_EPS:
            tier = "balanced"
        elif margin12 >= TIER_DECISIVE:
            tier = "decisive"
        elif margin12 >= TIER_CLEAR:
            tier = "clear"
        else:
            tier = "split"

        substantive = [t for t in tokens if t["via"] != "dropped_stopword"]
        used_count = sum(1 for t in substantive if t["used"])
        partial = used_count * 2 < len(substantive)
        if partial and tier in ("decisive", "clear"):
            tier = {"decisive": "clear", "clear": "split"}[tier]
        note = None
        if partial:
            note = PARTIAL_NOTE
        elif tier != "jurisdiction" and float(calibrated.max()) < FOOD_DISTANT:
            note = DISTANT_NOTE

        display = normalized.upper()
        if tier == "jurisdiction":
            headline = f"{display} LIES OUTSIDE THE DOMAIN."
        elif tier == "balanced":
            headline = f"{display} IS A PERFECT LINEAR COMBINATION."
        elif tier == "split":
            headline = f"{display} IS, TO FIRST ORDER, A {winner.upper()}."
        else:
            headline = f"{display} IS A {winner.upper()}."

        seed = int(hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8], 16)
        theorem = f"{1 + seed % 9}.{1 + (seed // 9) % 9}.{1 + (seed // 81) % 23}"

        return {
            "input": raw,
            "normalized": normalized,
            "tokens": [self._public_token(t) for t in tokens],
            "scores": [
                {"category": ANCHORS[i],
                 "cosine": round(float(cos[i]), 6),
                 "calibrated": round(float(calibrated[i]), 6),
                 "share": round(float(shares[i]), 6)}
                for i in range(len(ANCHORS))
            ],
            "verdict": {
                "winner": winner,
                "tier": tier,
                "tier_label": TIER_LABELS[tier],
                "theorem": theorem,
                "margin_cosine": round(margin12, 6),
                "headline": headline,
                "quip": self._quip(winner, tier, seed),
                "is_food": tier != "jurisdiction",
                "partial_evidence": partial,
                "note": note,
            },
            "precedents": self._precedents(vec, forms),
            "model": {"name": self.store.model_name, "dim": self.store.dim},
        }

    @staticmethod
    def _public_token(t):
        return {"token": t["token"], "used": t["used"], "via": t["via"]}

    def _quip(self, winner, tier, seed):
        key = (winner, tier) if (winner, tier) in QUIPS else ("*", tier)
        bank = QUIPS[key]
        return bank[seed % len(bank)]

    def _precedents(self, unit_vec, forms, k=3):
        if not self.lexicon_words:
            return []
        sims = self.lexicon_matrix @ unit_vec
        exclude = set(forms)
        out = []
        for i in np.argsort(sims)[::-1]:
            word = self.lexicon_words[i]
            if word in exclude or sims[i] > 0.999:
                continue
            v = self.precedent_verdicts[i]
            out.append({"food": word,
                        "similarity": round(float(sims[i]), 6),
                        "winner": v["winner"],
                        "share": round(v["share"], 6)})
            if len(out) == k:
                break
        return out
