/* Standalone scoring engine: a faithful port of judge.py.
   Operates on int8-quantized vectors embedded in the page. Because cosine
   similarity is invariant to per-vector scale, quantization scales are not
   stored; each row is renormalized to unit length after dequantization,
   which reproduces the Python pipeline exactly. */
"use strict";

const ENGINE = (() => {
  const A = CONFIG.anchors;
  const DIM = CONFIG.dim;
  let vecBytes = null;
  let vocab = null;      // word -> row index
  let words = null;      // row index -> word
  let anchorVecs = null;
  let lexVecs = null;
  let lexVerdicts = null;

  /* ---- minimal sha256, to match Python's deterministic theorem seeds ---- */
  const K = [
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2];

  function sha256Prefix32(str) {
    const bytes = new TextEncoder().encode(str);
    const len = bytes.length;
    const withPad = new Uint8Array((((len + 8) >> 6) + 1) * 64);
    withPad.set(bytes);
    withPad[len] = 0x80;
    const dv = new DataView(withPad.buffer);
    dv.setUint32(withPad.length - 4, len * 8, false);
    let h = [0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19];
    const w = new Uint32Array(64);
    const rr = (x, n) => (x >>> n) | (x << (32 - n));
    for (let off = 0; off < withPad.length; off += 64) {
      for (let i = 0; i < 16; i++) w[i] = dv.getUint32(off + i * 4, false);
      for (let i = 16; i < 64; i++) {
        const s0 = rr(w[i-15],7) ^ rr(w[i-15],18) ^ (w[i-15] >>> 3);
        const s1 = rr(w[i-2],17) ^ rr(w[i-2],19) ^ (w[i-2] >>> 10);
        w[i] = (w[i-16] + s0 + w[i-7] + s1) >>> 0;
      }
      let [a,b,c,d,e,f,g,hh] = h;
      for (let i = 0; i < 64; i++) {
        const S1 = rr(e,6) ^ rr(e,11) ^ rr(e,25);
        const ch = (e & f) ^ (~e & g);
        const t1 = (hh + S1 + ch + K[i] + w[i]) >>> 0;
        const S0 = rr(a,2) ^ rr(a,13) ^ rr(a,22);
        const mj = (a & b) ^ (a & c) ^ (b & c);
        const t2 = (S0 + mj) >>> 0;
        hh=g; g=f; f=e; e=(d+t1)>>>0; d=c; c=b; b=a; a=(t1+t2)>>>0;
      }
      h = h.map((v, i) => (v + [a,b,c,d,e,f,g,hh][i]) >>> 0);
    }
    return h[0] >>> 0;   // first 8 hex chars, as Python's int(...[:8], 16)
  }

  /* ---- data loading ---- */

  async function decodeVectors(onPhase) {
    try {
      // Native base64 decode; avoids a multi-million-iteration JS loop on phones.
      const r = await fetch("data:application/octet-stream;base64," + VECTOR_DATA);
      return new Int8Array(await r.arrayBuffer());
    } catch (e) {
      const bin = atob(VECTOR_DATA);
      const out = new Int8Array(bin.length);
      const CHUNK = 1 << 20;
      for (let off = 0; off < bin.length; off += CHUNK) {
        const end = Math.min(off + CHUNK, bin.length);
        for (let i = off; i < end; i++) out[i] = (bin.charCodeAt(i) << 24) >> 24;
        if (onPhase) onPhase("decode", end / bin.length);
        await new Promise((res) => setTimeout(res));
      }
      return out;
    }
  }

  async function init(onPhase) {
    if (onPhase) onPhase("decode", 0.05);
    vecBytes = await decodeVectors(onPhase);
    if (onPhase) onPhase("index", 0.85);
    await new Promise((res) => setTimeout(res));
    words = VOCAB_TEXT.split("\n");
    vocab = new Map();
    for (let i = 0; i < words.length; i++) vocab.set(words[i], i);
    anchorVecs = A.map((w) => unitRow(vocab.get(w)));
    lexVecs = CONFIG.lexicon.map((w) => unitRow(vocab.get(w)));
    lexVerdicts = lexVecs.map((v) => {
      const sh = shares(cosines(v));
      let bi = 0;
      for (let i = 1; i < sh.length; i++) if (sh[i] > sh[bi]) bi = i;
      return { winner: A[bi], share: sh[bi] };
    });
    return { words: words.length, dim: DIM };
  }

  function unitRow(idx) {
    const off = idx * DIM;
    const v = new Float64Array(DIM);
    let n = 0;
    for (let i = 0; i < DIM; i++) { const x = vecBytes[off + i]; v[i] = x; n += x * x; }
    n = Math.sqrt(n) || 1;
    for (let i = 0; i < DIM; i++) v[i] /= n;
    return v;
  }

  const dot = (a, b) => { let s = 0; for (let i = 0; i < DIM; i++) s += a[i] * b[i]; return s; };
  const cosines = (v) => anchorVecs.map((a) => dot(v, a));

  function shares(cos) {
    const cal = cos.map((c, i) => c - CONFIG.anchorBias[i]);
    const z = cal.map((c) => c / CONFIG.temperature);
    const m = Math.max(...z);
    const e = z.map((x) => Math.exp(x - m));
    const sum = e.reduce((p, q) => p + q, 0);
    return e.map((x) => x / sum);
  }

  /* ---- input normalization: mirrors judge.py ---- */

  const PUNCT = /[^\p{L}\p{N}\s\-/_]/gu;
  const norm = (s) => String(s).normalize("NFC").trim().toLowerCase().replace(/\s+/g, " ");
  const fold = (t) => t.normalize("NFKD").replace(/\p{M}/gu, "");

  function depluralForms(t) {
    const out = [];
    if (t.endsWith("ies") && t.length > 4) out.push(t.slice(0, -3) + "y");
    if (t.endsWith("es") && t.length > 3) out.push(t.slice(0, -2));
    if (t.endsWith("s") && t.length > 2) out.push(t.slice(0, -1));
    return out;
  }

  function candidates(token) {
    const out = [[token, "exact"]];
    const seen = new Set([token]);
    const stripped = token.replace(PUNCT, "");
    if (stripped && !seen.has(stripped)) { out.push([stripped, "punctuation"]); seen.add(stripped); }
    for (const base of [...seen]) {
      const f = fold(base);
      if (f && !seen.has(f)) { out.push([f, "unfolded"]); seen.add(f); }
    }
    for (const base of [...seen]) {
      for (const p of depluralForms(base)) {
        if (!seen.has(p)) { out.push([p, "depluralized"]); seen.add(p); }
      }
    }
    return out;
  }

  function resolveTokens(normalized) {
    const raw = normalized.split(/[\s/]+/).filter(Boolean);
    if (raw.length > CONFIG.maxTokens) throw new Error("too_long");
    const content = raw.filter((t) => !CONFIG.stopwords.includes(t.replace(PUNCT, "")));
    const dropStop = content.length > 0;
    return raw.map((token) => {
      const bare = token.replace(PUNCT, "");
      if (dropStop && CONFIG.stopwords.includes(bare)) {
        return { token, used: false, via: "dropped_stopword", form: null };
      }
      for (const [form, via] of candidates(token)) {
        if (vocab.has(form)) return { token, used: true, via, form };
      }
      if (token.includes("-")) {
        const subs = [];
        for (const part of token.split("-").filter(Boolean)) {
          for (const [form] of candidates(part)) {
            if (vocab.has(form)) { subs.push(form); break; }
          }
        }
        if (subs.length) return { token, used: true, via: "split", form: subs };
      }
      return { token, used: false, via: "oov", form: null };
    });
  }

  /* ---- the ruling ---- */

  function judge(raw) {
    const normalized = norm(raw);
    if (!normalized) throw new Error("empty_input");
    if (normalized.length > CONFIG.maxChars) throw new Error("too_long");
    const tokens = resolveTokens(normalized);

    const forms = [];
    for (const t of tokens) {
      if (!t.used) continue;
      if (Array.isArray(t.form)) forms.push(...t.form); else forms.push(t.form);
    }
    if (!forms.length) {
      return { error: { code: "out_of_vocabulary" }, input: raw, normalized,
               tokens: tokens.map(pub) };
    }

    const v = new Float64Array(DIM);
    for (const f of forms) {
      const u = unitRow(vocab.get(f));
      for (let i = 0; i < DIM; i++) v[i] += u[i];
    }
    let n = 0;
    for (let i = 0; i < DIM; i++) n += v[i] * v[i];
    n = Math.sqrt(n) || 1;
    for (let i = 0; i < DIM; i++) v[i] /= n;

    const cos = cosines(v);
    const cal = cos.map((c, i) => c - CONFIG.anchorBias[i]);
    const sh = shares(cos);

    const order = [0, 1, 2].sort((a, b) => cal[b] - cal[a]);
    const margin12 = cal[order[0]] - cal[order[1]];
    const margin13 = cal[order[0]] - cal[order[2]];
    const winner = A[order[0]];
    const maxCal = Math.max(...cal);

    let tier;
    if (maxCal < CONFIG.jurisdictionMin) tier = "jurisdiction";
    else if (margin13 < CONFIG.balancedEps) tier = "balanced";
    else if (margin12 >= CONFIG.tierDecisive) tier = "decisive";
    else if (margin12 >= CONFIG.tierClear) tier = "clear";
    else tier = "split";

    const substantive = tokens.filter((t) => t.via !== "dropped_stopword");
    const usedCount = substantive.filter((t) => t.used).length;
    const partial = usedCount * 2 < substantive.length;
    if (partial && (tier === "decisive" || tier === "clear")) {
      tier = tier === "decisive" ? "clear" : "split";
    }
    let note = null;
    if (partial) note = CONFIG.partialNote;
    else if (tier !== "jurisdiction" && maxCal < CONFIG.foodDistant) note = CONFIG.distantNote;

    const display = normalized.toUpperCase();
    let headline;
    if (tier === "jurisdiction") headline = display + " LIES OUTSIDE THE DOMAIN.";
    else if (tier === "balanced") headline = display + " IS A PERFECT LINEAR COMBINATION.";
    else if (tier === "split") headline = display + " IS, TO FIRST ORDER, A " + winner.toUpperCase() + ".";
    else headline = display + " IS A " + winner.toUpperCase() + ".";

    const seed = sha256Prefix32(normalized);
    const theorem = (1 + seed % 9) + "." + (1 + Math.floor(seed / 9) % 9) + "." +
                    (1 + Math.floor(seed / 81) % 23);
    const qkey = CONFIG.quips[winner + "|" + tier] ? winner + "|" + tier : "*|" + tier;
    const bank = CONFIG.quips[qkey];

    return {
      input: raw, normalized, tokens: tokens.map(pub),
      scores: A.map((c, i) => ({ category: c, cosine: cos[i], calibrated: cal[i], share: sh[i] })),
      verdict: {
        winner, tier, tier_label: CONFIG.tierLabels[tier], theorem,
        margin_cosine: margin12, headline,
        quip: bank[seed % bank.length],
        is_food: tier !== "jurisdiction", partial_evidence: partial, note,
      },
      precedents: precedents(v, new Set(forms)),
      model: { name: CONFIG.modelName, dim: DIM },
    };
  }

  const pub = (t) => ({ token: t.token, used: t.used, via: t.via });

  function precedents(v, exclude, k = 3) {
    const scored = [];
    for (let i = 0; i < lexVecs.length; i++) {
      const w = CONFIG.lexicon[i];
      if (exclude.has(w)) continue;
      const s = dot(v, lexVecs[i]);
      if (s > 0.999) continue;
      scored.push({ food: w, similarity: s, winner: lexVerdicts[i].winner, share: lexVerdicts[i].share });
    }
    scored.sort((a, b) => b.similarity - a.similarity);
    return scored.slice(0, k);
  }

  return { init, judge, sha256Prefix32 };
})();
