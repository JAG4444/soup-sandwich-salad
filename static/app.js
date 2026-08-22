/* Soup, Sandwich, or Salad: front-of-house. */
"use strict";

const $ = (id) => document.getElementById(id);
const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const CATS = ["soup", "salad", "sandwich"];
const EMOJI = { soup: "\u{1F35C}", salad: "\u{1F957}", sandwich: "\u{1F96A}" };
const SPECIAL_EMOJI = { balanced: "≡", jurisdiction: "∅" };
const COLORS = {
  soup: ["#d95926", "#ff7a45", "#ffb37a"],
  salad: ["#199e70", "#2cc98f", "#8ce8c0"],
  sandwich: ["#c98500", "#f0ab1f", "#ffd97a"],
};

const LOADING_LINES = [
  "Formalizing lunch…",
  "Normalizing the vector space…",
  "Deriving the broth axiom…",
  "Peer-reviewing the lettuce lemma…",
  "Clustering standard errors by course…",
  "Checking the sandwich for boundedness…",
];

const state = { history: [], inflight: null, lastResult: null };
if ("scrollRestoration" in history) history.scrollRestoration = "manual";

/* ---------- boot: wait for the model ---------- */

let lineIdx = 0;
const lineTimer = setInterval(() => {
  lineIdx = (lineIdx + 1) % LOADING_LINES.length;
  $("loading-line").textContent = LOADING_LINES[lineIdx];
}, 2200);

async function pollStatus() {
  try {
    const r = await fetch("/api/status");
    const s = await r.json();
    if (s.state === "downloading") {
      $("progress-track").classList.add("active");
      const pct = Math.round((s.progress || 0) * 100);
      $("progress-fill").style.width = pct + "%";
      $("loading-detail").textContent =
        "First run: acquiring the corpus of record (" + pct + "%)";
    } else if (s.state === "parsing" || s.state === "caching") {
      $("progress-track").classList.remove("active");
      $("loading-detail").textContent = "Reading 400,000 words. Solemnly.";
    } else if (s.state === "error") {
      clearInterval(lineTimer);
      $("loading-line").textContent = "The Institute has encountered an irregularity.";
      $("loading-detail").textContent = s.detail || "Unknown error.";
      return;
    } else if (s.state === "ready") {
      clearInterval(lineTimer);
      openCourt();
      return;
    }
  } catch (e) { /* server not up yet; keep polling */ }
  setTimeout(pollStatus, 650);
}

function openCourt() {
  $("loading").classList.add("done");
  $("stage").hidden = false;
  $("food-input").focus();
  const param = new URLSearchParams(location.search).get("food");
  if (param) {
    $("food-input").value = param;
    judge(param, { push: false });
  }
}

/* ---------- judging ---------- */

async function fetchJudge(food) {
  if (state.inflight) state.inflight.abort();
  const ctrl = new AbortController();
  state.inflight = ctrl;
  const r = await fetch("/api/judge?food=" + encodeURIComponent(food), { signal: ctrl.signal });
  state.inflight = null;
  return r.json();
}

async function judge(food, { push = true } = {}) {
  food = food.trim();
  if (!food) return;
  $("judge-btn").disabled = true;
  try {
    const data = await fetchJudge(food);
    if (data.error) renderRejection(food, data);
    else renderVerdict(data, push);
  } catch (e) {
    if (e.name !== "AbortError") console.error(e);
  } finally {
    $("judge-btn").disabled = false;
  }
}

function renderVerdict(data, push) {
  state.lastResult = data;
  const v = data.verdict;
  $("rejection").hidden = true;
  $("verdict").hidden = false;
  $("preview").classList.remove("show");

  document.body.dataset.theme = v.is_food && v.tier !== "balanced" ? v.winner : "none";

  $("tier-chip").textContent = "Thm. " + v.theorem + " · " + v.tier_label;
  $("headline-text").textContent = v.headline;
  $("quip").textContent = "“" + v.quip + "”";
  $("note").hidden = !v.note;
  $("note").textContent = v.note || "";
  for (const el of [$("headline"), $("tier-chip")]) {
    el.classList.remove("pop-in");
    void el.offsetWidth;
    el.classList.add("pop-in");
  }

  const byCat = {};
  for (const s of data.scores) byCat[s.category] = s;
  document.querySelectorAll(".card").forEach((card) => {
    const cat = card.dataset.cat;
    const share = byCat[cat].share;
    card.classList.toggle("winner", v.is_food && cat === v.winner && v.tier !== "balanced");
    countUp(card.querySelector(".pct"), Math.round(share * 100));
    card.querySelector(".bar-fill").style.width = (share * 100).toFixed(1) + "%";
  });

  renderPrecedents(data.precedents);
  renderStats(data);

  const big = $("bg-emoji");
  big.textContent = SPECIAL_EMOJI[v.tier] || EMOJI[v.winner];
  big.classList.remove("show");
  void big.offsetWidth;
  big.classList.add("show");

  if (!REDUCED && v.tier !== "jurisdiction") {
    confetti(v.tier === "balanced" ? [...COLORS.soup, ...COLORS.salad, ...COLORS.sandwich]
                                   : COLORS[v.winner]);
  }

  $("announcer").textContent = v.headline + " " + v.quip;
  addHistory(data.normalized);
  if (push) {
    const url = new URL(location.href);
    url.searchParams.set("food", data.normalized);
    history.pushState({ food: data.normalized }, "", url);
  }
  requestAnimationFrame(() => {
    document.querySelector("#verdict .banner")
      .scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "nearest" });
  });
}

function renderRejection(food, data) {
  $("verdict").hidden = true;
  $("rejection").hidden = false;
  document.body.dataset.theme = "none";
  $("bg-emoji").classList.remove("show");
  const code = data.error.code;
  if (code === "out_of_vocabulary") {
    $("rejection-headline").textContent = "“" + food.toUpperCase() + "” IS UNDEFINED.";
    $("rejection-quip").textContent =
      "The term appears nowhere in the corpus of record. The Institute cannot classify what language has not yet named.";
  } else if (code === "model_not_ready") {
    $("rejection-headline").textContent = "THE INSTITUTE IS STILL DELIBERATING.";
    $("rejection-quip").textContent = "Rigor takes a moment. Kindly hold.";
  } else {
    $("rejection-headline").textContent = "THE INSTITUTE OBJECTS.";
    $("rejection-quip").textContent = data.error.message || "Something went wrong.";
  }
  const row = document.querySelector(".input-row");
  row.classList.remove("shake");
  void row.offsetWidth;
  row.classList.add("shake");
  $("announcer").textContent = $("rejection-headline").textContent;
}

function renderPrecedents(precedents) {
  const box = $("precedent-chips");
  box.textContent = "";
  for (const p of precedents) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "precedent-chip";
    const name = document.createElement("b");
    name.textContent = p.food;
    chip.appendChild(name);
    chip.appendChild(document.createTextNode(
      " · est. " + p.winner.toUpperCase() + " " + Math.round(p.share * 100) + "%"));
    chip.addEventListener("click", () => {
      $("food-input").value = p.food;
      judge(p.food);
    });
    box.appendChild(chip);
  }
  box.parentElement.style.display = precedents.length ? "" : "none";
}

function renderStats(data) {
  const tbody = $("stats-table").querySelector("tbody");
  tbody.textContent = "";
  for (const s of data.scores) {
    const tr = document.createElement("tr");
    for (const val of [s.category, s.cosine.toFixed(3), s.calibrated.toFixed(3),
                       (s.share * 100).toFixed(1) + "%"]) {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    }
    tbody.appendChild(tr);
  }
  const toks = data.tokens.map((t) => t.token + " → " + t.via).join(", ");
  $("stats-tokens").textContent = "Terms: " + toks;
  $("stats-model").textContent = "Instrumentation: " + data.model.name +
    " (" + data.model.dim + "d) · result computed in " + data.elapsed_ms + "ms";
}

/* ---------- score count-up ---------- */

function countUp(el, target) {
  if (REDUCED) { el.textContent = target; return; }
  const start = parseInt(el.textContent, 10) || 0;
  const t0 = performance.now();
  const dur = 850;
  function tick(t) {
    const p = Math.min((t - t0) / dur, 1);
    const eased = 1 - Math.pow(1 - p, 3);
    el.textContent = Math.round(start + (target - start) * eased);
    if (p < 1) requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}

/* ---------- history ---------- */

function addHistory(word) {
  state.history = [word, ...state.history.filter((w) => w !== word)].slice(0, 12);
  const box = $("history-chips");
  box.textContent = "";
  for (const w of state.history) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "history-chip";
    chip.textContent = w;
    chip.addEventListener("click", () => {
      $("food-input").value = w;
      judge(w);
    });
    box.appendChild(chip);
  }
  $("history").hidden = state.history.length === 0;
}

/* ---------- live preview ---------- */

let previewTimer = null;
$("food-input").addEventListener("input", (e) => {
  clearTimeout(previewTimer);
  const val = e.target.value.trim();
  if (!val) { $("preview").classList.remove("show"); return; }
  previewTimer = setTimeout(async () => {
    try {
      const data = await fetchJudge(val);
      if (data.error) { $("preview").classList.remove("show"); return; }
      const byCat = {};
      for (const s of data.scores) byCat[s.category] = s;
      document.querySelectorAll(".preview-seg").forEach((seg, i) => {
        const share = byCat[CATS[i]].share;
        seg.style.flexGrow = Math.max(share, 0.04) * 100;
        seg.querySelector("i").textContent = Math.round(share * 100) + "%";
      });
      $("preview").classList.add("show");
    } catch (err) { /* aborted or offline; ignore */ }
  }, 170);
});

/* ---------- confetti ---------- */

const canvas = $("confetti");
const ctx = canvas.getContext("2d");
let particles = [];
let confettiRunning = false;

function sizeCanvas() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = innerWidth * dpr;
  canvas.height = innerHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
sizeCanvas();
addEventListener("resize", sizeCanvas);

function confetti(colors) {
  const H = innerHeight, W = innerWidth;
  const cannons = [
    { x: W * 0.06, y: H * 0.95, dir: -0.9 },
    { x: W * 0.94, y: H * 0.95, dir: Math.PI + 0.9 },
  ];
  for (const c of cannons) {
    for (let i = 0; i < 70; i++) {
      const angle = c.dir + (Math.random() - 0.5) * 0.7;
      const speed = 11 + Math.random() * 10;
      particles.push({
        x: c.x, y: c.y,
        vx: Math.cos(angle) * speed * (c.dir < 0 ? 1 : 1),
        vy: Math.sin(angle) * speed - Math.random() * 4,
        w: 5 + Math.random() * 6,
        h: 8 + Math.random() * 6,
        rot: Math.random() * Math.PI,
        vrot: (Math.random() - 0.5) * 0.35,
        color: colors[(Math.random() * colors.length) | 0],
        life: 1,
        decay: 0.006 + Math.random() * 0.006,
      });
    }
  }
  if (!confettiRunning) { confettiRunning = true; requestAnimationFrame(confettiTick); }
}

function confettiTick() {
  ctx.clearRect(0, 0, innerWidth, innerHeight);
  particles = particles.filter((p) => p.life > 0 && p.y < innerHeight + 40);
  for (const p of particles) {
    p.vy += 0.22;
    p.vx *= 0.992;
    p.vy *= 0.992;
    p.x += p.vx;
    p.y += p.vy;
    p.rot += p.vrot;
    p.life -= p.decay;
    ctx.save();
    ctx.globalAlpha = Math.max(p.life, 0);
    ctx.translate(p.x, p.y);
    ctx.rotate(p.rot);
    ctx.fillStyle = p.color;
    ctx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h * (0.6 + 0.4 * Math.sin(p.rot * 3)));
    ctx.restore();
  }
  if (particles.length) requestAnimationFrame(confettiTick);
  else { confettiRunning = false; ctx.clearRect(0, 0, innerWidth, innerHeight); }
}

/* ---------- clipboard ---------- */

function flash(btn, text) {
  const orig = btn.textContent;
  btn.textContent = text;
  btn.classList.add("flash");
  setTimeout(() => { btn.textContent = orig; btn.classList.remove("flash"); }, 1400);
}

$("copy-verdict").addEventListener("click", async () => {
  const d = state.lastResult;
  if (!d) return;
  const s = {};
  for (const x of d.scores) s[x.category] = Math.round(x.share * 100);
  const icon = SPECIAL_EMOJI[d.verdict.tier] || EMOJI[d.verdict.winner];
  const text = icon + " " + d.verdict.headline + " ∎ (Thm. " + d.verdict.theorem +
    ") Soup " + s.soup + "% · Salad " + s.salad + "% · Sandwich " + s.sandwich +
    "% — Institute for Culinary Topology " + location.href;
  await navigator.clipboard.writeText(text);
  flash($("copy-verdict"), "Copied!");
});

$("copy-link").addEventListener("click", async () => {
  await navigator.clipboard.writeText(location.href);
  flash($("copy-link"), "Copied!");
});

/* ---------- wiring ---------- */

$("judge-form").addEventListener("submit", (e) => {
  e.preventDefault();
  judge($("food-input").value);
});

$("food-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    e.preventDefault();
    judge($("food-input").value);
  }
});

addEventListener("keydown", (e) => {
  if (e.key === "/" && document.activeElement !== $("food-input")) {
    e.preventDefault();
    $("food-input").focus();
    $("food-input").select();
  }
});

addEventListener("popstate", () => {
  const food = new URLSearchParams(location.search).get("food");
  if (food) {
    $("food-input").value = food;
    judge(food, { push: false });
  }
});

pollStatus();
