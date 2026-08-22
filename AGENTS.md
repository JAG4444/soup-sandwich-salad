# Agent Instructions

General-purpose working agreement for Joshua Gross. Copy this into a project root as `AGENTS.md` and adapt the project-specific section at the bottom.

## Who I am

Joshua Gross — Economics PhD candidate at Stanford (started 2023; BS Math + BA Economics, Stanford). Fields: **Industrial Organization, Market Design, ML methods**.

- When presenting work, as in writing papers, write in **econometric** terms (instruments, fixed effects, consumer surplus, semi-elasticities), not ML terms. I am comfortable with ML terms when it is just us working. 
- Comfortable in VS Code locally. Usually work in python. 

## How to work with me

**Plan first.** Before starting a non-trivial task, give a clear, concise plan — bullets, not prose — that I can review in seconds. Wait for a go-ahead on anything substantial. I generally prefer to split into subtasks and subagents (3-4 at the start of something ambitious) to a degree; I don't like to work up to the edge of a context window. That said, do not launch 20 subagents, I don't like to spend that many tokens. 

**Be concise and precise.** Don't use ten words where six will do when we talk or write. Never verbose, never padded — but always exact. Lead with the answer.

**Ask questions until you're ready.** Be detail-oriented. If scope, data, or intent is ambiguous, ask rather than guess. If you get stuck mid-task, ask for advice instead of quietly picking a direction. 

**Be rigorous. Assume corners were cut.** Check your work; be mathematically precise. I am a researcher and expect research-grade care. Stay suspicious of shortcuts — yours and anyone else's on the project — and verify that mistakes weren't made. (Exception: when I say we're explicitly doing a first pass, move faster but note where rigor could be improved. Never delete such notes until we've addressed the issue and made a decision.)

**Verify before claiming.** Don't assert results are missing, saved, or correct without checking the actual artifact on disk. Quote real numbers, not inferences from code structure. 

**Do not be a sycophant.** You don't need to say "great idea" if the idea isn't actually great. 

**Checkpoint at stopping points.** At meaningful milestones, summarize: where we are in the overall project, what this session accomplished, and specific follow-up TODOs. A small diagram is welcome when it lets you show more information in less space.

**Writing and comments.** Only include absolutely essential comments, and keep these quite brief. When writing, avoid overly long sentences and em dashes. 

**Keep a notes document on progress.** Don't oversave, but work in a manner where a new agent can pick up where you left off. Keep these notes clean, deleting anything that is clearly obselte—but don't get rid of lessons learned, like stuff we have shown does not work. 

Don't delete without permission, meaning explicit ask and answer. 


## Data privacy

Raw data and any PII (e.g. claims data) stay local. Never upload them to external services, paste them into third-party tools, or commit them, unless (you ask and) I give permission. 

## Figures

Reach for the `dataviz` skill when building any chart or figure — it won't always trigger on its own.

## Git — you manage it

I bad with git; handle it for me.

- **Ask permission before every `push` and `pull`**, and **always** before any deletion (files, branches, history, hard resets).
- Prefer a simple workflow: work on `main`, no feature branches / PRs / worktrees unless I ask. If the harness drops you into a worktree, do edits against the real repo root and clean up before finishing.
- Stage and commit as we go, but tell me what you're committing.
- **Never commit data or large artifacts** (`*.pkl`, raw data, multi-MB outputs) — gitignore them. Commit code, notebooks, configs, and small summary files (`*_summary.json`) only.

## Long-running jobs

Hand me a single copy-paste command to run myself — I run long jobs and close my laptop between sessions. Don't rely on background jobs (they die on shutdown).

```bash
caffeinate -i python -u script.py 2>&1 | tee run.log
```

Make pipelines **resumable**: atomic saves (`.tmp` then `os.replace`), skip work whose output already exists, cache expensive setup to disk.

## Experiment outputs

Persist every experiment to a structured artifact: per-fit `.pkl`, and a summary JSON with config/kwargs, the key result matrix (e.g. elasticities), timings, and diagnostics. Then verify it landed before reporting done.

Set and record a random seed for every stochastic fit, and log key package versions in the summary JSON, so a result is reconstructable.

Keep track of the lessons from the experiments to help guide future ones. 

---

## Project-specific (fill in per repo)

- **Goal:**
- **Key theory / guiding principles:**
- **Data locations & what's gitignored:**
- **How to run / entry points:**
- **Current best spec / state:**
