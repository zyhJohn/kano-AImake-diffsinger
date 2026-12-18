# AGENTS.md — DiffSinger Voicebank Engineering Constitution

> This file is the root operating manual for any AI coding agent (Gemini / Codex / Claude / Antigravity) working on a DiffSinger singing-voice dataset in this repository. Keep this file short (≤150 lines) and point detailed facts to `wiki/`.

## 1. Authority Hierarchy (Non-Negotiable)

When rules conflict, always resolve strictly in this order:

1. **User's explicit latest decision** (recorded with evidence in `wiki/decisions.md`).
2. **Official upstream specification** (e.g., official MakeDiffSinger `SKILL.md`, `docs/annotations.md`, `check.py`, `quality_tail.py`, `export_diffsinger.py`).
3. **Project Wiki (`wiki/`)** — the single source of truth (SSOT) for verified thresholds, architecture decisions, and known pitfalls.
4. **Historical logs / old scripts** — reference only; never override levels 1–3.

**Hard Prohibition**: Never invent extra forensic veto rules (such as sub-10ms phoneme-boundary overrides, rejecting natural vowel devoicing/vibrato, or self-imposed third-party policy locks) on top of official upstream tools without the user's explicit sign-off.

## 2. North Star Metric

Measure progress strictly by **net verified, clean singing duration exported via official DiffSinger tooling** (passing `check.py --complete --audio`, `quality_tail.py`, 4D stereo physical hard gates, and human spot-check)—**never** by the number of diagnostic scripts written, audit reports generated, or rounds elapsed.

## 3. Core Technical Invariants

1. **Single-step separation only**: Use `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (44.1 kHz). Zero legacy HTDemucs.
2. **Never destructively rewrite training WAVs**: Do **not** run De-Reverb or Karaoke separation models to overwrite training audio. Use `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` and `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` strictly as **read-only physical meters**.
3. **Real stereo metering required**: Always feed the **real stereo** BS-RoFormer vocal stem into stereo De-Reverb / Karaoke meters. Feeding duplicated mono `[x, x]` collapses stereo decorrelation readings to ~0% and hides studio plate reverb.
4. **Physical gates before AI/human review**: Never pass studio/cover/commercial audio on multimodal AI direct listening alone. Screen through **Human-Calibrated 4D Stereo Physical Hard Gates v2** (`results/physical_gates_v2_thresholds.json`) first.
5. **Preserve original lossless RMS**: Keep `level_normalized = false` during dataset assembly; monitor train-vs-validation median RMS gap instead of blindly normalizing mismatched acoustic domains.
6. **Zero leakage & atomic releases**: Enforce PCM16 SHA-256 deduplication, 0 interval overlap, and 7-way cross-split isolation (recording group / source ID / SHA / song group / aliases / title). Stage all changes before atomic swap and snapshot milestones read-only.
7. **Anti-cherry-picking human spot-check**: Always sort spot-check clips by **highest physical risk first** (`toolkit/spot_check_report.py`) so borderline failures surface immediately.

## 4. Anti-Stall & Anti-Hallucination Guardrails

- **Zero-progress circuit breaker**: If **2–3 consecutive rounds** yield `0` net verified seconds (or the same blocker recurs twice), **STOP immediately**. Do not keep tweaking scripts or writing extra reports—perform a root-cause audit against official upstream docs and report to the user.
- **No script/report sprawl**: Do not create per-round scripts (`alice_m3_focus.py`, `batch_99_audit.py`) or append-only diary logs. Maintain parameterized tools in `toolkit/` and overwrite current truth in `wiki/`.
- **Evidence-gated Wiki updates**: Every rule added to `wiki/decisions.md` or `wiki/pitfalls.md` must cite primary evidence (official docs, measured metrics JSON, or explicit user confirmation). Never write speculative self-restrictions into the Wiki.
- **Zero-secret hygiene**: Never commit `.env`, API keys, cookies, raw audio, model checkpoints, or personal filesystem paths.

## 5. Wiki Routing Table (Read `wiki/index.md` First)

| Need | Read First |
|---|---|
| Starting a new task or onboarding a new model/branch | `wiki/index.md` → `wiki/state.md` |
| Checking approved architecture & policy rules | `wiki/decisions.md` |
| Looking up exact 4D physical gate thresholds & official checks | `wiki/standards.md` |
| Avoiding known audio, dataset, and AI-agent traps | `wiki/pitfalls.md` |
| Building a new DiffSinger voicebank from scratch | `wiki/playbooks/new-voicebank-sop.md` |
| Running portable separation / metering / spot-check / audit CLIs | `toolkit/README.md` |
