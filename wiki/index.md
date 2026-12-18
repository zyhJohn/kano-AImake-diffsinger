# Project Wiki Index

> **Single Source of Truth (SSOT)**: This Wiki replaces scattered per-round logs and reports. Pages are **overwritten in place** whenever verified facts change; historical snapshots live in Git history.

## Reading Routes by Goal

- **I just cloned this repo and want to train my own DiffSinger voicebank**:
  1. [Top 12 Pitfalls to Avoid](pitfalls.md)
  2. [End-to-End New Voicebank SOP](playbooks/new-voicebank-sop.md)
  3. [Technical Standards & 4D Physical Hard Gates v2](standards.md)
  4. [Portable Toolkit CLI Reference](../toolkit/README.md)
- **I want to see the 1.6-hour verified corpus benchmark & calibration data**:
  1. [Current Milestone Snapshot (1.6h Clean Verified)](state.md)
  2. [Sanitized Milestone Summary JSON](../results/batch_12_clean_milestone_summary.json)
  3. [22-Clip Human-Ear Calibration Benchmark JSON](../results/batch_12_physical_calibration_22.json)
- **I am an AI coding agent picking up a new requirement or branch**:
  1. [AGENTS.md Constitution](../AGENTS.md)
  2. [Current Milestone Snapshot](state.md)
  3. [Architecture & Policy Decision Records (ADR)](decisions.md)

## Complete Page Directory

| Page | Purpose | Update Policy |
|---|---|---|
| [`state.md`](state.md) | Latest verified 1.6h (`96.01 min train + 8.39 min frozen val`) dataset metrics, domain RMS, pitch/phoneme coverage, and integrity audit. | Overwrite in place on each verified release (keep ≤150 lines). |
| [`decisions.md`](decisions.md) | Architecture Decision Records (ADR-01 to ADR-09) capturing *why* each technical & workflow rule exists, with rejected alternatives. | Append/supersede only with primary evidence or user sign-off. |
| [`standards.md`](standards.md) | Exact separation models, official MakeDiffSinger validation gates, 4D Stereo Physical Hard Gates v1/v2 thresholds, and 7-way anti-leakage rules. | Overwrite when thresholds are recalibrated on human-verified data. |
| [`pitfalls.md`](pitfalls.md) | 12 real, quantified traps across Audio/DSP, Annotation/QC, and AI-Agent workflows—and the exact rules that prevent each one. | Add only battle-tested failures with measured root causes. |
| [`playbooks/new-voicebank-sop.md`](playbooks/new-voicebank-sop.md) | Step-by-step reproducible guide to build a clean, ultra-dry DiffSinger dataset for **any singer** on a consumer GPU (e.g., RTX 4060 8 GB) at `$0` API cost. | Update whenever CLI flags or upstream MakeDiffSinger commands change. |

## Scope & Privacy Notice

This public repository shares **methodology, verified aggregate metrics, calibration benchmarks, agent governance rules, and reusable local DSP/audit scripts**. It intentionally excludes all API keys, personal filesystem paths, raw recordings, separated audio WAVs, and pretrained model weight files.
