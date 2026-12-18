# Architecture & Policy Decision Records (ADR)

> Every rule below is grounded in measured evidence from building a 1.6-hour DiffSinger voicebank. New decisions require primary evidence or explicit user confirmation before entering this ledger.

---

## ADR-01: Official MakeDiffSinger CLI Is the Sole Annotation & Structural Authority

- **Decision**: Use official MakeDiffSinger (`run_pipeline.py` → `check.py --complete --audio` → `quality_tail.py` → `export_diffsinger.py`) on GPU as the sole authority for forced alignment, breath/note labeling, and structural integrity.
- **Rejected Alternative**: Writing a custom post-alignment "10ms forensic verifier" (`current_acceptance.py`) rejecting natural Japanese vowel devoicing (`し/す/き/く`), pitch vibrato/slides, and 10ms release ambiguity.
- **Evidence**: The custom forensic filter caused **85 consecutive rounds (`M038–M122`) with `0.00s` net gain**. Switching back to the official MakeDiffSinger GPU pipeline compiled 139 verified clips in **82 seconds** on an RTX 4060 with `0` errors and `0` skips.

## ADR-02: Single-Step BS-RoFormer Vocal Separation Only (`0` Legacy HTDemucs)

- **Decision**: Separate vocals exclusively with single-step `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (44.1 kHz, retaining stereo stems for metering and exporting mono WAVs for training).
- **Rejected Alternative**: 2022-era HTDemucs (`demucs`) or mixing HTDemucs and BS-RoFormer clips in the same training set.
- **Evidence**: HTDemucs introduced metallic/watery artifacts and accompaniment bleed that crushed usable clip yield to ~1%. All 114 legacy HTDemucs clips were retired in Batch 04; final Batch 12 Clean is **554 / 554 (100%) single-step BS-RoFormer**.

## ADR-03: Never Destructively Rewrite Training WAVs with Karaoke or De-Reverb Models

- **Decision**: Keep training WAVs as **unmodified single-step BS-RoFormer outputs**. Run `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` and `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt` **strictly as read-only physical meters** to measure residual energy and reject wet/harmony clips.
- **Rejected Alternative**: Chaining `BS-RoFormer -> Karaoke -> De-Reverb` to "salvage" wet or harmony-contaminated studio tracks.
- **Evidence**: Destructive multi-stage separation erodes high-frequency vocal timbre, natural breath tails, and formant continuity, causing DiffSinger to learn robotic/phasey vocal artifacts. Rejecting wet/harmony clips instead of scrubbing them produces dramatically cleaner voicebanks.

## ADR-04: Stereo Physical Meters Must Receive Real Stereo Stems (Never Duplicated Mono)

- **Decision**: Preserve the 2-channel stereo BS-RoFormer vocal stem alongside each clip's sample range and pass **real stereo `(2, N)`** audio to `dereverb_mel_band_roformer` and `karaoke_roformer`.
- **Rejected Alternative**: Running stereo De-Reverb / Karaoke meters on mono training WAVs duplicated as `[x, x]`.
- **Evidence**: In Batch 12 physical calibration, feeding duplicated mono `[x, x]` into `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` collapsed wet-reverb readings to ~0% because the model relies on L/R channel decorrelation to detect plate/hall reverb. Switching to real stereo raised single-metric ROC-AUC on the 22-clip human-ear benchmark to **`0.8718`** (`dereverb_peak_500ms_pct`) and **`0.8376`** (`dereverb_wet_energy_pct`).

## ADR-05: Preserve Original Lossless RMS (`level_normalized = false`)

- **Decision**: Do not apply per-clip loudness/peak normalization to training or validation WAVs. Instead, track per-domain RMS distributions and require acoustic domain consistency between training and validation.
- **Rejected Alternative**: Applying LUFS/RMS normalization to force loud commercial studio masters and quiet close-mic live streams to match numerically.
- **Evidence**: Loudness normalization masks compression/mastering differences while inflating noise floors on quiet breaths. Matching acoustic domains (pure live vs pure live) naturally brought train-vs-validation clip-median RMS delta from **`+7.40 dB`** (Batch 05) down to **`+0.12 dB`** (Batch 12 Clean) with zero artificial gain distortion.

## ADR-06: Permanently Frozen Pure-Live Validation Set + 7-Way Anti-Leakage

- **Decision**: Dedicate specific pure-live sessions exclusively to a permanently frozen validation set (`44` clips / `8.39 min`), and verify 7 empty cross-split intersections (`recording_group`, `source_id`, `source_sha256`, `song_group`, `song_group_aliases`, `source_id_aliases`, `title_aliases`) plus `0` frozen-validation song title hits in train.
- **Rejected Alternative**: Random clip-level train/val splitting or using commercial CD tracks as validation for a live-stream training set.
- **Evidence**: Random splits leak identical room/mic acoustics and same-song phrasing into validation, making validation loss artificially optimistic.

## ADR-07: Never Trust Multimodal AI Direct Listening Alone for Studio/Cover Sources

- **Decision**: For any studio, commercial, or mixed cover source, **front-load Human-Calibrated 4D Stereo Physical Hard Gates v2** before any AI transcript check or human listening. Prioritize dry close-mic live/acapella/guitar streams over commercial releases.
- **Rejected Alternative**: Passing 190 studio/cover clips through two tiers of multimodal AI direct audio listening.
- **Evidence**: In Batch 12, two-stage AI direct listening passed 190 studio/cover clips; human ear audit + 4D physical rescreening revealed **180 / 190 were defective** (including **0 / 100 commercial/doujin CD clips surviving**), proving AI listening has systematic blind spots for stereo plate reverb tails, low-level wide-panned harmonies, heavy studio EQ, and 15ms edge hard cuts.

## ADR-08: Risk-Sorted Anti-Cherry-Picking Human Spot-Check

- **Decision**: Generate local interactive HTML spot-check pages sorted in **descending order of physical risk score** (clips closest to any hard-gate threshold appear #1), rather than picking "median/representative" clips.
- **Rejected Alternative**: Showing random or median clips to the human reviewer.
- **Evidence**: In the Batch 12 26-clip rescreen, sorting strictly by physical risk produced a razor-sharp human-ear cut directly between **#15 (`risk = 0.883`, REJECT)** and **#16 (`risk = 0.852`, PASS)**, enabling exact empirical calibration of Physical Hard Gates v2.

## ADR-09: Atomic Release Swaps + Immutable Read-Only Milestone Snapshots

- **Decision**: Assemble every dataset update in an isolated staging area, run full post-stage verification, swap into production atomically, re-verify in place, and snapshot milestones with read-only permissions (`0444`) plus a complete `SHA256_MANIFEST.json`.
- **Rejected Alternative**: Editing `delivery/` files in place without snapshots.
- **Evidence**: When Batch 12 hybrid (`690` clips) failed human ear verification, immutable `archive/batch_11_live_ultra_dry_milestone/` enabled instant byte-exact rollback and clean republication (`500` B11 + `10` verified B12 = `510` clips) with `0` residue from the 180 purged clips.
