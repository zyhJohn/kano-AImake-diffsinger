# Current Milestone Snapshot — Batch 12 Clean Verified (1.6h Corpus)

> **Status**: Dataset sealed & **DiffSinger v1 Voicebank trained, verified, and exported to OpenUtau ONNX** (`Batch 12 Clean Verified` → `DiffSinger_ja_v1`, 2026-12-20).  
> **Scope**: Sanitized aggregate metrics only (zero raw audio or copyrighted source files included in this repository). Machine-readable snapshot: [`results/batch_12_clean_milestone_summary.json`](../results/batch_12_clean_milestone_summary.json).

---

## 1. Corpus Scale & Milestone Comparison

| Metric | Batch 11 Milestone #1 (Pure Live) | **Batch 12 Clean Verified (Current Train)** | **Frozen Pure-Live Validation** | Combined Verified Corpus |
|---|---:|---:|---:|---:|
| **Valid Clips** | 500 | **510** (`+10` approved, `180` purged) | **44** (permanently frozen) | **554** (100% unique PCM16 SHA-256) |
| **Net Duration** | `5,648.318s` (`94.14 min`) | **`5,760.528s` (`96.01 min` / `1.60 h`)** | **`503.440s` (`8.39 min`)** | **`6,263.968s` (`104.40 min` / `1.74 h`)** |
| **Audio Format** | 44.1 kHz / Mono / PCM16 WAV | 44.1 kHz / Mono / PCM16 WAV | 44.1 kHz / Mono / PCM16 WAV | Raw lossless RMS (`level_normalized = false`) |
| **Separation** | 100% Single-Step BS-RoFormer | **100% Single-Step BS-RoFormer** (`510/510`) | **100% Single-Step BS-RoFormer** (`44/44`) | `0` HTDemucs / `0` destructive Karaoke / `0` destructive De-Reverb |
| **Source Domains** | 14 pure live / acoustic groups | **500 pure live + 10 human-ear-approved ultra-dry YT solo covers** | **2 dedicated pure-live groups** | **`0` commercial / studio CD clips** (`0/100` survived physical + ear screening) |
| **Official MakeDiffSinger** | `0 errors / 0 skips` | **`0 errors / 0 skips`** (`min_agreement = 0.967049`) | **`0 errors / 0 skips`** (`min_agreement = 0.982737`) | Dual independent `export_diffsinger.py` byte-identical |
| **Cross-Split Leakage** | 7-way empty | **7-way empty + `0` frozen validation title hits** | Zero overlap with train | `0` duplicate PCM16 / `0` interval overlap |

---

## 2. Acoustic & RMS Consistency (`level_normalized = false`)

| Domain Group | Clips | Duration (s) | Clip-Median RMS (dBFS) | P10–P90 RMS (dBFS) | Sample-Weighted RMS (dBFS) | Delta vs Frozen Val Median |
|---|---:|---:|---:|---|---:|---:|
| Pure Live Train (`pure_live`) | 500 | 5,648.318 | **-25.95** | -31.61 ~ -21.06 | -24.20 | `+0.06 dB` |
| Frozen Pure Live Val (`pure_live`) | 44 | 503.440 | **-26.01** | -32.72 ~ -22.96 | -25.68 | `0.00 dB` |
| Approved Ultra-Dry YT Solo (`yt_solo_cover`) | 10 | 112.210 | **-19.45** | -21.60 ~ -17.49 | -19.02 | `+6.56 dB` |
| **All Train Combined (`510` clips)** | **510** | **5,760.528** | **-25.89** | **-31.55 ~ -20.95** | **-24.01** | **`+0.12 dB`** |

> **Key Takeaway**: Earlier in Batch 05, pairing a commercial-CD validation set against a live-stream training set created a **`+7.40 dB`** median RMS mismatch. Replacing validation with dedicated pure-live sessions reduced the train/val median gap to **`+0.12 dB`** while keeping 100% authentic unnormalized vocal dynamics.

---

## 3. Pitch Range & Japanese Phoneme Coverage

### Pitch Coverage (`note_seq` & Praat AC F0-supported)

| Split | Effective Praat-Supported Span | F0 P01–P99 (Hz) | `<C4` (strict / zone) | `C4–<G4` | `G4–<C5` | `C5–F5` | `>F5` (strict / Praat-supported) |
|---|---|---|---:|---:|---:|---:|---:|
| **Train (510)** | **G3–A5** (`196.0–880.0 Hz`) | `220.5–626.9 Hz` (`A3–D#5`) | `402.10s` / `335.90s` (`7.28%`) | `2,236.37s` (`48.47%`) | `1,601.59s` (`34.71%`) | `425.73s` (`9.23%`) | **`19.67s` / `13.45s`** (`≥F#5: 9.17s`) |
| **Val (44)** | **G#3–E5** (`207.7–659.3 Hz`) | `225.3–583.6 Hz` (`A3–D5`) | `20.14s` / `16.73s` (`4.18%`) | `223.70s` (`55.90%`) | `146.79s` (`36.68%`) | `12.94s` (`3.23%`) | `0.00s` / `0.01s` |

### Phoneme Inventory (39-Phone Japanese Dictionary)

- **Train coverage**: **32 / 39** non-zero phonemes.
  - Rare observed phonemes (`<20` occurrences): `by: 1`, `my: 1`, `gy: 2`, `ry: 6`, `hy: 8`.
  - Honestly recorded zero-count phonemes (`7`): `dy`, `gw`, `kw`, `ny`, `py`, `ty`, `v` (never faked—e.g., a bilabial `b` pronunciation was explicitly corrected from `v` to `b` rather than inflated to pad coverage).
- **Validation coverage**: **27 / 39** non-zero phonemes (`by: 1`).

---

## 4. Cost & Iteration Evolution Summary

| Phase | Pipeline Pattern | Net Duration Gained | External Paid API Cost | Key Lesson |
|---|---|---:|---:|---|
| Early `M001–M122` (122 rounds) | Legacy Demucs + custom 10ms forensic veto + unsupervised loops | `6.87s` (`85` rounds of `0s`) | ~$11.14 | Never override official MakeDiffSinger with invented sub-frame vetoes; add a zero-progress circuit breaker. |
| `Batch 01–10` | Single-step BS-RoFormer + official MakeDiffSinger GPU + Gemini cloud listening | `~90.4 min` | ~$13.55 | Switching to BS-RoFormer + official GPU pipeline raised yield by an order of magnitude. |
| `Batch 11–12 Clean` | Pure-live consolidation + **4D Stereo Physical Hard Gates v2** + risk-sorted human ear spot-check | **Final `96.01 min` train + `8.39 min` val** | **`$0.00`** | Physical stereo gates + human spot-check beat paid cloud AI listening on studio reverb, harmonies, and hard cuts at zero API cost. |

---

## 5. DiffSinger v1 Training & OpenUtau ONNX Delivery

| Component | Experiment | Selected Step | Measured Unseen-Val Metrics (44 Frozen Pure-Live Clips) |
|---|---|---:|---|
| **Acoustic** | `acoustic_v1` | **`50,000`** | Lowest MCD (`1.32698`), tied-lowest Mel-L1 (`0.85296`); Rectified Flow + Shallow Diffusion (`max_depth=0.6`) + LYNXNet2 (`69.1M`), exposed `GENC` (`[-5, +5]`) & `VELC` (`[0.5, 2.0]`) |
| **Pitch + Variance** | `pitch_var_v1` | **`40,000`** | User-ear confirmed smoother glides + best across all 44 val clips: `pitch_acc(±50c)=76.83%`, `pitch_R2=0.9113`, `pitch_MAE=45.27c`, `pitch_RMSE=107.62c`, `voicing_corr=0.637` (`-0.03 dB` bias), `breath_corr=0.589`, `tension_R2=0.411` (`r=0.656`) |
| **Duration** | `dur_v1` | **`25,000`** | `rhythm_corr=1.0000`, best `reg_MAE=15.25 ms` (~1.3 hop frames), best `raw_RMSE=23.57 ms`, `dur_type: rel` (Attention Relative Duration) |
| **Vocoder** | `pc_nsf_hifigan_2025.02` | Official | 44.1 kHz, hop 512, 128-bin Slaney mel, `pitch_controllable=true`, bundled inside `dsvocoder/` |

- **End-to-End Pure-ONNX Verification**: All 8 exported `.onnx` files (7 unique models across `dsdur/`, `dspitch/`, `dsvariance/`, `acoustic_v1.onnx`, `dsvocoder/`) passed end-to-end `onnxruntime` CPU inference from bare MIDI (`Val #1: 8.8s CPU / 10.86s audio`, `Val #4: 11.7s CPU / 13.04s audio`, `Mel-L1 vs GT = 1.3264`, `RMS = -27.78 dB`, `0` NaN/Inf/clipping).
- **Key Lesson on Rectified Flow Checkpoint Selection**: Never pick checkpoints purely by Rectified Flow velocity MSE valley (`10k–15k`); both Acoustic (`50k` vs `10k`) and Pitch/Variance (`40k` vs `10k`) improved substantially on real synthesized validation metrics and human ear tests well past the velocity-MSE minimum.
