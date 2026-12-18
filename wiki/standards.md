# Technical Standards & Quality Gates

> Machine-readable v2 threshold config: [`results/physical_gates_v2_thresholds.json`](../results/physical_gates_v2_thresholds.json)  
> 22-clip human-ear benchmark: [`results/batch_12_physical_calibration_22.json`](../results/batch_12_physical_calibration_22.json)

---

## 1. Audio & Separation Specification

| Item | Production Standard | Rationale |
|---|---|---|
| **Training WAV** | `44,100 Hz`, Mono (`1 ch`), PCM16 `.wav` | Official DiffSinger / MakeDiffSinger acoustic standard |
| **Metering Stem** | `44,100 Hz`, **Real Stereo (`2 ch`)** BS-RoFormer vocal stem | Mandatory for L/R decorrelation in stereo De-Reverb & Karaoke meters |
| **Vocal Separator** | `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (`audio-separator`) | Single-step lossless extraction; zero legacy HTDemucs |
| **Post-Processing** | **NONE** (`level_normalized = false`, no De-Reverb/Karaoke rewrite) | Prevents formant damage, phase smearing, and noise-floor inflation |
| **Clip Length** | Natural complete musical phrases (typically `5–15 s`) | Preserves breath/tail continuity and DiffSinger context |

---

## 2. Human-Calibrated 4D Stereo Physical Hard Gates (v2)

All 4 gates run **read-only** (`$0.00` external API cost) and **never modify training WAVs**. Gates A and B **must** take the **real stereo** BS-RoFormer vocal slice (`(2, N)` float32); Gates C and D run on the mono clip + forced-alignment `.TextGrid`.

### Read-Only Metering Models

- **Gate A (Stereo De-Reverb Meter)**: `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`
- **Gate B (Stereo Karaoke Meter)**: `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`
- **Gate C (Timbre Deviation Meter)**: Voiced-region MFCC 1–20 (excluding `C0` loudness) Mahalanobis distance against your singer's verified dry anchor centroid (recommended: `30–50+` clean dry clips; calibrated here on `500` pure-live clips), plus spectral tilt (`4–10 kHz` vs `1–4 kHz`), low-band ratio (`100–350 Hz` vs `350–2000 Hz`), and Praat autocorrelation HNR.
- **Gate D (Waveform & Boundary Meter)**: Inter-phrase `SP` pause SNR, post-vowel `150 ms` decay (`100–200 ms` window relative to preceding vowel), and outer `15 ms` head & tail silence margins relative to clip RMS.

### Threshold Comparison: Anchor Reference vs v1 Calibration vs v2 Production Hard Gates

| Gate | Metric | Pure-Live Anchor P50 | Pure-Live Anchor P90 / P10 | Pure-Live Anchor P95 / P05 | 22-Clip Human ROC-AUC | v1 Initial Gate | **v2 Production Hard Gate** | Defect Caught |
|---|---|---:|---:|---:|---:|---|---|---|
| **A** | `dereverb_wet_energy_pct` (stereo) | `0.00%` | P90 `0.96%` | P95 `1.30%` | **0.8376** | `<= 1.35%` | **`<= 1.02%`** | Plate / hall / room reverb energy |
| **A** | `dereverb_peak_500ms_pct` (stereo) | `0.18%` | P90 `21.39%` | P95 `39.00%` | **0.8718** | `<= 26.0%` | **`<= 8.0%`** | Local wet reverb burst / tail |
| **A** | `dereverb_post_vowel_ratio_db` | `-56.8 dB` | P90 `-26.6 dB` | P95 `-24.8 dB` | **0.8295** | `<= -23.5 dB` | **`<= -27.5 dB`** | `50–250 ms` post-vowel reverb tail |
| **B** | `karaoke_stereo_backing_energy_pct` | `0.01%` | P90 `3.19%` | P95 `9.84%` | `0.5983` | `<= 1.50%` | **`<= 0.10%`** | Backing vocal / harmony bleed |
| **B** | `side_to_mid_db` (`S=(L-R)/2`, `M=(L+R)/2`) | `-47.5 dB` | P90 `-21.7 dB` | P95 `-20.3 dB` | **0.8291** | `<= -19.5 dB` | **`<= -21.0 dB`** | Wide-panned doubles / stereo wet fx |
| **C** | `timbre_mahalanobis` (MFCC 1–20, no `C0`) | `4.20` | P90 `5.62` | P95 `6.59` | `0.5128` | `<= 6.20` | **`<= 4.80`** | Heavy studio EQ / pitch-filter timbre drift |
| **C** | `abs(spec_tilt_z)` / `abs(spec_low_z)` | `0.0` | — | — | — | `<= 2.5 / <= 3.0` | **`<= 2.5 / <= 3.0`** | Bright/tinny or muffled spectral skew |
| **D** | `pause_snr_db` (`clip_rms - sp_floor`) | `47.3 dB` | P10 `35.3 dB` | P05 `32.3 dB` | **0.8376** | `>= 25.0 dB` | **`>= 33.0 dB`** | High noise floor / bleed during `SP` |
| **D** | `drop150_med_db` (vowel → `100–200ms` drop) | `24.8 dB` | P10 `16.5 dB` | P05 `15.8 dB` | `0.6364` | `>= 16.0 dB` | **`>= 18.0 dB`** | Sluggish decay (reverb / sustain bleed) |
| **D** | `head_margin_db` & `tail_margin_db` (`15 ms`) | `55.9 / 54.6 dB` | P10 `31.0 / 32.1 dB` | P05 `27.0 / 29.2 dB` | `0.7179 / 0.7094` | `>= 25.0 / 25.0 dB` | **`>= 29.0 / 29.0 dB`** | Millisecond hard-cut clip boundaries |

> **Adapting to Your Own Singer**: Gates A, B, and D transfer almost directly across singers and languages (Japanese/Chinese/English). For **Gate C**, always fit the MFCC 1–20 centroid (`mu`, `inv_cov`, `tilt_mu/sd`, `low_mu/sd`) on `30–50+` verified dry solo clips of **your target singer**—never reuse another singer's MFCC centroid!

---

## 3. Official MakeDiffSinger Structural & Alignment Gates

Every published split (`train` and `validation`) must pass **all** of the following official upstream checks:

1. **`run_pipeline.py` (GPU)**: Forced alignment (TIFA), breath/voicing detection (VED), and note segmentation (GAME).
2. **`check.py --complete --audio`**: Strictly `0 errors` across all clips (`transcriptions.csv`, `.TextGrid`, `.wav` duration/format sync).
3. **`quality_tail.py`**: Strictly `0 skips` (zero skipped words/phonemes); inspect the lowest-agreement tail (`agreement` outliers) and either fix transcript reading or drop defective clips.
4. **Dual independent `export_diffsinger.py`**: Two fresh exports must produce byte-identical 7-column `transcriptions.csv` (`name, ph_seq, ph_dur, ph_num, note_seq, note_dur, note_slur`).

---

## 4. Dataset Integrity & Anti-Leakage Matrix

| Check | Requirement | Enforcement Tool |
|---|---|---|
| **PCM16 SHA-256 Deduplication** | `0` duplicate WAV payloads across entire corpus | `toolkit/corpus_audit.py` |
| **Interval Overlap** | `0` overlapping sample intervals within any source recording | `toolkit/corpus_audit.py` |
| **7-Way Cross-Split Isolation** | Empty intersection between `train` and `validation` across: `recording_group`, `source_id`, `source_sha256`, `song_group`, `song_group_aliases`, `source_id_aliases`, `title_aliases` | `toolkit/corpus_audit.py` |
| **Frozen Validation Guard** | `0` frozen-validation song titles appearing in `train` | `toolkit/corpus_audit.py` |
| **RMS Consistency Audit** | Report raw clip-median & sample-weighted RMS per domain (`level_normalized = false`); warn if `|val_median - train_median| > 3.0 dB` | `toolkit/corpus_audit.py` |
| **Risk-Sorted Spot-Check** | Sort survivors descending by `risk_score = 0.65 * max_ratio + 0.35 * mean(top3_ratios)` before human listening | `toolkit/spot_check_report.py` |
