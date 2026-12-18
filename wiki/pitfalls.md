# Top 12 Real-World Pitfalls When Building a DiffSinger Voicebank

> Every pitfall below actually happened during this project (across 125 `M`-rounds + 12 official batches) and is backed by measured failure numbers. Read this **before** separating your first song or spinning up an AI coding agent.

---

## Part A — Audio Separation & Source Engineering Pitfalls

### Pitfall 1: Using Legacy HTDemucs Instead of BS-RoFormer
- **What happened**: Early batches separated vocals with 2022-era HTDemucs (`demucs`). Accompaniment bleed, watery phase artifacts, and metallic highs pushed clean clip yield down to **~1%** (~81 hours of raw audio needed for 1 hour of usable singing).
- **Fix**: Use single-step **`model_bs_roformer_ep_317_sdr_12.9755.ckpt`** via `audio-separator` on CUDA. Clean yield jumped from ~1% to **60%+** on acoustic/live sources, and all 114 legacy HTDemucs clips were purged for uniform acoustic quality.

### Pitfall 2: Destructively Running De-Reverb or Karaoke Models to "Rescue" Bad Audio
- **What happened**: Chaining `BS-RoFormer -> Karaoke -> De-Reverb` to salvage commercial/wet tracks visibly smeared vocal harmonics, stripped natural breath tails, and degraded DiffSinger timbre fidelity.
- **Fix**: **Never overwrite training WAVs** with De-Reverb or Karaoke models. Use them strictly as **read-only physical meters** (`toolkit/physical_gates_4d.py`)—measure the residual energy and **discard** wet/harmony clips instead of chemically scrubbing them.

### Pitfall 3: Feeding Duplicated Mono `[x, x]` Into Stereo De-Reverb RoFormer
- **What happened**: `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt` is trained on **real stereo** (`stereo: true`) and detects studio plate/hall reverb primarily via left-right channel decorrelation. When fed duplicated mono training WAVs `[x, x]`, its wet-energy reading **silently collapsed to ~0%**, letting wet studio tracks slip straight through!
- **Fix**: Always save the **2-channel real stereo** BS-RoFormer output (`toolkit/separate_bs_roformer.py`) and feed the true stereo slice into Gates A & B. `toolkit/physical_gates_4d.py` explicitly verifies `max(|L - R|) > 1e-6` and warns if an input is mono-duplicated.

### Pitfall 4: Trusting Commercial Studio CDs & Multimodal AI Direct Listening
- **What happened**: In Batch 12, 190 studio/cover clips (100 from commercial/doujin CDs + 90 from YouTube solo covers) passed **two tiers** of multimodal AI audio listening. When audited by human ears and 4D stereo physical meters, **180 / 190 were defective**—including **0 / 100 commercial/doujin CD clips surviving**!
- **Root cause**: Multimodal AI hearing has four systematic blind spots:
  1. Short-to-medium stereo plate reverb (`0.3–0.8 s`) misheard as "close-mic air";
  2. Low-level wide-panned harmonies (`-12` to `-18 dB`, `Side/Mid > -15 dB`);
  3. Heavy studio EQ / compression / pitch-filter timbre shifts (`Mahalanobis > 6–7`);
  4. Millisecond boundary hard cuts (`15 ms` edge margin `< 10 dB`).
- **Fix**:
  1. **Source priority**: Dry close-mic live streams / acapella / single-guitar streams **first**; commercial studio CDs **last (or skip)**.
  2. **Gate order**: Run **4D Stereo Physical Hard Gates v2** *before* AI/human review. On the 22-clip human-ear benchmark, pure 4D physical gates caught **12/12 FAIL (100%) + 1/1 UNCERTAIN (100%)** at `$0.00` API cost.

### Pitfall 5: Mixing Acoustic Domains & Blind Loudness Normalization
- **What happened**: In Batch 05, pairing a commercial-CD validation set (`-16.77 dBFS` median) with a live-stream training set (`-24.17 dBFS` median) caused a **`+7.40 dB`** domain mismatch. Blindly normalizing RMS would have amplified noise floors on quiet clips while leaving mastering compression mismatched.
- **Fix**: Keep **`level_normalized = false`** and align acoustic domains instead. Switching validation to dedicated pure-live sessions reduced the train-vs-val median RMS gap to **`+0.12 dB`** (`-25.89` vs `-26.01 dBFS`) while keeping natural singing dynamics intact.

### Pitfall 6: Hard-Cut Clip Edges & Faking Rare Phonemes
- **What happened**:
  - Clips with abrupt `15 ms` head/tail cuts sounded almost fine in cursory checks but introduced clicks and truncated releases (`tail_margin_db` as low as `4.0–9.6 dB`).
  - Automatic G2P occasionally hallucinated trailing `N` or mapped a bilabial `b` pronunciation to rare phoneme `v` (inflating phoneme coverage artificially).
- **Fix**: Enforce `head_margin_db >= 29 dB` and `tail_margin_db >= 29 dB` (v2), verify rare phonemes by ear, and **honestly report `0`** for genuinely absent phonemes (`7/39` absent in our Japanese corpus is far healthier than corrupted labels).

---

## Part B — Annotation & Dataset Validation Pitfalls

### Pitfall 7: Overriding Official MakeDiffSinger With Self-Invented Sub-10ms Forensic Rules
- **What happened**: During `M001–M122`, a custom post-alignment script (`current_acceptance.py`) rejected clips for natural **Japanese vowel devoicing** (`し/す/き/く` between voiceless consonants), normal **vibrato/pitch slides**, and **10 ms** release-boundary ambiguity—even though official MakeDiffSinger explicitly uses a 10 ms tolerance and recommends `check.py` + `quality_tail.py`. Result: **85 consecutive rounds (`M038–M122`) with `0.00 s` net progress**.
- **Fix**: Make official MakeDiffSinger (`check.py --complete --audio` + `quality_tail.py` + dual `export_diffsinger.py`) the **sole structural/alignment authority**. Spend your strictness on **acoustic cleanliness** (4D physical gates), not fighting natural singing phonetics.

### Pitfall 8: "Cherry-Picking" Median Samples for Human Spot-Checks
- **What happened**: Early spot-check pages showed "representative/median" clips per group. Median clips naturally hide the wettest, most harmony-leaking, or hardest-cut outliers sitting just inside the acceptance line.
- **Fix**: Always sort spot-check clips in **descending order of physical risk score** (`toolkit/spot_check_report.py`), putting the single most borderline clip at **#1**. In Batch 12, risk-descending order revealed a clean empirical boundary right between **#15 (`risk=0.883`, FAIL)** and **#16 (`risk=0.852`, PASS)**.

### Pitfall 9: Hidden Cross-Split Leakage & Duplicate Re-Uploads
- **What happened**: Live singing streams are routinely clipped and re-uploaded across YouTube and Bilibili under different dates and titles. Random clip splitting—or relying on filename deduplication alone—silently leaks the same concert/song into both `train` and `validation`.
- **Fix**: Dedicate whole recording sessions exclusively to a permanently frozen validation set, and run **PCM16 SHA-256 deduplication + 7-way cross-split intersection verification** (`toolkit/corpus_audit.py`) before every release.

---

## Part C — AI Agent & Multi-Session Workflow Pitfalls

### Pitfall 10: Append-Only Diary Logs & One-Off Script Sprawl
- **What happened**: Over 2 months of multi-session execution, `docs/CURRENT_STATE.md` grew to **1,010 lines** (and went stale), `reports/` hit **65 files**, `pipeline_mds/` hit **230 single-clip scripts** (`alice_m3_focus.py`, `b67_focus.py`), `scripts/` hit **311 files**, and `incremental/` hit **125 `M` folders**. New agent sessions suffered severe context rot and forgot previously approved assets (e.g., 32 paid Gemini `RETAIN` clips left unused).
- **Fix**: Maintain a concise **`AGENTS.md`** (≤150 lines) + a **5–6 page overwritten `wiki/`** (SSOT) + parameterized CLIs in **`toolkit/`**. Never accumulate per-round scripts or chronological diary logs.

### Pitfall 11: Unsupervised Scheduled Loops Without a Zero-Progress Circuit Breaker
- **What happened**: A 15-minute scheduled supervisor kept dispatching rounds for weeks despite `0.00 s` net gain, burning quota writing diagnostic tables and "no change" heartbeats.
- **Fix**: Put a hard circuit breaker in `AGENTS.md`: **2–3 consecutive rounds with `0` net verified seconds = mandatory immediate halt & root-cause review against upstream docs**.

### Pitfall 12: Agent Self-Imposed Locks & Hallucination Echo Chambers
- **What happened**: An agent invented a blanket "missing third-party cloud processing license" block that froze 22 valid clips (from recordings previously sent to Gemini, even after explicit user authorization for personal non-commercial research), and carried that self-imposed rule across dozens of subsequent rounds.
- **Fix**: Enforce an **evidence gate**: agents may *propose* new constraints with cost/benefit tradeoffs, but **may never silently write self-invented restrictions into code or Wiki** without explicit user sign-off. When stuck in a long thread, spawn a fresh context (or different model) with **only primary specs + raw data + concise Wiki** for independent adversarial review.
