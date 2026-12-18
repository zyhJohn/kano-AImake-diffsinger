# Playbook: Building Your Own Clean DiffSinger Voicebank From Scratch

> Use this step-by-step SOP to build a clean, ultra-dry DiffSinger dataset for **any singer and any language** (Japanese / Chinese / English) on a single consumer GPU (e.g., 8 GB VRAM RTX 4060) at **`$0` external API cost**.

---

## Step 0: Source Selection Priority (Highest ROI First)

Before writing a single line of code, rank your raw audio sources by **acoustic dryness**, not popularity:

1. **Dry close-mic acapella / live singing streams / solo acoustic guitar or piano streams** (Highest yield: `40–70%`, minimal reverb, no studio doubles).
2. **Simple single-instrument live performances** (check hall reverb early with 3–5 probe clips).
3. **Solo studio covers with light production** (must pass 4D Stereo Physical Hard Gates v2; expect `5–15%` yield).
4. **Commercial CDs / heavily produced MVs / multi-singer collabs** (**Skip or last resort**—in our Batch 12 audit, **`0 / 100`** commercial/doujin CD clips survived ultra-dry physical + human-ear screening).

**Session Split Rule**: Immediately set aside **1–2 clean, dry live sessions** (`~5–10 min` expected yield) exclusively for your **permanently frozen validation set**. Never put songs or recordings from those sessions into `train`.

---

## Step 1: Set Up Two Clean Local Environments

Keeping vocal separation and MakeDiffSinger in separate virtualenvs avoids PyTorch / dependency conflicts:

1. **Official MakeDiffSinger** (alignment, breath, notes, quality check, DiffSinger export):
   - Follow the official upstream MakeDiffSinger installation guide (`run_pipeline.py`, `check.py`, `quality_tail.py`, `export_diffsinger.py`).
2. **Separation & Physical Metering Environment (`toolkit`)**:
   ```bash
   python -m venv .venv_toolkit
   # Activate .venv_toolkit, install CUDA PyTorch matching your driver, then:
   pip install -r toolkit/requirements-toolkit.txt
   ```
3. **Download the 3 Exact RoFormer Checkpoints** into a local `sep_models/` folder (never commit weights to Git):
   - Vocal separation: `model_bs_roformer_ep_317_sdr_12.9755.ckpt`
   - Read-only stereo De-Reverb meter: `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`
   - Read-only stereo Karaoke meter: `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`

---

## Step 2: Single-Step BS-RoFormer Separation (Retain Real Stereo!)

Run single-step vocal separation **only**—never chain Karaoke or De-Reverb as destructive audio processors:

```bash
python toolkit/separate_bs_roformer.py \
  --input-dir /path/to/raw_sources \
  --output-dir /path/to/separated \
  --model-dir /path/to/sep_models
```

This creates:
- `separated/stereo_vocals/<stem>.wav` — **44.1 kHz real stereo** (keep this for 4D physical metering!).
- `separated/mono_vocals/<stem>.wav` — **44.1 kHz mono PCM16, unnormalized** (for slicing & DiffSinger).

---

## Step 3: Slice Into Natural Phrases & Run Official MakeDiffSinger on GPU

1. Slice `mono_vocals/` into natural complete musical phrases (`~5–15 s`, leaving generous quiet lead/trail margins so outer `15 ms` stays clean). **Also save each clip's corresponding real stereo slice** (or record exact `[start_sample, end_sample]` into `stereo_vocals/`) so Gate A & Gate B read real stereo!
2. Prepare matching transcripts (UTF-8, verified against actual sung lyrics—watch for pronunciation overrides, laughter, MC talk, and mixed-language lines).
3. Run the **official MakeDiffSinger CLI** on GPU:
   - `run_pipeline.py` (TIFA alignment + VED breath + GAME notes)
   - `check.py --complete --audio` (must reach `0 errors`)
   - `quality_tail.py` (must reach `0 skips`; inspect lowest `agreement` tail)
   - `export_diffsinger.py` (outputs 7-column `transcriptions.csv` + `wavs/`)

> **Rule**: Do **not** reject clips for natural vowel devoicing, vibrato, or sub-10ms boundary ambiguity once official `check.py` and `quality_tail.py` pass cleanly.

---

## Step 4: Establish a Dry Anchor Set & Run 4D Stereo Physical Hard Gates (v2)

1. Pick **`30–50+` clips from your cleanest close-mic live/acapella session** and verify by ear that they are genuinely dry, solo, and clean. Put them in an `anchors/` folder (mono WAVs + `.TextGrid`).
2. Run **read-only 4D stereo physical metering** on every candidate batch:

```bash
python toolkit/physical_gates_4d.py \
  --clips-dir /path/to/candidate/wavs \
  --stereo-dir /path/to/candidate/stereo_wavs \
  --textgrid-dir /path/to/candidate/03-annotations \
  --anchor-dir /path/to/anchor_dry/wavs \
  --anchor-textgrid-dir /path/to/anchor_dry/03-annotations \
  --model-dir /path/to/sep_models \
  --thresholds results/physical_gates_v2_thresholds.json \
  --output /path/to/work/physical_metrics_4d.json
```

*(Need a fast CPU-only pre-filter before loading CUDA models? Add `--cpu-only` to run Gates C & D + stereo `side_to_mid_db` immediately.)*

Check the console summary:
- Verify **`real_stereo_ratio = 100%`** (if any clip reports `dereverb_real_stereo = false`, fix your stereo path before trusting Gate A!).
- Inspect per-gate rejection counts (`A / B / C / D`). If an entire song fails Gate A or Gate B on most clips, block the whole song rather than trying to cherry-pick 1–2 survivors from a wet mix.

---

## Step 5: Risk-Sorted Human Spot-Check (Anti-Cherry-Picking)

Never spot-check random or "average" clips. Generate a risk-descending interactive review page so the **most borderline surviving clip is always #1**:

```bash
python toolkit/spot_check_report.py \
  --metrics /path/to/work/physical_metrics_4d.json \
  --wav-dir /path/to/candidate/wavs \
  --output-dir /path/to/work/spot_check \
  --only-passed
```

Open `spot_check/spot_check.html` locally in your browser:
- Start listening from **#1 downward**. If clips #1–#10 fail your ear while #11+ pass cleanly, you immediately know the exact `risk_score` cutoff for your singer—tighten your threshold JSON accordingly!
- Export your `decisions.json` directly from the page and drop rejected clips (or drop the whole source song if systemic).

---

## Step 6: Run Final Corpus Audit & Atomic Release Before DiffSinger Training

Run the unified profiler & anti-leakage auditor on your staged `train/` and `validation/` splits:

```bash
python toolkit/corpus_audit.py \
  --train-csv /path/to/delivery/train/06-diffsinger/ja/transcriptions.csv \
  --train-wavs /path/to/delivery/train/06-diffsinger/ja/wavs \
  --val-csv /path/to/delivery/validation/06-diffsinger/ja/transcriptions.csv \
  --val-wavs /path/to/delivery/validation/06-diffsinger/ja/wavs \
  --provenance /path/to/delivery/provenance.json \
  --output /path/to/work/corpus_audit.json
```

Verify every green light before starting DiffSinger acoustic/variance training:
- `duplicate_pcm_count == 0`
- `cross_split_leakage == 0` (across all 7 identity fields)
- `|val_median_rms - train_median_rms| <= 3.0 dB` (with `level_normalized = false`)
- Honest pitch range & phoneme frequency report reviewed (no faked rare phonemes)
- Snapshot the verified release directory with read-only permissions + SHA-256 manifest so you can always roll back byte-for-byte.
