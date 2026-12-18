# Portable DiffSinger Voicebank Toolkit (`toolkit/`)

Zero-hardcoded-path, singer-agnostic, `$0` API-cost CLI tools distilled from building a verified **1.6-hour** ultra-dry DiffSinger dataset.

## Installation

```bash
python -m venv .venv_toolkit
# Activate the venv, install PyTorch matching your CUDA version, then:
pip install -r toolkit/requirements-toolkit.txt
```

Download the 3 RoFormer checkpoints (for `audio-separator`) into your local `sep_models/` folder (never commit weights to Git):
1. **Vocal separation (single-step)**: `model_bs_roformer_ep_317_sdr_12.9755.ckpt`
2. **Gate A read-only De-Reverb meter**: `dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`
3. **Gate B read-only Karaoke meter**: `mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`

---

## Tool Reference

| Script | Role | Key Safeguards |
|---|---|---|
| [`separate_bs_roformer.py`](separate_bs_roformer.py) | Single-step BS-RoFormer vocal separation | Saves **both** real 2-channel stereo (`stereo_vocals/`) for metering and unnormalized mono PCM16 (`mono_vocals/`) for DiffSinger. |
| [`physical_gates_4d.py`](physical_gates_4d.py) | Read-only 4D Stereo Physical Hard Gates (v2) | Never alters WAVs; warns if input is duplicated mono `[x, x]`; supports full CUDA mode (Gates A+B+C+D) and `--cpu-only` mode (Gates C+D + Side/Mid). |
| [`spot_check_report.py`](spot_check_report.py) | Risk-sorted anti-cherry-picking reviewer | Sorts highest `risk_score` clips at **#1**, embeds 4D metric cards, generates interactive `spot_check.html` + `spot_check.m3u8` + 1-click JSON export. |
| [`corpus_audit.py`](corpus_audit.py) | Final DiffSinger corpus & anti-leakage auditor | Checks WAV/CSV parity, PCM16 SHA-256 duplicates, 7-way cross-split leakage, raw RMS domain gap, pitch range, and honest phoneme counts. |

---

## Quick Usage Examples

### 1. Single-Step Vocal Separation
```bash
python toolkit/separate_bs_roformer.py \
  --input-dir ./raw_sources \
  --output-dir ./work/separated \
  --model-dir ./sep_models
```

### 2. Read-Only 4D Stereo Physical Hard Gates (v2)
```bash
python toolkit/physical_gates_4d.py \
  --clips-dir ./work/candidate/wavs \
  --stereo-dir ./work/candidate/stereo_wavs \
  --textgrid-dir ./work/candidate/03-annotations \
  --anchor-dir ./work/anchor_dry/wavs \
  --anchor-textgrid-dir ./work/anchor_dry/03-annotations \
  --model-dir ./sep_models \
  --thresholds results/physical_gates_v2_thresholds.json \
  --output ./work/physical_4d.json
```
*(CPU-only quick pre-screen without CUDA weights: add `--cpu-only`.)*

### 3. Risk-Sorted Spot-Check Page
```bash
python toolkit/spot_check_report.py \
  --metrics ./work/physical_4d.json \
  --wav-dir ./work/candidate/wavs \
  --output-dir ./work/spot_check \
  --only-passed
```

### 4. Final Corpus & Anti-Leakage Audit
```bash
python toolkit/corpus_audit.py \
  --train-csv ./delivery/train/06-diffsinger/ja/transcriptions.csv \
  --train-wavs ./delivery/train/06-diffsinger/ja/wavs \
  --val-csv ./delivery/validation/06-diffsinger/ja/transcriptions.csv \
  --val-wavs ./delivery/validation/06-diffsinger/ja/wavs \
  --provenance ./delivery/provenance.json \
  --output ./work/corpus_audit.json
```
