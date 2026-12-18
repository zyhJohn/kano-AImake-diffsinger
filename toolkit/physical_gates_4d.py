#!/usr/bin/env python3
"""Read-only 4D Stereo Physical Hard Gates for DiffSinger voicebank screening.

Implements the Human-Calibrated 4D Physical Hard Gates (v2) strictly read-only
(never modifies training WAVs):
  - Gate A (CUDA, Real Stereo): De-Reverb RoFormer wet energy %, 500ms wet peak %,
    and 50-250ms post-vowel stereo reverb tail dB.
  - Gate B (CUDA, Real Stereo): Karaoke RoFormer stereo backing energy %, 500ms peak %,
    plus stereo Side/Mid ratio dB (also computed in --cpu-only mode).
  - Gate C (CPU): Voiced-region MFCC 1-20 (excluding C0 loudness) Mahalanobis distance
    against a user-supplied dry anchor centroid, plus spectral tilt Z, low-band Z, and Praat HNR.
  - Gate D (CPU): Inter-phrase SP pause SNR, post-vowel 150ms decay dB, and 15ms head/tail
    silence margins to catch millisecond hard cuts.

CRITICAL: Always provide REAL STEREO BS-RoFormer vocal slices via `--stereo-dir` for Gates A/B.
Feeding duplicated mono `[x, x]` into stereo De-Reverb RoFormer silently collapses wet energy to ~0%!
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import logging
import math
from pathlib import Path
import re
import tempfile
import time

import numpy as np
from scipy.fftpack import dct
import soundfile as sf

DEFAULT_DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"
DEFAULT_KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEFAULT_SR = 44_100
DEFAULT_VOWELS = {"a", "i", "u", "e", "o", "N"}
NON_VOICED = {"SP", "AP", "cl", "sil", "pau", ""}

DEFAULT_THRESHOLDS_V2 = {
    "gate_A_dereverb": {
        "dereverb_wet_energy_pct_max": 1.02,
        "dereverb_peak_500ms_pct_max": 8.0,
        "dereverb_post_vowel_ratio_db_max": -27.5,
    },
    "gate_B_karaoke_stereo": {
        "karaoke_stereo_backing_energy_pct_max": 0.10,
        "karaoke_stereo_peak_500ms_pct_max": 5.0,
        "side_to_mid_db_max": -21.0,
    },
    "gate_C_timbre": {
        "timbre_mahalanobis_max": 4.80,
        "abs_spec_tilt_z_max": 2.50,
        "abs_spec_low_z_max": 3.00,
    },
    "gate_D_waveform_boundary": {
        "pause_snr_db_min": 33.0,
        "drop150_med_db_min": 18.0,
        "head_margin_db_min": 29.0,
        "tail_margin_db_min": 29.0,
    },
}


def db10(v: float) -> float:
    return float(10.0 * math.log10(max(float(v), 1e-18)))


def parse_phones_tier(tg_path: Path | None) -> list[tuple[float, float, str]]:
    """Parse the phones tier from a Praat TextGrid (supports MakeDiffSinger item [3] or named 'phones')."""
    if tg_path is None or not tg_path.is_file():
        return []
    txt = tg_path.read_text(encoding="utf-8", errors="ignore")
    # Try named tier "phones" first, then fallback to item [3]
    tiers = re.split(r"item \[\d+\]:", txt)
    chosen = ""
    for blk in tiers[1:]:
        if re.search(r'name\s*=\s*"phones"', blk, flags=re.IGNORECASE):
            chosen = blk
            break
    if not chosen and len(tiers) > 3:
        chosen = tiers[3]
    if not chosen:
        return []
    return [
        (float(a), float(b), t.strip())
        for a, b, t in re.findall(
            r'xmin\s*=\s*([\d.]+)\s*xmax\s*=\s*([\d.]+)\s*text\s*=\s*"([^"]*)"',
            chosen,
        )
    ]


def build_mel_filterbank(sr: int, nfft: int = 2048, n_mels: int = 40, fmin: float = 80.0, fmax: float = 12000.0):
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(fmin), hz2mel(min(fmax, sr * 0.49)), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((nfft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, nfft // 2 + 1), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_l, f_c, f_r = bins[m - 1], bins[m], bins[m + 1]
        if f_c > f_l:
            fb[m - 1, f_l:f_c] = (np.arange(f_l, f_c) - f_l) / (f_c - f_l)
        if f_r > f_c:
            fb[m - 1, f_c:f_r] = (f_r - np.arange(f_c, f_r)) / (f_r - f_c)
    return fb


def load_mono_and_stereo(mono_wav: Path, stereo_wav: Path | None, expected_sr: int = DEFAULT_SR):
    x_raw, sr = sf.read(mono_wav, dtype="float32", always_2d=True)
    if sr != expected_sr:
        raise ValueError(f"Expected {expected_sr} Hz for {mono_wav.name}, got {sr} Hz.")
    mono = x_raw.mean(axis=1).astype(np.float64)

    real_stereo = False
    if stereo_wav is not None and stereo_wav.is_file():
        xs, ssr = sf.read(stereo_wav, dtype="float32", always_2d=True)
        if ssr == expected_sr and xs.shape[1] == 2:
            if float(np.max(np.abs(xs[:, 0] - xs[:, 1]))) > 1e-6:
                real_stereo = True
            return mono, xs.T.copy(), real_stereo

    if x_raw.shape[1] == 2 and float(np.max(np.abs(x_raw[:, 0] - x_raw[:, 1]))) > 1e-6:
        return mono, x_raw.T.copy(), True

    m32 = mono.astype(np.float32)
    return mono, np.stack([m32, m32]), False


def compute_side_to_mid_db(stereo_2n: np.ndarray) -> float:
    left = stereo_2n[0].astype(np.float64)
    right = stereo_2n[1].astype(np.float64)
    mid = 0.5 * (left + right)
    side = 0.5 * (left - right)
    return round(db10(float(np.mean(side * side)) / max(float(np.mean(mid * mid)), 1e-18)), 3)


def sliding_peak_stereo(mix: np.ndarray, res: np.ndarray, sr: int, win_sec: float) -> dict:
    n = min(int(round(win_sec * sr)), mix.shape[1])
    x2 = np.sum(mix.astype(np.float64) ** 2, axis=0)
    r2 = np.sum(res.astype(np.float64) ** 2, axis=0)
    l2 = np.sum((mix - res).astype(np.float64) ** 2, axis=0)
    ax = np.empty(len(x2) + 1, dtype=np.float64)
    ax[0] = 0.0
    np.cumsum(x2, out=ax[1:])
    ar = np.empty(len(r2) + 1, dtype=np.float64)
    ar[0] = 0.0
    np.cumsum(r2, out=ar[1:])
    al = np.empty(len(l2) + 1, dtype=np.float64)
    al[0] = 0.0
    np.cumsum(l2, out=al[1:])
    ex = np.maximum(ax[n:] - ax[:-n], 0.0)
    er = np.maximum(ar[n:] - ar[:-n], 0.0)
    el = np.maximum(al[n:] - al[:-n], 0.0)
    x_rms = math.sqrt(float(np.mean(x2)) + 1e-18)
    gate = max(x_rms * 10.0 ** (-18.0 / 20.0), 1e-3)
    valid = ex >= n * gate * gate
    if not np.any(valid):
        valid = ex >= np.max(ex) * 0.1
    ratio = er / np.maximum(ex, 1e-20)
    j = int(np.argmax(np.where(valid, ratio, -1.0)))
    return {
        "peak_pct": round(100.0 * float(ratio[j]), 4),
        "peak_rel_db": round(db10(float(er[j]) / max(float(el[j]), 1e-18)), 3),
        "start_s": round(j / sr, 3),
    }


def extract_timbre_raw(x: np.ndarray, phones: list[tuple[float, float, str]], sr: int, mel_fb: np.ndarray) -> dict:
    nfft, hop = 2048, int(round(0.01 * sr))
    freqs = np.fft.rfftfreq(nfft, d=1.0 / sr)
    win = np.hanning(nfft)
    m_1_4k = (freqs >= 1000.0) & (freqs < 4000.0)
    m_4_10k = (freqs >= 4000.0) & (freqs <= 10000.0)
    m_100_350 = (freqs >= 100.0) & (freqs < 350.0)
    m_350_2k = (freqs >= 350.0) & (freqs < 2000.0)

    if phones:
        mask = np.zeros(len(x), dtype=bool)
        for a, b, tok in phones:
            if tok not in NON_VOICED:
                i0 = max(0, int(round(a * sr)))
                i1 = min(len(x), int(round(b * sr)))
                mask[i0:i1] = True
        xv = x[mask]
        if len(xv) < 4096:
            xv = x
    else:
        xv = x

    rms = math.sqrt(float(np.mean(xv * xv)) + 1e-18)
    xv_n = xv / rms

    n_frames = max(1, (len(xv_n) - nfft) // hop + 1)
    mfccs = []
    e_1_4 = e_4_10 = e_low = e_mid = 0.0
    cents = []
    for k in range(n_frames):
        st = k * hop
        seg = xv_n[st : st + nfft]
        if len(seg) < nfft:
            seg = np.pad(seg, (0, nfft - len(seg)))
        if float(np.mean(seg * seg)) < 0.05:
            continue
        spec = np.abs(np.fft.rfft(seg * win)) ** 2
        log_mel = np.log(np.maximum(mel_fb @ spec, 1e-18))
        mfccs.append(dct(log_mel, type=2, norm="ortho")[1:21])  # MFCC 1..20 (exclude C0)
        e_1_4 += float(np.sum(spec[m_1_4k]))
        e_4_10 += float(np.sum(spec[m_4_10k]))
        e_low += float(np.sum(spec[m_100_350]))
        e_mid += float(np.sum(spec[m_350_2k]))
        s_sum = float(np.sum(spec))
        if s_sum > 1e-18:
            cents.append(float(np.sum(freqs * spec) / s_sum))

    if not mfccs:
        mfccs = [np.zeros(20, dtype=np.float64)]
    mfcc_mean = np.mean(np.stack(mfccs, axis=0), axis=0)

    hnr_med = None
    try:
        import parselmouth

        snd = parselmouth.Sound(xv_n, sampling_frequency=sr)
        harm = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=120.0, silence_threshold=0.1, periods_per_window=1.0)
        vals = harm.values[0]
        valid_h = vals[vals > -100.0]
        hnr_med = round(float(np.median(valid_h)) if len(valid_h) > 0 else 0.0, 3)
    except ImportError:
        hnr_med = None

    return {
        "mfcc_1_20": mfcc_mean,
        "spec_tilt_4_10_vs_1_4_db": round(db10(e_4_10 / max(e_1_4, 1e-18)), 3),
        "spec_low_100_350_vs_350_2k_db": round(db10(e_low / max(e_mid, 1e-18)), 3),
        "spec_centroid_hz": round(float(np.mean(cents)) if cents else 0.0, 1),
        "hnr_db": hnr_med,
    }


def extract_gate_d(x: np.ndarray, phones: list[tuple[float, float, str]], sr: int, vowels: set[str]) -> dict:
    clip_ms = float(np.mean(x * x))
    clip_rms_db = db10(clip_ms)

    n15 = min(len(x), max(1, int(round(0.015 * sr))))
    n30 = min(len(x), max(1, int(round(0.030 * sr))))
    head15_db = db10(float(np.mean(x[:n15] ** 2)))
    tail15_db = db10(float(np.mean(x[-n15:] ** 2)))
    head30_db = db10(float(np.mean(x[:n30] ** 2)))
    tail30_db = db10(float(np.mean(x[-n30:] ** 2)))

    win50 = min(len(x), max(1, int(round(0.050 * sr))))
    sp_dbs = []
    for a, b, tok in phones:
        if tok == "SP" and (b - a) >= 0.10:
            i0 = int(round((a + 0.02) * sr))
            i1 = min(len(x), int(round((b - 0.02) * sr)))
            for st in range(i0, max(i0, i1 - win50 + 1), max(1, win50 // 2)):
                sp_dbs.append(db10(float(np.mean(x[st : st + win50] ** 2))))
    if not sp_dbs:
        step = max(1, win50 // 2)
        all_dbs = [db10(float(np.mean(x[st : st + win50] ** 2))) for st in range(0, max(1, len(x) - win50 + 1), step)]
        sp_floor_db = float(np.percentile(all_dbs, 5)) if all_dbs else clip_rms_db - 40.0
    else:
        sp_floor_db = float(np.median(sp_dbs))

    drop150s = []
    drop300s = []
    for i, (a, b, tok) in enumerate(phones):
        if tok in vowels and i + 1 < len(phones) and phones[i + 1][2] in ("SP", "AP"):
            p_end = phones[i + 1][1]
            j = i + 2
            while j < len(phones) and phones[j][2] in ("SP", "AP"):
                p_end = phones[j][1]
                j += 1
            v0, v1 = int(round(a * sr)), int(round(b * sr))
            if v1 <= v0 + 200:
                continue
            v_ms = float(np.mean(x[v0:v1] ** 2))
            if v_ms < clip_ms * 0.05:
                continue
            v_db = db10(v_ms)
            if p_end - b >= 0.20:
                s0, s1 = int(round((b + 0.10) * sr)), min(len(x), int(round((b + 0.20) * sr)))
                if s1 > s0 + 100:
                    drop150s.append(v_db - db10(float(np.mean(x[s0:s1] ** 2))))
            if p_end - b >= 0.35:
                s0, s1 = int(round((b + 0.25) * sr)), min(len(x), int(round((b + 0.35) * sr)))
                if s1 > s0 + 100:
                    drop300s.append(v_db - db10(float(np.mean(x[s0:s1] ** 2))))

    head_m15 = round(clip_rms_db - head15_db, 3)
    tail_m15 = round(clip_rms_db - tail15_db, 3)
    return {
        "clip_rms_dbfs": round(clip_rms_db, 3),
        "sp_floor_dbfs": round(sp_floor_db, 3),
        "pause_snr_db": round(clip_rms_db - sp_floor_db, 3),
        "drop150_med_db": round(float(np.median(drop150s)), 3) if drop150s else None,
        "drop300_med_db": round(float(np.median(drop300s)), 3) if drop300s else None,
        "head_margin_db": head_m15,
        "tail_margin_db": tail_m15,
        "min_edge_margin_db": round(min(head_m15, tail_m15), 3),
        "head_30ms_margin_db": round(clip_rms_db - head30_db, 3),
        "tail_30ms_margin_db": round(clip_rms_db - tail30_db, 3),
    }


def evaluate_gates_and_risk(m: dict, th: dict) -> tuple[list[str], float, str]:
    ga = th["gate_A_dereverb"]
    gb = th["gate_B_karaoke_stereo"]
    gc_ = th["gate_C_timbre"]
    gd = th["gate_D_waveform_boundary"]

    fails = []
    ratios = {}

    if m.get("dereverb_wet_energy_pct") is not None:
        v, lim = m["dereverb_wet_energy_pct"], ga["dereverb_wet_energy_pct_max"]
        ratios["De-Reverb Wet%"] = v / max(lim, 1e-6)
        if v > lim:
            fails.append(f"A:wet={v:.2f}%>{lim:.2f}%")
    if m.get("dereverb_peak_500ms_pct") is not None:
        v, lim = m["dereverb_peak_500ms_pct"], ga["dereverb_peak_500ms_pct_max"]
        ratios["De-Reverb Peak500%"] = v / max(lim, 1e-6)
        if v > lim:
            fails.append(f"A:wp500={v:.1f}%>{lim:.1f}%")
    if m.get("dereverb_post_vowel_ratio_db") is not None:
        v, lim = m["dereverb_post_vowel_ratio_db"], ga["dereverb_post_vowel_ratio_db_max"]
        ratios["Post-Vowel dB"] = max(0.0, (v + 55.0) / max(lim + 55.0, 1.0))
        if v > lim:
            fails.append(f"A:post_vowel={v:.1f}dB>{lim:.1f}dB")

    if m.get("karaoke_stereo_backing_energy_pct") is not None:
        v, lim = m["karaoke_stereo_backing_energy_pct"], gb["karaoke_stereo_backing_energy_pct_max"]
        ratios["Karaoke Stereo%"] = v / max(lim, 1e-6)
        if v > lim:
            fails.append(f"B:kst={v:.2f}%>{lim:.2f}%")
    if m.get("karaoke_stereo_peak_500ms_pct") is not None and "karaoke_stereo_peak_500ms_pct_max" in gb:
        v, lim = m["karaoke_stereo_peak_500ms_pct"], gb["karaoke_stereo_peak_500ms_pct_max"]
        ratios["Karaoke Peak500%"] = v / max(lim, 1e-6)
        if v > lim:
            fails.append(f"B:ksp5={v:.1f}%>{lim:.1f}%")
    if m.get("side_to_mid_db") is not None and m.get("dereverb_real_stereo", True):
        v, lim = m["side_to_mid_db"], gb["side_to_mid_db_max"]
        ratios["Side/Mid dB"] = max(0.0, (v + 40.0) / max(lim + 40.0, 1.0))
        if v > lim:
            fails.append(f"B:side/mid={v:.1f}dB>{lim:.1f}dB")

    if m.get("timbre_mahalanobis") is not None:
        v, lim = m["timbre_mahalanobis"], gc_["timbre_mahalanobis_max"]
        ratios["Timbre Mahal"] = v / max(lim, 1e-6)
        if v > lim:
            fails.append(f"C:mahal={v:.2f}>{lim:.2f}")
    if m.get("spec_tilt_z") is not None and abs(m["spec_tilt_z"]) > gc_.get("abs_spec_tilt_z_max", 2.5):
        fails.append(f"C:|tiltZ|={abs(m['spec_tilt_z']):.2f}>{gc_.get('abs_spec_tilt_z_max', 2.5):.2f}")
    if m.get("spec_low_z") is not None and abs(m["spec_low_z"]) > gc_.get("abs_spec_low_z_max", 3.0):
        fails.append(f"C:|lowZ|={abs(m['spec_low_z']):.2f}>{gc_.get('abs_spec_low_z_max', 3.0):.2f}")

    v_snr, lim_snr = m["pause_snr_db"], gd["pause_snr_db_min"]
    ratios["Pause SNR"] = lim_snr / max(v_snr, 1.0)
    if v_snr < lim_snr:
        fails.append(f"D:pauseSNR={v_snr:.1f}dB<{lim_snr:.1f}dB")

    v_hm, lim_hm = m["head_margin_db"], gd["head_margin_db_min"]
    ratios["Head Margin"] = lim_hm / max(v_hm, 1.0)
    if v_hm < lim_hm:
        fails.append(f"D:headMrg={v_hm:.1f}dB<{lim_hm:.1f}dB")

    v_tm, lim_tm = m["tail_margin_db"], gd["tail_margin_db_min"]
    ratios["Tail Margin"] = lim_tm / max(v_tm, 1.0)
    if v_tm < lim_tm:
        fails.append(f"D:tailMrg={v_tm:.1f}dB<{lim_tm:.1f}dB")

    if m.get("drop150_med_db") is not None:
        v_d, lim_d = m["drop150_med_db"], gd["drop150_med_db_min"]
        ratios["Drop150"] = lim_d / max(v_d, 1.0)
        if v_d < lim_d:
            fails.append(f"D:drop150={v_d:.1f}dB<{lim_d:.1f}dB")

    if not ratios:
        return fails, 0.0, "N/A"
    worst_name, worst_val = max(ratios.items(), key=lambda kv: kv[1])
    top3 = sorted(ratios.values(), reverse=True)[:3]
    score = round(0.65 * worst_val + 0.35 * float(np.mean(top3)), 4)
    return fails, score, f"{worst_name} ({worst_val * 100.0:.0f}% threshold)"


def run_gpu_stereo_meters(
    clip_ids: list[str],
    stereo_cache: dict[str, np.ndarray],
    phones_cache: dict[str, list[tuple[float, float, str]]],
    model_dir: Path,
    dereverb_model: str,
    karaoke_model: str,
    sr: int,
    vowels: set[str],
) -> tuple[dict[str, dict], dict[str, dict]]:
    try:
        import torch
        from audio_separator.separator import Separator
    except ImportError as exc:
        raise SystemExit(
            "GPU Gates A/B require PyTorch CUDA + audio-separator. "
            "Install them or pass --cpu-only to run Gates C/D + Side/Mid."
        ) from exc

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available for Gates A/B. Pass --cpu-only or run on a CUDA machine.")

    out_a: dict[str, dict] = {}
    out_b: dict[str, dict] = {}

    with tempfile.TemporaryDirectory(prefix="gates4d_sep_") as tmp:
        # Gate A: Stereo De-Reverb RoFormer
        t0 = time.monotonic()
        print(f"[Gate A] Loading {dereverb_model} on CUDA...", flush=True)
        sep_a = Separator(
            model_file_dir=str(model_dir),
            output_dir=tmp,
            output_format="WAV",
            use_soundfile=True,
            use_autocast=True,
            log_level=logging.WARNING,
        )
        sep_a.load_model(dereverb_model)
        core_a = sep_a.model_instance
        for idx, cid in enumerate(clip_ids, 1):
            mix = stereo_cache[cid]
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                st = core_a.demix(mix=mix)
            rev = st["reverb"].astype(np.float64)
            x64 = mix.astype(np.float64)
            x_en = float(np.sum(x64 * x64))
            wet_pct = round(100.0 * float(np.sum(rev * rev)) / max(x_en, 1e-18), 4)
            pk500 = sliding_peak_stereo(x64, rev, sr, 0.5)

            ph = phones_cache[cid]
            x2 = np.sum(x64 * x64, axis=0)
            r2 = np.sum(rev * rev, axis=0)
            clip_ms = float(np.mean(x2))
            post_ratios_db = []
            for i, (a, b, tok) in enumerate(ph):
                if tok in vowels and i + 1 < len(ph) and ph[i + 1][2] in ("SP", "AP"):
                    p_end = ph[i + 1][1]
                    j = i + 2
                    while j < len(ph) and ph[j][2] in ("SP", "AP"):
                        p_end = ph[j][1]
                        j += 1
                    if p_end - b >= 0.25:
                        v0, v1 = int(round(a * sr)), int(round(b * sr))
                        ts, te = int(round((b + 0.05) * sr)), min(len(r2), int(round((b + 0.25) * sr)))
                        if v1 > v0 + 200 and te > ts + 200:
                            v_ms = float(np.mean(x2[v0:v1]))
                            if v_ms > clip_ms * 0.05:
                                post_ratios_db.append(db10(float(np.mean(r2[ts:te])) / v_ms))

            out_a[cid] = {
                "dereverb_wet_energy_pct": wet_pct,
                "dereverb_peak_500ms_pct": pk500["peak_pct"],
                "dereverb_post_vowel_ratio_db": round(float(np.median(post_ratios_db)), 3) if post_ratios_db else None,
            }
            if idx % 25 == 0 or idx == len(clip_ids):
                print(f"[Gate A] {idx}/{len(clip_ids)} ({time.monotonic()-t0:.1f}s)", flush=True)
        del core_a, sep_a
        gc.collect()
        torch.cuda.empty_cache()

        # Gate B: Stereo Karaoke RoFormer
        t1 = time.monotonic()
        print(f"[Gate B] Loading {karaoke_model} on CUDA...", flush=True)
        sep_b = Separator(
            model_file_dir=str(model_dir),
            output_dir=tmp,
            output_format="WAV",
            use_soundfile=True,
            use_autocast=True,
            log_level=logging.WARNING,
        )
        sep_b.load_model(karaoke_model)
        core_b = sep_b.model_instance
        for idx, cid in enumerate(clip_ids, 1):
            mix = stereo_cache[cid]
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16):
                st = core_b.demix(mix=mix)
            lead = st["Vocals"].astype(np.float64)
            x64 = mix.astype(np.float64)
            back = x64 - lead
            x_en = float(np.sum(x64 * x64))
            back_pct = round(100.0 * float(np.sum(back * back)) / max(x_en, 1e-18), 4)
            pk500 = sliding_peak_stereo(x64, back, sr, 0.5)
            out_b[cid] = {
                "karaoke_stereo_backing_energy_pct": back_pct,
                "karaoke_stereo_peak_500ms_pct": pk500["peak_pct"],
                "karaoke_stereo_peak_rel_db": pk500["peak_rel_db"],
            }
            if idx % 25 == 0 or idx == len(clip_ids):
                print(f"[Gate B] {idx}/{len(clip_ids)} ({time.monotonic()-t1:.1f}s)", flush=True)
        del core_b, sep_b
        gc.collect()
        torch.cuda.empty_cache()

    return out_a, out_b


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Read-only 4D Stereo Physical Hard Gates for DiffSinger voicebank QC.")
    ap.add_argument("--clips-dir", type=Path, required=True, help="Directory of candidate mono WAV clips (44.1 kHz).")
    ap.add_argument("--stereo-dir", type=Path, default=None, help="Directory of matching REAL STEREO BS-RoFormer clip WAVs (same stem names).")
    ap.add_argument("--textgrid-dir", type=Path, default=None, help="Optional directory of matching MakeDiffSinger .TextGrid files.")
    ap.add_argument("--anchor-dir", type=Path, default=None, help="Optional directory of verified dry anchor WAV clips for Gate C MFCC centroid.")
    ap.add_argument("--anchor-textgrid-dir", type=Path, default=None, help="Optional directory of anchor .TextGrid files.")
    ap.add_argument("--model-dir", type=Path, default=None, help="Directory containing De-Reverb & Karaoke RoFormer checkpoints (required unless --cpu-only).")
    ap.add_argument("--dereverb-model", type=str, default=DEFAULT_DEREVERB_MODEL)
    ap.add_argument("--karaoke-model", type=str, default=DEFAULT_KARAOKE_MODEL)
    ap.add_argument("--thresholds", type=Path, default=None, help="JSON threshold config (defaults to built-in v2 thresholds).")
    ap.add_argument("--vowels", type=str, default="a,i,u,e,o,N", help="Comma-separated vowel phoneme tokens for post-vowel decay/reverb checks.")
    ap.add_argument("--sample-rate", type=int, default=DEFAULT_SR)
    ap.add_argument("--cpu-only", action="store_true", help="Skip CUDA De-Reverb/Karaoke models; compute Gates C, D, and Stereo Side/Mid only.")
    ap.add_argument("--output", type=Path, required=True, help="Output JSON report path (also writes sibling .csv).")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    t_start = time.monotonic()
    sr = args.sample_rate
    vowels = {tok.strip() for tok in args.vowels.split(",") if tok.strip()}
    mel_fb = build_mel_filterbank(sr)

    thresholds = DEFAULT_THRESHOLDS_V2
    if args.thresholds is not None:
        loaded = json.loads(args.thresholds.read_text(encoding="utf-8-sig"))
        thresholds = {
            k: loaded[k]
            for k in ("gate_A_dereverb", "gate_B_karaoke_stereo", "gate_C_timbre", "gate_D_waveform_boundary")
        }

    clip_wavs = sorted(args.clips_dir.glob("*.wav"))
    if not clip_wavs:
        raise SystemExit(f"No .wav clips found in {args.clips_dir}")

    # Load candidate clips + optional stereo + TextGrid
    stereo_cache: dict[str, np.ndarray] = {}
    phones_cache: dict[str, list[tuple[float, float, str]]] = {}
    raw_c: dict[str, dict] = {}
    metrics_map: dict[str, dict] = {}
    real_stereo_count = 0

    for wp in clip_wavs:
        cid = wp.stem
        st_path = (args.stereo_dir / wp.name) if args.stereo_dir else None
        tg_path = (args.textgrid_dir / f"{cid}.TextGrid") if args.textgrid_dir else None
        mono, stereo_2n, is_real_stereo = load_mono_and_stereo(wp, st_path, expected_sr=sr)
        if is_real_stereo:
            real_stereo_count += 1
        ph = parse_phones_tier(tg_path)
        stereo_cache[cid] = stereo_2n
        phones_cache[cid] = ph
        raw_c[cid] = extract_timbre_raw(mono, ph, sr, mel_fb)
        gd = extract_gate_d(mono, ph, sr, vowels)
        metrics_map[cid] = {
            "clip_id": cid,
            "duration_seconds": round(len(mono) / sr, 4),
            "dereverb_real_stereo": is_real_stereo,
            "side_to_mid_db": compute_side_to_mid_db(stereo_2n) if is_real_stereo else None,
            **gd,
            "spec_tilt_4_10_vs_1_4_db": raw_c[cid]["spec_tilt_4_10_vs_1_4_db"],
            "spec_low_100_350_vs_350_2k_db": raw_c[cid]["spec_low_100_350_vs_350_2k_db"],
            "spec_centroid_hz": raw_c[cid]["spec_centroid_hz"],
            "hnr_db": raw_c[cid]["hnr_db"],
        }

    if real_stereo_count < len(clip_wavs):
        print(
            f"[WARNING] Only {real_stereo_count}/{len(clip_wavs)} clips had REAL STEREO stems! "
            "Duplicated mono [x, x] blinds stereo De-Reverb & Side/Mid detection.",
            flush=True,
        )

    # Gate C: Fit MFCC 1-20 centroid on anchor clips (or self-corpus if --anchor-dir omitted)
    anchor_raws = []
    if args.anchor_dir is not None:
        anchor_wavs = sorted(args.anchor_dir.glob("*.wav"))
        if len(anchor_wavs) < 5:
            raise SystemExit(f"Anchor directory needs at least 5 clean clips (found {len(anchor_wavs)}).")
        for aw in anchor_wavs:
            atg = (args.anchor_textgrid_dir / f"{aw.stem}.TextGrid") if args.anchor_textgrid_dir else None
            amono, _, _ = load_mono_and_stereo(aw, None, expected_sr=sr)
            anchor_raws.append(extract_timbre_raw(amono, parse_phones_tier(atg), sr, mel_fb))
        centroid_source = f"anchor_dir ({len(anchor_wavs)} clips)"
    elif len(clip_wavs) >= 5:
        anchor_raws = [raw_c[wp.stem] for wp in clip_wavs]
        centroid_source = f"self_batch_fallback ({len(clip_wavs)} clips)"
    else:
        centroid_source = "disabled (<5 clips, no --anchor-dir)"

    if anchor_raws:
        mat = np.stack([r["mfcc_1_20"] for r in anchor_raws], axis=0)
        mu = np.mean(mat, axis=0)
        raw_cov = np.cov(mat, rowvar=False)
        if len(anchor_raws) >= 30:
            cov = raw_cov + 1e-3 * np.eye(20)
        else:
            # Avoid rank-deficient 20x20 covariance blow-up on small (<30) starter anchor sets
            diag_cov = np.diag(np.diag(raw_cov))
            cov = 0.5 * raw_cov + 0.5 * diag_cov + 1e-2 * np.eye(20)
        inv_cov = np.linalg.inv(cov)
        tilts = np.array([r["spec_tilt_4_10_vs_1_4_db"] for r in anchor_raws])
        lows = np.array([r["spec_low_100_350_vs_350_2k_db"] for r in anchor_raws])
        tilt_mu, tilt_sd = float(np.mean(tilts)), float(np.std(tilts)) + 1e-9
        low_mu, low_sd = float(np.mean(lows)), float(np.std(lows)) + 1e-9
        for cid, rc in raw_c.items():
            diff = rc["mfcc_1_20"] - mu
            metrics_map[cid]["timbre_mahalanobis"] = round(math.sqrt(float(diff @ inv_cov @ diff)), 4)
            metrics_map[cid]["spec_tilt_z"] = round((rc["spec_tilt_4_10_vs_1_4_db"] - tilt_mu) / tilt_sd, 3)
            metrics_map[cid]["spec_low_z"] = round((rc["spec_low_100_350_vs_350_2k_db"] - low_mu) / low_sd, 3)

    # Gates A & B (CUDA stereo RoFormer meters)
    if not args.cpu_only:
        if args.model_dir is None:
            raise SystemExit("--model-dir is required unless --cpu-only is set.")
        out_a, out_b = run_gpu_stereo_meters(
            clip_ids=[wp.stem for wp in clip_wavs],
            stereo_cache=stereo_cache,
            phones_cache=phones_cache,
            model_dir=args.model_dir,
            dereverb_model=args.dereverb_model,
            karaoke_model=args.karaoke_model,
            sr=sr,
            vowels=vowels,
        )
        for cid in metrics_map:
            metrics_map[cid].update(out_a[cid])
            metrics_map[cid].update(out_b[cid])

    # Evaluate hard gates & risk score (descending risk = most borderline first)
    results = []
    for cid, row in metrics_map.items():
        fails, score, worst = evaluate_gates_and_risk(row, thresholds)
        row["verdict"] = "PASS" if not fails else "REJECT"
        row["failed_gates"] = fails
        row["risk_score"] = score
        row["worst_dimension"] = worst
        results.append(row)

    results.sort(key=lambda r: (-r["risk_score"], r["clip_id"]))
    passed = [r for r in results if r["verdict"] == "PASS"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mode": "cpu_only" if args.cpu_only else "full_4d_cuda_stereo",
        "sample_rate": sr,
        "centroid_source": centroid_source,
        "total_clips": len(results),
        "real_stereo_clips": real_stereo_count,
        "passed_clips": len(passed),
        "rejected_clips": len(results) - len(passed),
        "passed_seconds": round(sum(r["duration_seconds"] for r in passed), 3),
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "thresholds": thresholds,
        "items": results,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_path = args.output.with_suffix(".csv")
    fieldnames = [
        "clip_id", "verdict", "risk_score", "worst_dimension", "duration_seconds",
        "dereverb_real_stereo", "dereverb_wet_energy_pct", "dereverb_peak_500ms_pct",
        "dereverb_post_vowel_ratio_db", "karaoke_stereo_backing_energy_pct",
        "karaoke_stereo_peak_500ms_pct", "side_to_mid_db", "timbre_mahalanobis",
        "spec_tilt_z", "spec_low_z", "pause_snr_db", "drop150_med_db",
        "head_margin_db", "tail_margin_db", "clip_rms_dbfs", "failed_gates",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in results:
            row_out = {k: r.get(k, "") for k in fieldnames}
            row_out["failed_gates"] = "; ".join(r.get("failed_gates", []))
            w.writerow(row_out)

    print(
        f"[4D Gates] PASS={len(passed)}/{len(results)} ({payload['passed_seconds']:.2f}s) | "
        f"real_stereo={real_stereo_count}/{len(results)} | -> {args.output}"
    )


if __name__ == "__main__":
    main()
