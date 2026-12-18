#!/usr/bin/env python3
"""DiffSinger corpus profiler & 7-way anti-leakage auditor.

Audits standard DiffSinger train & validation exports (`transcriptions.csv` + `wavs/`)
and optional `provenance.json`:
  1. WAV format & integrity (44.1 kHz, mono, finite, non-silent, exact CSV <-> WAV parity).
  2. Exact PCM16 SHA-256 deduplication across both splits (`0` duplicates required).
  3. 7-way cross-split leakage check when `provenance.json` is provided.
  4. Raw RMS distribution per split (`level_normalized = false`) & train-vs-val median gap warning.
  5. Note-sequence pitch zone coverage (`<C4`, `C4-<G4`, `G4-<C5`, `C5-F5`, `>F5`) and
     phoneme frequency / zero-count audit.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import soundfile as sf

EXPECTED_SR = 44_100
REQUIRED_COLS = ("name", "ph_seq", "ph_dur", "ph_num", "note_seq", "note_dur", "note_slur")
SEVEN_LEAK_KEYS = (
    "recording_group",
    "source_id",
    "source_sha256",
    "song_group",
    "song_group_aliases",
    "source_id_aliases",
    "title_aliases",
)
NOTE_RE = re.compile(r"^([A-Ga-g])([#b]?)(-?\d+)$")
SEMITONE_MAP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def note_to_midi(tok: str) -> int | None:
    t = tok.strip()
    if not t or t.lower() in ("rest", "ap", "sp"):
        return None
    m = NOTE_RE.match(t)
    if not m:
        return None
    base = SEMITONE_MAP[m.group(1).upper()]
    acc = 1 if m.group(2) == "#" else (-1 if m.group(2) == "b" else 0)
    octave = int(m.group(3))
    return (octave + 1) * 12 + base + acc


def pcm16_sha256(wav_path: Path) -> str:
    data, sr = sf.read(wav_path, dtype="int16", always_2d=False)
    h = hashlib.sha256()
    h.update(str(sr).encode("ascii"))
    h.update(data.tobytes())
    return h.hexdigest()


def audit_split(split_name: str, csv_path: Path, wav_dir: Path, expected_sr: int) -> tuple[dict, dict[str, str]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = reader.fieldnames or []
        missing_cols = [c for c in REQUIRED_COLS if c not in cols]
        if missing_cols:
            raise ValueError(f"{split_name}: missing required DiffSinger CSV columns: {missing_cols}")
        rows = list(reader)

    wav_files = {p.stem: p for p in wav_dir.glob("*.wav")}
    csv_names = [r["name"] for r in rows]
    missing_wavs = sorted(set(csv_names) - set(wav_files))
    extra_wavs = sorted(set(wav_files) - set(csv_names))

    rms_vals = []
    total_frames = 0
    weighted_ms = 0.0
    errors = []
    pcm_hashes: dict[str, str] = {}
    phone_counts: Counter[str] = Counter()
    pitch_zones = {
        "below_C4": 0.0,
        "C4_to_below_G4": 0.0,
        "G4_to_below_C5": 0.0,
        "C5_through_F5": 0.0,
        "above_F5": 0.0,
    }
    total_sec = 0.0

    for row in rows:
        name = row["name"]
        wp = wav_files.get(name)
        if wp is None:
            continue
        x, sr = sf.read(wp, dtype="float64", always_2d=False)
        if sr != expected_sr:
            errors.append(f"{name}: sample_rate={sr} (expected {expected_sr})")
        if x.ndim != 1:
            errors.append(f"{name}: channels={x.shape[1]} (expected mono)")
            x = x.mean(axis=1)
        if len(x) == 0 or not np.isfinite(x).all():
            errors.append(f"{name}: empty or non-finite audio")
            continue
        ms = float(np.mean(x * x))
        if ms <= 0.0:
            errors.append(f"{name}: silent audio")
            continue

        total_frames += len(x)
        weighted_ms += len(x) * ms
        total_sec += len(x) / sr
        rms_vals.append(10.0 * math.log10(ms))
        pcm_hashes[name] = pcm16_sha256(wp)

        for ph in row["ph_seq"].split():
            if ph not in ("SP", "AP"):
                phone_counts[ph] += 1

        notes = row["note_seq"].split()
        durs = row["note_dur"].split()
        if len(notes) != len(durs):
            errors.append(f"{name}: note_seq ({len(notes)}) != note_dur ({len(durs)})")
        else:
            for nt, dr in zip(notes, durs):
                midi = note_to_midi(nt)
                if midi is None:
                    continue
                d_sec = float(dr)
                if midi < 60:
                    pitch_zones["below_C4"] += d_sec
                elif midi < 67:
                    pitch_zones["C4_to_below_G4"] += d_sec
                elif midi < 72:
                    pitch_zones["G4_to_below_C5"] += d_sec
                elif midi <= 77:
                    pitch_zones["C5_through_F5"] += d_sec
                else:
                    pitch_zones["above_F5"] += d_sec

    qs = np.percentile(rms_vals, [10, 25, 50, 75, 90]).tolist() if rms_vals else [0.0] * 5
    sample_weighted_rms = round(10.0 * math.log10(weighted_ms / max(total_frames, 1)), 2) if total_frames else None
    summary = {
        "clips": len(rows),
        "seconds": round(total_sec, 3),
        "minutes": round(total_sec / 60.0, 3),
        "missing_wavs": missing_wavs,
        "extra_wavs": extra_wavs,
        "audio_errors": errors,
        "rms_dbfs": {
            "clip_median": round(qs[2], 2),
            "clip_p10_p25_p50_p75_p90": [round(v, 2) for v in qs],
            "sample_weighted": sample_weighted_rms,
        },
        "pitch_note_seq_seconds": {k: round(v, 2) for k, v in pitch_zones.items()},
        "unique_phonemes": len(phone_counts),
        "phoneme_counts": dict(sorted(phone_counts.items())),
        "rare_phonemes_lt20": {k: v for k, v in sorted(phone_counts.items(), key=lambda kv: kv[1]) if v < 20},
    }
    return summary, pcm_hashes


def check_7way_leakage(prov_path: Path) -> dict[str, list[str]]:
    data = json.loads(prov_path.read_text(encoding="utf-8-sig"))
    items = data.get("items", data if isinstance(data, list) else [])
    buckets: dict[str, dict[str, set[str]]] = {
        "train": {k: set() for k in SEVEN_LEAK_KEYS},
        "validation": {k: set() for k in SEVEN_LEAK_KEYS},
    }
    for r in items:
        sp = r.get("split")
        if sp not in buckets:
            continue
        for k in SEVEN_LEAK_KEYS:
            val = r.get(k)
            if isinstance(val, list):
                buckets[sp][k].update(str(v).strip().lower() for v in val if v)
            elif val:
                buckets[sp][k].add(str(val).strip().lower())
    return {
        k: sorted(buckets["train"][k] & buckets["validation"][k])
        for k in SEVEN_LEAK_KEYS
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="DiffSinger corpus integrity, RMS consistency, pitch/phoneme, and 7-way leakage auditor.")
    ap.add_argument("--train-csv", type=Path, required=True)
    ap.add_argument("--train-wavs", type=Path, required=True)
    ap.add_argument("--val-csv", type=Path, required=True)
    ap.add_argument("--val-wavs", type=Path, required=True)
    ap.add_argument("--provenance", type=Path, default=None, help="Optional provenance.json for 7-way cross-split leakage check.")
    ap.add_argument("--sample-rate", type=int, default=EXPECTED_SR)
    ap.add_argument("--max-rms-delta-db", type=float, default=3.0, help="Warn if |val_median_rms - train_median_rms| exceeds this dB threshold.")
    ap.add_argument("--output", type=Path, required=True)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    tr_sum, tr_hashes = audit_split("train", args.train_csv, args.train_wavs, args.sample_rate)
    va_sum, va_hashes = audit_split("validation", args.val_csv, args.val_wavs, args.sample_rate)

    # Global PCM16 SHA-256 deduplication across train + val
    by_hash: dict[str, list[str]] = {}
    for split_tag, hmap in (("train", tr_hashes), ("validation", va_hashes)):
        for cid, dig in hmap.items():
            by_hash.setdefault(dig, []).append(f"{split_tag}:{cid}")
    duplicate_pcm = {h: cids for h, cids in by_hash.items() if len(cids) > 1}

    rms_delta = round(va_sum["rms_dbfs"]["clip_median"] - tr_sum["rms_dbfs"]["clip_median"], 2)
    leakage = check_7way_leakage(args.provenance) if args.provenance else None

    warnings = []
    if duplicate_pcm:
        warnings.append(f"Found {len(duplicate_pcm)} duplicate PCM16 hashes across splits!")
    if abs(rms_delta) > args.max_rms_delta_db:
        warnings.append(
            f"Train vs Val median RMS mismatch is {rms_delta:+.2f} dB (> {args.max_rms_delta_db:.1f} dB). "
            "Check acoustic domain alignment instead of blindly normalizing loudness."
        )
    if leakage and any(leakage.values()):
        leaked_keys = [k for k, v in leakage.items() if v]
        warnings.append(f"Cross-split leakage detected in provenance keys: {leaked_keys}")
    if tr_sum["missing_wavs"] or va_sum["missing_wavs"] or tr_sum["audio_errors"] or va_sum["audio_errors"]:
        warnings.append("Structural WAV/CSV errors detected; see split details.")

    report = {
        "audit_passed": len(warnings) == 0,
        "warnings": warnings,
        "total_clips": tr_sum["clips"] + va_sum["clips"],
        "total_seconds": round(tr_sum["seconds"] + va_sum["seconds"], 3),
        "total_minutes": round((tr_sum["seconds"] + va_sum["seconds"]) / 60.0, 3),
        "duplicate_pcm_count": len(duplicate_pcm),
        "duplicate_pcm_groups": duplicate_pcm,
        "val_minus_train_median_rms_db": rms_delta,
        "cross_split_7way_intersections": leakage,
        "train": tr_sum,
        "validation": va_sum,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    status = "PASS" if report["audit_passed"] else "WARN/FAIL"
    print(
        f"[CorpusAudit] {status} | train={tr_sum['clips']} ({tr_sum['minutes']:.2f}m, med={tr_sum['rms_dbfs']['clip_median']} dBFS) | "
        f"val={va_sum['clips']} ({va_sum['minutes']:.2f}m, med={va_sum['rms_dbfs']['clip_median']} dBFS) | "
        f"delta={rms_delta:+.2f} dB | dup_pcm={len(duplicate_pcm)} -> {args.output}"
    )
    for w in warnings:
        print(f"  [!] {w}")


if __name__ == "__main__":
    main()
