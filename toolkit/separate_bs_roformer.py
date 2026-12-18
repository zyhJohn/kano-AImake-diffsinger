#!/usr/bin/env python3
"""Single-step BS-RoFormer vocal separation wrapper for DiffSinger datasets.

Enforces ADR-02 / ADR-03 / ADR-04 / ADR-05:
- Uses ONLY single-step BS-RoFormer (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`).
- Preserves original unnormalized loudness (`level_normalized = false`).
- Saves BOTH:
    1. `stereo_vocals/<stem>.wav` (44.1 kHz, real 2-channel stereo) for read-only 4D physical metering.
    2. `mono_vocals/<stem>.wav`   (44.1 kHz, mono PCM16) for DiffSinger slicing & training.
- Never applies destructive Karaoke or De-Reverb post-processing to training audio.
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
import soundfile as sf

DEFAULT_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".wma"}
TARGET_SR = 44_100


def discover_audio_files(input_dir: Path) -> list[Path]:
    files = [
        p for p in sorted(input_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS
    ]
    return files


def find_vocals_output(output_paths: list[str], tmp_dir: Path) -> Path:
    resolved = []
    for raw in output_paths:
        p = Path(raw)
        if not p.is_absolute():
            p = tmp_dir / p
        if p.is_file():
            resolved.append(p)
    for p in resolved:
        if "vocal" in p.name.lower() and "instrumental" not in p.name.lower():
            return p
    if len(resolved) == 1:
        return resolved[0]
    raise FileNotFoundError(f"Could not identify vocals stem among: {[str(p) for p in resolved]}")


def write_lossless_outputs(vocals_wav: Path, stereo_out: Path, mono_out: Path) -> dict:
    data, sr = sf.read(vocals_wav, dtype="float32", always_2d=True)
    if sr != TARGET_SR:
        raise ValueError(
            f"Expected {TARGET_SR} Hz output from BS-RoFormer, got {sr} Hz for {vocals_wav.name}. "
            "Resample raw input to 44.1 kHz before separation."
        )
    if data.shape[1] != 2:
        raise ValueError(
            f"Expected 2-channel stereo output for physical metering, got {data.shape[1]} channels."
        )

    stereo_out.parent.mkdir(parents=True, exist_ok=True)
    mono_out.parent.mkdir(parents=True, exist_ok=True)

    # Preserve exact unnormalized levels (no peak/RMS normalization)
    sf.write(stereo_out, data, sr, subtype="PCM_16")
    mono = data.mean(axis=1, dtype=np.float64).astype(np.float32)
    sf.write(mono_out, mono, sr, subtype="PCM_16")

    lr_diff = float(np.max(np.abs(data[:, 0] - data[:, 1])))
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2) + 1e-18))
    rms_dbfs = round(20.0 * float(np.log10(max(rms, 1e-12))), 3)
    return {
        "sample_rate": sr,
        "frames": int(data.shape[0]),
        "duration_seconds": round(data.shape[0] / sr, 4),
        "real_stereo_lr_max_diff": round(lr_diff, 6),
        "mono_rms_dbfs": rms_dbfs,
        "level_normalized": False,
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Single-step BS-RoFormer vocal separation preserving real stereo stems + mono PCM16 WAVs."
    )
    ap.add_argument("--input-dir", type=Path, required=True, help="Directory of raw source songs/streams.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory (creates stereo_vocals/ and mono_vocals/).")
    ap.add_argument("--model-dir", type=Path, required=True, help="Directory containing BS-RoFormer checkpoint + YAML.")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL, help=f"Separator checkpoint filename (default: {DEFAULT_MODEL}).")
    ap.add_argument("--overwrite", action="store_true", help="Re-separate files even if outputs already exist.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input directory not found: {args.input_dir}")

    files = discover_audio_files(args.input_dir)
    if not files:
        raise SystemExit(f"No supported audio files found in {args.input_dir}")

    try:
        import torch
        from audio_separator.separator import Separator
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency for GPU separation. Install PyTorch CUDA + audio-separator "
            "(see toolkit/requirements-toolkit.txt)."
        ) from exc

    stereo_dir = args.output_dir / "stereo_vocals"
    mono_dir = args.output_dir / "mono_vocals"
    stereo_dir.mkdir(parents=True, exist_ok=True)
    mono_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    t0 = time.monotonic()

    with tempfile.TemporaryDirectory(prefix="bs_roformer_sep_") as tmp:
        tmp_dir = Path(tmp)
        sep = Separator(
            model_file_dir=str(args.model_dir),
            output_dir=str(tmp_dir),
            output_format="WAV",
            output_single_stem="Vocals",
            use_soundfile=True,
            use_autocast=torch.cuda.is_available(),
            log_level=logging.WARNING,
        )
        print(f"[BS-RoFormer] Loading {args.model} (cuda={torch.cuda.is_available()})...", flush=True)
        sep.load_model(args.model)

        for idx, src in enumerate(files, 1):
            rel_stem = src.relative_to(args.input_dir).with_suffix("")
            safe_name = "__".join(rel_stem.parts)
            stereo_out = stereo_dir / f"{safe_name}.wav"
            mono_out = mono_dir / f"{safe_name}.wav"

            if not args.overwrite and stereo_out.is_file() and mono_out.is_file():
                print(f"[{idx}/{len(files)}] SKIP existing: {safe_name}", flush=True)
                continue

            print(f"[{idx}/{len(files)}] Separating: {src.name}", flush=True)
            out_files = sep.separate(str(src))
            vocals_path = find_vocals_output(out_files, tmp_dir)
            meta = write_lossless_outputs(vocals_path, stereo_out, mono_out)
            manifest_rows.append({
                "source_name": src.name,
                "stem_id": safe_name,
                "model": args.model,
                "stereo_path": str(stereo_out.relative_to(args.output_dir)),
                "mono_path": str(mono_out.relative_to(args.output_dir)),
                **meta,
            })
            # Clean temp stems immediately to save disk space
            for f in tmp_dir.iterdir():
                if f.is_file():
                    f.unlink(missing_ok=True)
                elif f.is_dir():
                    shutil.rmtree(f, ignore_errors=True)

        del sep
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest_path = args.output_dir / "separation_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "single_step_only": True,
                "level_normalized": False,
                "processed_count": len(manifest_rows),
                "elapsed_seconds": round(time.monotonic() - t0, 2),
                "items": manifest_rows,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[BS-RoFormer] Done ({len(manifest_rows)} files in {time.monotonic()-t0:.1f}s) -> {manifest_path}")


if __name__ == "__main__":
    main()
