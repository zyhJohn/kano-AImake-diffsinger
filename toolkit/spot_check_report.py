#!/usr/bin/env python3
"""Risk-sorted anti-cherry-picking HTML & M3U8 spot-check generator.

Implements ADR-08:
- Sorts clips strictly in DESCENDING order of physical `risk_score` (most borderline first).
- Displays all 4D physical metrics directly on each audio card so the human reviewer can
  spot the exact empirical cutoff (e.g., "#15 FAIL / #16 PASS").
- Exports human PASS/FAIL/UNCERTAIN decisions cleanly as JSON.
"""
from __future__ import annotations

import argparse
from html import escape
import json
import os
from pathlib import Path
from urllib.parse import quote


def fmt(val, suffix: str = "", digits: int = 2) -> str:
    if val is None or val == "":
        return "—"
    try:
        return f"{float(val):.{digits}f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def build_html(items: list[dict], wav_dir: Path, output_dir: Path, title: str) -> str:
    cards = []
    for idx, row in enumerate(items, 1):
        cid = row["clip_id"]
        wav_path = wav_dir / f"{cid}.wav"
        rel_audio = os.path.relpath(wav_path, output_dir).replace("\\", "/")
        audio_uri = quote(rel_audio, safe="/:")

        verdict = row.get("verdict", "UNKNOWN")
        badge_cls = "pass" if verdict == "PASS" else "reject"
        stereo_warn = (
            ""
            if row.get("dereverb_real_stereo", True)
            else '<span class="pill warn">MONO FALLBACK</span>'
        )
        fails = row.get("failed_gates") or []
        fail_html = (
            f'<div class="fails">Triggered: {escape("; ".join(fails))}</div>'
            if fails
            else ""
        )

        card = f"""
        <article class="card" data-cid="{escape(cid)}" data-idx="{idx}">
          <header class="card-head">
            <div class="title-row">
              <span class="rank">#{idx:02d}</span>
              <code class="cid">{escape(cid)}</code>
              <span class="pill {badge_cls}">{escape(verdict)}</span>
              {stereo_warn}
            </div>
            <div class="meta-row">
              <span>Risk: <strong>{fmt(row.get('risk_score'), '', 3)}</strong> ({escape(str(row.get('worst_dimension', '—')))})</span>
              <span>Dur: <strong>{fmt(row.get('duration_seconds'), 's', 2)}</strong></span>
              <span>RMS: <strong>{fmt(row.get('clip_rms_dbfs'), ' dBFS', 1)}</strong></span>
            </div>
          </header>
          <div class="metrics">
            <span>A·Wet: <b>{fmt(row.get('dereverb_wet_energy_pct'), '%', 2)}</b></span>
            <span>A·Pk500: <b>{fmt(row.get('dereverb_peak_500ms_pct'), '%', 1)}</b></span>
            <span>A·PostV: <b>{fmt(row.get('dereverb_post_vowel_ratio_db'), ' dB', 1)}</b></span>
            <span>B·KarSt: <b>{fmt(row.get('karaoke_stereo_backing_energy_pct'), '%', 2)}</b></span>
            <span>B·S/M: <b>{fmt(row.get('side_to_mid_db'), ' dB', 1)}</b></span>
            <span>C·Mahal: <b>{fmt(row.get('timbre_mahalanobis'), '', 2)}</b></span>
            <span>D·pSNR: <b>{fmt(row.get('pause_snr_db'), ' dB', 1)}</b></span>
            <span>D·Drop150: <b>{fmt(row.get('drop150_med_db'), ' dB', 1)}</b></span>
            <span>D·H/T: <b>{fmt(row.get('head_margin_db'), '', 1)}/{fmt(row.get('tail_margin_db'), ' dB', 1)}</b></span>
          </div>
          {fail_html}
          <audio controls preload="metadata" src="{audio_uri}"></audio>
          <div class="controls">
            <button type="button" class="btn-pass" onclick="decide('{escape(cid)}','PASS')">PASS</button>
            <button type="button" class="btn-fail" onclick="decide('{escape(cid)}','FAIL')">FAIL</button>
            <button type="button" class="btn-unc" onclick="decide('{escape(cid)}','UNCERTAIN')">UNCERTAIN</button>
            <input type="text" class="note" placeholder="Optional note (reverb / harmony / cut / text...)" oninput="setNote('{escape(cid)}', this.value)" />
            <span class="status" id="st-{escape(cid)}">UNREVIEWED</span>
          </div>
        </article>
        """
        cards.append(card)

    total_sec = sum(float(r.get("duration_seconds") or 0.0) for r in items)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{escape(title)}</title>
  <style>
    :root {{ --bg:#0f1419; --card:#171f27; --border:#2b3643; --text:#e6edf3; --muted:#8b949e; --pass:#238636; --fail:#da3633; --unc:#d29922; }}
    body {{ font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--text); margin:0; padding:20px; line-height:1.45; }}
    .topbar {{ position:sticky; top:0; z-index:10; background:#0f1419ee; backdrop-filter:blur(6px); border-bottom:1px solid var(--border); padding:12px 0; margin-bottom:18px; display:flex; flex-wrap:wrap; gap:12px; align-items:center; justify-content:space-between; }}
    .summary {{ color:var(--muted); font-size:14px; }}
    .actions button {{ background:#1f6feb; color:#fff; border:none; border-radius:6px; padding:8px 14px; cursor:pointer; font-weight:600; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:14px; }}
    .card.dec-PASS {{ border-left:5px solid var(--pass); }}
    .card.dec-FAIL {{ border-left:5px solid var(--fail); }}
    .card.dec-UNCERTAIN {{ border-left:5px solid var(--unc); }}
    .title-row {{ display:flex; align-items:center; gap:8px; flex-wrap:wrap; }}
    .rank {{ font-weight:700; color:#79c0ff; }}
    .cid {{ font-size:14px; background:#0d1117; padding:2px 6px; border-radius:4px; }}
    .pill {{ font-size:11px; font-weight:700; padding:2px 7px; border-radius:999px; text-transform:uppercase; }}
    .pill.pass {{ background:#1f4428; color:#56d364; }}
    .pill.reject {{ background:#4c1d1d; color:#ff7b72; }}
    .pill.warn {{ background:#4a3500; color:#e3b341; }}
    .meta-row {{ display:flex; gap:16px; flex-wrap:wrap; font-size:13px; color:var(--muted); margin-top:4px; }}
    .metrics {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(150px, 1fr)); gap:6px 10px; margin:10px 0; font-size:12px; color:var(--muted); background:#0d1117; padding:8px 10px; border-radius:6px; }}
    .metrics b {{ color:var(--text); }}
    .fails {{ font-size:12px; color:#ff7b72; margin-bottom:8px; }}
    audio {{ width:100%; height:36px; margin:6px 0 10px; }}
    .controls {{ display:flex; gap:8px; flex-wrap:wrap; align-items:center; }}
    .controls button {{ border:1px solid var(--border); background:#21262d; color:var(--text); border-radius:6px; padding:5px 11px; cursor:pointer; font-weight:600; }}
    .controls button.btn-pass:hover {{ background:var(--pass); }}
    .controls button.btn-fail:hover {{ background:var(--fail); }}
    .controls button.btn-unc:hover {{ background:var(--unc); color:#000; }}
    .note {{ flex:1; min-width:200px; background:#0d1117; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:6px 9px; font-size:13px; }}
    .status {{ font-size:12px; font-weight:700; min-width:90px; text-align:right; color:var(--muted); }}
  </style>
</head>
<body>
  <div class="topbar">
    <div>
      <h2 style="margin:0 0 4px 0;">{escape(title)}</h2>
      <div class="summary" id="counts">
        Sorted by <b>highest physical risk first</b> (anti-cherry-picking) · {len(items)} clips ({total_sec/60:.2f} min)
      </div>
    </div>
    <div class="actions">
      <button type="button" onclick="exportDecisions()">Export human_decisions.json</button>
    </div>
  </div>
  {''.join(cards)}
  <script>
    const STORAGE_KEY = 'diffsinger_spot_check_' + location.pathname;
    const state = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{{}}');
    function save() {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); updateCounts(); }}
    function decide(cid, label) {{
      state[cid] = Object.assign({{}}, state[cid] || {{}}, {{ label, ts: new Date().toISOString() }});
      renderCard(cid);
      save();
    }}
    function setNote(cid, note) {{
      state[cid] = Object.assign({{}}, state[cid] || {{}}, {{ note }});
      save();
    }}
    function renderCard(cid) {{
      const card = document.querySelector(`.card[data-cid="${{CSS.escape(cid)}}"]`);
      if (!card) return;
      card.classList.remove('dec-PASS', 'dec-FAIL', 'dec-UNCERTAIN');
      const rec = state[cid] || {{}};
      if (rec.label) card.classList.add('dec-' + rec.label);
      const st = document.getElementById('st-' + cid);
      if (st) st.textContent = rec.label || 'UNREVIEWED';
      const inp = card.querySelector('.note');
      if (inp && rec.note && inp.value !== rec.note) inp.value = rec.note;
    }}
    function updateCounts() {{
      const vals = Object.values(state);
      const p = vals.filter(v => v.label === 'PASS').length;
      const f = vals.filter(v => v.label === 'FAIL').length;
      const u = vals.filter(v => v.label === 'UNCERTAIN').length;
      document.getElementById('counts').innerHTML =
        `Risk-descending · {len(items)} clips ({total_sec/60:.2f} min) · Reviewed: <b>${{p+f+u}}</b> (PASS=${{p}}, FAIL=${{f}}, UNCERTAIN=${{u}})`;
    }}
    function exportDecisions() {{
      const out = {{ exported_at: new Date().toISOString(), decisions: state }};
      const blob = new Blob([JSON.stringify(out, null, 2)], {{ type: 'application/json' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'human_decisions.json';
      a.click();
    }}
    Object.keys(state).forEach(renderCard);
    updateCounts();
  </script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build risk-sorted HTML & M3U8 spot-check package from 4D physical gate metrics.")
    ap.add_argument("--metrics", type=Path, required=True, help="JSON output from toolkit/physical_gates_4d.py.")
    ap.add_argument("--wav-dir", type=Path, required=True, help="Directory containing candidate mono WAV files.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory for spot_check.html and spot_check.m3u8.")
    ap.add_argument("--only-passed", action="store_true", help="Include only clips with verdict == PASS.")
    ap.add_argument("--limit", type=int, default=0, help="Optional max number of highest-risk clips to include (0 = all).")
    ap.add_argument("--title", type=str, default="DiffSinger Risk-Sorted Spot Check", help="HTML report title.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    data = json.loads(args.metrics.read_text(encoding="utf-8-sig"))
    items = list(data.get("items", []))
    if args.only_passed:
        items = [r for r in items if r.get("verdict") == "PASS"]

    items.sort(key=lambda r: (-float(r.get("risk_score") or 0.0), r["clip_id"]))
    if args.limit > 0:
        items = items[: args.limit]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    html_path = args.output_dir / "spot_check.html"
    m3u_path = args.output_dir / "spot_check.m3u8"

    html_path.write_text(build_html(items, args.wav_dir, args.output_dir, args.title), encoding="utf-8")

    m3u_lines = ["#EXTM3U"]
    for idx, r in enumerate(items, 1):
        cid = r["clip_id"]
        dur = int(round(float(r.get("duration_seconds") or 0.0)))
        rel = os.path.relpath(args.wav_dir / f"{cid}.wav", args.output_dir).replace("\\", "/")
        m3u_lines.append(f"#EXTINF:{dur},#{idx:02d} risk={r.get('risk_score', 0):.3f} {cid}")
        m3u_lines.append(rel)
    m3u_path.write_text("\n".join(m3u_lines) + "\n", encoding="utf-8")

    print(f"[SpotCheck] Wrote {len(items)} risk-sorted clips -> {html_path} & {m3u_path}")


if __name__ == "__main__":
    main()
