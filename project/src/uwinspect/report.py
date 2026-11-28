"""Visual outputs for Stage C, so every step can be SEEN, not only measured.

Per clip:
  steps_f<frame>.jpg   what each processing step does to one keyframe
  comparison.jpg       keyframes (rows) x branches (columns) with check results
  gains.png            raw per-frame colour gains vs the smoothed gains actually used
  preview.mp4          side-by-side video of all branches (to judge flicker by eye)
Overall:
  report/stage_c_report.html   everything above with tables and plain explanations
"""
from __future__ import annotations

import html
from pathlib import Path

import cv2
import numpy as np

from . import video_io
from .enhance.branches import _weights, bilateral, clahe_luminance, fuse
from .enhance.colour import apply_gains
from .quality.indicators import resize_to_width

GREEN, RED, GREY = (60, 180, 60), (40, 40, 220), (150, 150, 150)


def _label(img: np.ndarray, lines: list[str], colour=(255, 255, 255), bar=None) -> np.ndarray:
    h = 18 * len(lines) + 8
    top = np.full((h, img.shape[1], 3), 30, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(top, t, (6, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.48, colour, 1, cv2.LINE_AA)
    out = np.vstack([top, img])
    if bar is not None:
        cv2.rectangle(out, (0, 0), (out.shape[1] - 1, out.shape[0] - 1), bar, 4)
    return out


def _tile(img, width):
    h, w = img.shape[:2]
    return cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def _grid(rows: list[list[np.ndarray]]) -> np.ndarray:
    hmax = [max(t.shape[0] for t in r) for r in rows]
    padded = [[np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in r] for r, h in zip(rows, hmax)]
    width = max(sum(t.shape[1] for t in r) for r in padded)
    lines = [np.hstack(r) for r in padded]
    lines = [np.pad(l_, ((0, 0), (0, width - l_.shape[1]), (0, 0))) for l_ in lines]
    return np.vstack(lines)


def step_by_step(frame, gains, noise_sigma, ec, width=420) -> np.ndarray:
    wb = apply_gains(frame, gains)
    denoise = noise_sigma > ec.denoise_min_sigma
    dn = bilateral(wb, noise_sigma, ec) if denoise else wb
    ce = clahe_luminance(dn, ec.clahe_clip_limit, ec.clahe_tiles, ec.clahe_strength)
    ins = [wb.astype(np.float32) / 255, ce.astype(np.float32) / 255]
    ws = [_weights(x, ec.fusion_exposedness_sigma) for x in ins]
    tot = ws[0] + ws[1] + 1e-6
    fused = np.clip(fuse(ins, ws, ec.fusion_levels) * 255 + 0.5, 0, 255).astype(np.uint8)
    def wmap(w):  # share of the final pixel taken from this input, stretched for visibility
        r = w / tot
        r = (r - r.min()) / (r.max() - r.min() + 1e-6)
        return cv2.applyColorMap((r * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    g = gains[::-1]
    panels = [
        (frame, ["0  ORIGINAL (evidence)", "decoded camera frame"]),
        (wb, ["1  COLOUR CORRECTION", f"gains R {g[0]:.2f}  G {g[1]:.2f}  B {g[2]:.2f}"]),
        (dn, ["2  EDGE-PRESERVING DENOISE",
              f"bilateral, noise {noise_sigma:.1f}" if denoise else f"skipped: noise {noise_sigma:.1f} low"]),
        (ce, ["3  CLAHE ON LUMINANCE", "= CONSERVATIVE branch result"]),
        (wmap(ws[0]), ["4a FUSION WEIGHT: input 1 (stretched)", "yellow = more from colour-corrected"]),
        (wmap(ws[1]), ["4b FUSION WEIGHT: input 2 (stretched)", "yellow = more from contrast-enhanced"]),
        (fused, ["5  MULTISCALE FUSION", "= CONSERVATIVE_FUSION result"]),
    ]
    tiles = [_label(_tile(img, width), txt) for img, txt in panels]
    return _grid([tiles[:4], tiles[4:]])


def comparison_sheet(root: Path, res: dict, active, width=320) -> np.ndarray:
    sel = res["selection"]["selected_branch"]
    names = [b.name for b in active]
    rows = []
    n_kf = len(res["branches"]["original"]["keyframes"])
    for k in range(n_kf):
        row = []
        for n in names:
            b = res["branches"][n]
            img = cv2.imread(str(root / b["keyframes"][k]))
            km = b["keyframe_metrics"][k]
            lines = [f"{n}{'  << SELECTED' if n == sel else ''}",
                     f"frame {km['frame']}  structure {km['structure']:.2f}  edges {km['edge_recall']:.2f}",
                     f"UCIQE {km['uciqe']:.3f}  UIQM {km['uiqm']:.2f}"]
            bar = GREEN if n == sel else (GREY if b["passed"] else RED)
            row.append(_label(_tile(img, width), lines, bar=bar))
        rows.append(row)
    return _grid(rows)


def gains_chart(gains_raw: np.ndarray, gains: np.ndarray, w=720, h=260) -> np.ndarray:
    img = np.full((h, w, 3), 255, np.uint8)
    lo = min(gains_raw.min(), gains.min(), 0.9)
    hi = max(gains_raw.max(), gains.max(), 1.1)
    pad = 30
    def pt(i, v):
        x = pad + (w - 2 * pad) * i / max(1, len(gains) - 1)
        y = h - pad - (h - 2 * pad) * (v - lo) / (hi - lo)
        return int(x), int(y)
    y1 = pt(0, 1.0)[1]
    cv2.line(img, (pad, y1), (w - pad, y1), (200, 200, 200), 1)
    cv2.putText(img, "1.0", (2, y1 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)
    cols = [(200, 80, 0), (0, 150, 0), (0, 0, 210)]  # B, G, R in BGR
    for c in range(3):
        for i in range(len(gains) - 1):
            cv2.line(img, pt(i, gains_raw[i, c]), pt(i + 1, gains_raw[i + 1, c]),
                     tuple(int(x * 0.35 + 165) for x in cols[c]), 1)
        for i in range(len(gains) - 1):
            cv2.line(img, pt(i, gains[i, c]), pt(i + 1, gains[i + 1, c]), cols[c], 2, cv2.LINE_AA)
    cv2.putText(img, "colour gains per frame: thin = measured per frame, thick = smoothed (used)",
                (pad, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.putText(img, f"lo {lo:.2f}  hi {hi:.2f}   blue/green/red lines = B/G/R gain",
                (pad, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
    return img


def preview_video(root: Path, res: dict, active, src: dict, fps: float, width=None) -> Path | None:
    clip = res["clip"]
    names = [b.name for b in active]
    width = width or (480 if len(names) <= 3 else 320)  # keep the video under ~2000 px wide
    vids = {n: res["branches"][n].get("video", "") for n in names}
    if any(n != "original" and not vids[n].endswith(".mkv") for n in names):
        return None
    v = src["video"]
    a, b = clip["context_start_frame"], clip["context_end_frame"]
    orig_iter = (f for i, f in video_io.VideoDecoder(root / src["original_relpath"], v["width"],
                                                     v["height"], v["stream_index"]) if a <= i < b)
    iters = {n: orig_iter if n == "original" else
             (f for _, f in video_io.VideoDecoder(root / vids[n], v["width"], v["height"], 0))
             for n in names}
    out_path = root / "clips" / clip["clip_id"] / "preview.mp4"
    writer = None
    sel = res["selection"]["selected_branch"]
    for j in range(b - a):
        try:
            panels = [_label(_tile(next(iters[n]), width),
                             [f"{n}{'  (selected)' if n == sel else ''}", f"frame {a + j}"])
                      for n in names]
        except StopIteration:
            break
        frame = np.hstack(panels)
        frame = frame[: frame.shape[0] // 2 * 2, : frame.shape[1] // 2 * 2]
        if writer is None:
            writer = video_io.VideoWriter(out_path, frame.shape[1], frame.shape[0], fps,
                                          codec="h264_preview")
        writer.write(np.ascontiguousarray(frame))
    if writer:
        writer.close()
        return out_path
    return None


def build_stage_c_report(root: Path, results: list[dict], active, cfg, fps) -> list[Path]:
    from .provenance import read_json
    src = read_json(root / "metadata" / "source.json")
    files: list[Path] = []
    sections = []
    for res in results:
        clip = res["clip"]
        cid = clip["clip_id"]
        cdir = root / "clips" / cid
        kfs = res["branches"]["original"].get("keyframes", [])
        step_rel = None
        if kfs:
            kf_idx = res["branches"]["original"]["keyframe_metrics"][0]["frame"]
            frame = cv2.imread(str(root / kfs[0]))
            gains = np.loadtxt(cdir / "gains.csv", delimiter=",", skiprows=1)
            row = gains[gains[:, 0] == kf_idx][0]
            img = step_by_step(frame, row[4:7], res["context"]["noise_sigma"], cfg.enhance)
            p = cdir / f"steps_f{kf_idx:07d}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            files.append(p)
            step_rel = p.relative_to(root).as_posix()
            g = np.loadtxt(cdir / "gains.csv", delimiter=",", skiprows=1)
            cv2.imwrite(str(cdir / "gains.png"), gains_chart(g[:, 1:4], g[:, 4:7]))
            files.append(cdir / "gains.png")
            comp = comparison_sheet(root, res, active)
            cv2.imwrite(str(cdir / "comparison.jpg"), comp, [cv2.IMWRITE_JPEG_QUALITY, 90])
            files.append(cdir / "comparison.jpg")
        prev = preview_video(root, res, active, src, fps)
        if prev:
            files.append(prev)
        sections.append(_html_section(root, res, step_rel, prev))
    page = root / "report" / "stage_c_report.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(_html_page(src, results, sections), encoding="utf-8")
    files.append(page)
    return files


def _embed(path: Path, mime: str) -> str:
    """Data URI, so the report is ONE self-contained file (portable, shareable)."""
    import base64
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def _fmt(x, nd=3):
    return "–" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def _html_section(root: Path, res: dict, step_rel, prev) -> str:
    c, sel = res["clip"], res["selection"]
    cid = c["clip_id"]
    rows = []
    for name, b in res["branches"].items():
        if not b["available"]:
            rows.append(f"<tr class='na'><td>{name}</td><td colspan='8'>not available: "
                        f"{html.escape(b['unavailable_reason'])}</td></tr>")
            continue
        m = b["metrics"]
        status = "SELECTED" if name == sel["selected_branch"] else ("pass" if b["passed"] else "FAIL")
        cls = {"SELECTED": "sel", "pass": "ok", "FAIL": "bad"}[status]
        rows.append(
            f"<tr class='{cls}'><td>{name}</td><td>{_fmt(m['structure'])}</td>"
            f"<td>{_fmt(m['edge_recall'])}</td><td>{_fmt(m['new_edge_ratio'], 2)}</td>"
            f"<td>{_fmt(m['new_clipping'], 4)}</td><td>{_fmt(m['extra_flicker_l'], 2)}</td>"
            f"<td>{_fmt(m['extra_flicker_ab'], 2)}</td><td>{_fmt(m['uciqe'])} / {_fmt(m['uiqm'], 2)}</td>"
            f"<td>{status}{'<br><small>' + html.escape('; '.join(b['failures'])) + '</small>' if b['failures'] else ''}</td></tr>")
    def rel(p: str) -> str:
        return _embed(root / p, "image/png" if p.endswith(".png") else "image/jpeg")
    vid = (f"<video controls muted loop src='{_embed(Path(prev), 'video/mp4')}'></video>"
           if prev else "<p><i>preview needs store = full</i></p>")
    return f"""
<section>
<h2>{cid} <small>frames {c['start_frame']}–{c['end_frame'] - 1}, {c['t_start_s']:.2f}–{c['t_end_s']:.2f} s</small></h2>
<p><b>Stage B said:</b> condition <code>{c['condition']}</code>, cast <code>{c['dominant_cast']}</code>
({html.escape('; '.join(c['condition_reasons']))}) → hint <code>{c['initial_branch_hint']}</code>.
<b>Colour notes:</b> {html.escape(', '.join(res['context']['gain_notes']) or 'none')}.
<b>Noise σ:</b> {res['context']['noise_sigma']:.2f}</p>
<p><b>Selection:</b> <code>{sel['selected_branch']}</code>{' — <b>needs human review</b>' if sel['needs_human_review'] else ''}<br>
<small>{' → '.join(html.escape(t) for t in sel['trace'])}</small></p>
<table><tr><th>branch</th><th>structure</th><th>edge recall</th><th>new edges</th><th>new clipping</th>
<th>extra flicker L</th><th>extra flicker ab</th><th>UCIQE / UIQM</th><th>result</th></tr>
{''.join(rows)}</table>
<h3>What each step does (one keyframe)</h3>
{f"<img src='{rel(step_rel)}'>" if step_rel else ''}
<h3>All branches on all keyframes</h3>
<img src='{rel(f"clips/{cid}/comparison.jpg")}'>
<h3>Colour gains over time</h3>
<img class='small' src='{rel(f"clips/{cid}/gains.png")}'>
<h3>Side-by-side video</h3>
{vid}
</section>"""


def _html_page(src, results, sections) -> str:
    n_sel = {}
    for r in results:
        n_sel[r["selection"]["selected_branch"]] = n_sel.get(r["selection"]["selected_branch"], 0) + 1
    summary = ", ".join(f"{k}: {v}" for k, v in n_sel.items())
    return f"""<!doctype html><html><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width, initial-scale=1'>
<title>Stage C report</title><style>
body{{font-family:Segoe UI,Arial,sans-serif;margin:16px;background:#f6f7f9;color:#1d2330;max-width:1700px}}
section{{background:#fff;border-radius:8px;padding:12px 18px;margin:16px 0;box-shadow:0 1px 3px #0002;overflow-x:auto}}
img{{max-width:100%;border-radius:4px}} img.small{{max-width:720px}} video{{max-width:100%}}
table{{border-collapse:collapse;font-size:13px;margin:8px 0}} td,th{{border:1px solid #d5d8de;padding:4px 8px;text-align:center}}
tr.sel td{{background:#d9f2dc;font-weight:600}} tr.bad td{{background:#fbe0e0}} tr.na td{{color:#888;text-align:left}}
code{{background:#eef0f4;padding:1px 4px;border-radius:3px}} .box{{background:#eef4ff;padding:10px 14px;border-radius:6px}}
</style></head><body>
<h1>Stage C: selective enhancement report</h1>
<p>Source <code>{html.escape(src['original_relpath'])}</code> · {src['video']['width']}×{src['video']['height']}
· sha256 <code>{src['hash'][:16]}…</code> · {len(results)} clips · selected: {summary}</p>
<div class='box'><b>How to read this page.</b>
Each clip is processed by every available branch. <b>structure</b> (1 = same texture as the original,
brightness and contrast changes ignored) and <b>edge recall</b> (share of the original's edges still present)
must stay high, or the method may be hiding or inventing detail. <b>new clipping</b> = detail burnt to pure
black or white. <b>extra flicker</b> = brightness or colour jumps between frames that the original does not have.
UCIQE / UIQM are shown for reference only; they do not decide.
Green = selected, red = failed a safety check. Selection is preliminary; Stage E decides.</div>
{''.join(sections)}
</body></html>"""
