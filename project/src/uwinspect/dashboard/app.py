"""SUBSEA SOLUTION dashboard (Streamlit). Run with:  uwinspect dashboard  ->  http://localhost:8501
Everything shown is read from the pipeline's saved result files; nothing is simulated."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # never touch the GPU (training may be running)

import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import altair as alt  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from uwinspect.dashboard import data as D  # noqa: E402
from uwinspect.dashboard import style as S  # noqa: E402
from uwinspect.paths import CACHE, DATA, PROJECT_ROOT, RUNS, WORKSPACE  # noqa: E402

st.set_page_config(page_title="SUBSEA SOLUTION · Inspection dashboard", page_icon="🌊", layout="wide",
                   initial_sidebar_state="expanded")
S.apply()

BRANCH_ORDER = ["original", "conservative", "conservative_fusion", "uvenet", "uvenet_s", "undive", "selective"]
CRITERIA = ["corrosion", "defect", "paint_peel", "marine_growth"]
STATUS_ICON = {"done": "✅", "running": "🔄", "starting": "🔄", "in progress": "🔄"}


def status_icon(s: str) -> str:
    for k, v in STATUS_ICON.items():
        if s.startswith(k):
            return v
    return "⛔" if s.startswith("blocked") else "⏳"


def md_file(p: Path):
    if p.is_file():
        st.markdown(p.read_text(encoding="utf-8"))
    else:
        st.info(f"Not produced yet: `{p.name}`")


def bgr(path: Path):
    img = cv2.imread(str(path))
    return None if img is None else img[..., ::-1]


def best_findings() -> tuple[str, str] | None:
    sets = D.findings_sets()
    if not sets:
        return None
    prefer = [s for s in sets if s[0].startswith("R1_") and s[1] == "original"]
    return prefer[0] if prefer else sets[0]


with st.sidebar:
    st.markdown(f"""<div style="padding:0.2rem 0 0.8rem 0">
<div style="font-family:'JetBrains Mono',monospace;font-size:0.68rem;letter-spacing:0.22em;color:{S.CYAN}">
SUBSEA SOLUTION</div>
<div style="font-size:1.05rem;font-weight:500;margin-top:0.2rem">Underwater inspection</div>
<div style="font-size:0.78rem;color:{S.MUTED}">Selective enhancement · defect segmentation</div></div>""",
                unsafe_allow_html=True)


# =====================================================================================
def page_overview():
    S.hero("Final Year Project · COMSATS University Islamabad, Attock",
           "Inspection evidence you can trust,", "from murky ROV video.",
           "Recorded ROV video is preserved as evidence, measured, enhanced only where it helps, validated against "
           "real benchmarks, and turned into located, graded and ranked defect findings.")
    lsui = D.read_csv(WORKSPACE / "stage_e" / "lsui_test400" / "summary.csv")
    fs = best_findings()
    ce = D.cross_eval()
    c = st.columns(4)
    if lsui is not None:
        m = lsui[lsui.metric == "psnr"].set_index("branch")["mean"]
        S.stat(c[0], f"+{m['uvenet'] - m['original']:.1f}", " dB", "Best enhancement gain",
               "UVE-Net vs original, 400 real LSUI pairs")
    if fs:
        inst, imgs, _ = D.findings(*fs)
        if inst is not None:
            S.stat(c[1], f"{len(inst):,}", "", "Findings located", f"on {len(imgs)} real underwater test images")
            S.stat(c[2], f"{(inst.priority == 'P1').sum()}", "", "P1 findings", "highest-priority defects to act on")
    runs = D.detector_runs()
    S.stat(c[3], f"{sum((r / 'eval.json').is_file() for r in runs)}", f" / {len(D.EXPECTED_RUNS)}",
           "Detector models trained", "original, enhanced, mixed, control, selective")

    S.eyebrow("01", "How it works")
    st.markdown("### Preserve. Measure. Enhance. Validate. Detect.")
    t = {x["task"]: x["status"] for x in D.tasks()}

    def state(key):
        s = next((v for k, v in t.items() if k.startswith(key)), "")
        return "done" if s.startswith("done") else ("run" if s.startswith(("running", "in progress")) else "")
    S.steps([
        ("A", "Preserve", "Read-only evidence copy, SHA-256, every frame timestamped.", state("Stage A")),
        ("B", "Measure", "Focus, exposure, colour cast, haze, noise, motion; clips and keyframes.", state("Stage B")),
        ("C", "Enhance", "Six methods, safety checks, and a selective choice per clip.", state("Stage C")),
        ("E", "Validate", "Real paired images, real video flicker test, statistics.", state("Stage E: LSUI 400")),
        ("7", "Detect", "Segment corrosion, defects, paint peel, marine growth; rank them.",
         "done" if ce else "run"),
    ])

    S.eyebrow("02", "Questions it answers")
    S.cards([
        ("01 · INTEGRITY", "Where is the corrosion, and how bad?",
         "Located findings with severity and an ISO 4628-3 style rust grade per image."),
        ("02 · PLANNING", "What should be fixed first?",
         "Findings ranked P1–P3 by class consequence × severity."),
        ("03 · EVIDENCE", "Can we trust the enhanced picture?",
         "Original always kept; every enhancement must pass structure, edge and flicker checks."),
        ("04 · RESEARCH", "Does enhancement actually help detection?",
         "Seven detector models compared on original and enhanced test images."),
    ])

    S.eyebrow("03", "Project status")
    st.caption("Status is derived from the result files that exist on disk.")
    t = pd.DataFrame(D.tasks())
    t.insert(0, "", t["status"].map(status_icon))
    st.dataframe(t, hide_index=True, use_container_width=True, height=560)


# =====================================================================================
def pick_inspection(key: str) -> Path | None:
    insp = D.inspections()
    if not insp:
        st.warning("No inspection processed yet.")
        return None
    names = [p.name for p in insp]
    default = names.index("insp_demo") if "insp_demo" in names else 0
    return insp[names.index(st.selectbox("Inspection", names, index=default, key=key))]


def page_stage_ab():
    S.hero("Stages A–B", "Evidence and", "quality analysis.",
           "The original video is stored read-only with its hash; every frame is measured so enhancement is "
           "applied only where the measurements say it is needed.")
    root = pick_inspection("ab")
    if root is None:
        return
    src, man, tim = D.source(root), D.manifest(root), D.timing(root)
    v = src["video"]
    S.kpis([("Resolution", f"{v['width']}×{v['height']}", v["codec"]),
            ("Frames", f"{tim.get('frame_count')}", f"{tim.get('estimated_fps', 0):.2f} fps"),
            ("Evidence hash", src["hash"][:10] + "…", "SHA-256 of original"),
            ("Checks passed", f"{sum(s['all_checks_passed'] for s in man['steps'])}/{len(man['steps'])}",
             "processing steps")], highlight=2)

    S.eyebrow("01", "Acceptance checks")
    for step in man["steps"]:
        ok = step["all_checks_passed"]
        with st.expander(f"{'✅' if ok else '❌'}  {step['step']}  ·  {step['finished_utc']}"):
            st.dataframe(pd.DataFrame([{k: c_.get(k) for k in ("name", "passed", "detail")} for c_ in step["checks"]]),
                         hide_index=True, use_container_width=True)
    fq = D.frame_quality(root)
    cl = D.clips(root)
    if fq is None or cl is None:
        st.info("Stage B not run for this inspection.")
        return
    S.eyebrow("02", "Quality indicators over time")
    options = ["focus_tenengrad", "mean_l", "rms_contrast", "cast_strength", "udcp_mean", "noise_sigma",
               "uciqe", "motion_global", "hist_dist", "struct_prev"]
    chosen = st.multiselect("Indicators", [o for o in options if o in fq.columns],
                            default=["cast_strength", "rms_contrast", "udcp_mean"])
    if chosen:
        long = fq[["frame_idx", *chosen]].melt("frame_idx", var_name="indicator", value_name="value")
        cuts = pd.DataFrame({"frame_idx": [c_["start_frame"] for c_ in cl["clips"][1:]]})
        lines = alt.Chart(long).mark_line(strokeWidth=1.6).encode(x=alt.X("frame_idx", title="frame"),
                                                                    y="value", color="indicator")
        rules = alt.Chart(cuts).mark_rule(color=S.CYAN, strokeDash=[4, 3], opacity=0.7).encode(x="frame_idx")
        S.chart(lines + rules, 280)
        S.figcap("01", "clip boundaries found by Stage B (dashed)")
    flags = [f for f in ("blurred", "underexposed", "overexposed", "clipped", "cast_moderate", "cast_strong",
                         "low_contrast", "noisy", "hazy", "duplicate", "high_motion") if f in fq.columns]
    S.eyebrow("03", "Clips and conditions")
    rows = []
    for c_ in cl["clips"]:
        rows.append({"clip": c_["clip_id"], "frames": f"{c_['start_frame']}–{c_['end_frame'] - 1}",
                     "start reason": c_["start_reason"], "condition": c_["condition"], "cast": c_["dominant_cast"],
                     "reasons": "; ".join(c_["condition_reasons"]), "hint": c_["initial_branch_hint"],
                     **{f: f"{c_['flag_fraction'][f]*100:.0f}%" for f in flags}})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    S.eyebrow("04", "Keyframes")
    for c_ in cl["clips"]:
        files = c_.get("keyframe_files", [])
        if files:
            st.caption(c_["clip_id"])
            cols = st.columns(len(files))
            for col, f in zip(cols, files):
                col.image(str(root / f), caption=Path(f).name, use_container_width=True)


# =====================================================================================
def page_stage_c():
    S.hero("Stage C", "Enhance only", "where it helps.",
           "Every clip gets six candidate outputs. Each must pass safety checks; the approach's rule then picks "
           "one, or keeps the original and asks for human review.")
    root = pick_inspection("c")
    if root is None:
        return
    cl = D.clips(root)
    if not cl or not (root / "selected" / "selection.json").is_file():
        st.info("Stage C not run for this inspection.")
        return
    cid = st.selectbox("Clip", [c["clip_id"] for c in cl["clips"]])
    clip = next(c for c in cl["clips"] if c["clip_id"] == cid)
    sel = D.selection(root, cid)
    br = D.clip_branches(root, cid)

    S.eyebrow("01", "Automatic selection")
    S.kpis([("Selected", sel["selected_branch"], "output used for this clip"),
            ("Condition", clip["condition"], "Stage B"),
            ("Rule hint", sel["hint"], "approach table"),
            ("Human review", "yes" if sel["needs_human_review"] else "no", "")], highlight=0)
    st.markdown(f'<div class="lede" style="margin-top:0.8rem">Why: {"; ".join(clip["condition_reasons"])}</div>',
                unsafe_allow_html=True)
    for t in sel["trace"]:
        st.markdown(("✅ " if "accepted" in t else "❌ " if "rejected" in t else "⏭️ ") + t)

    S.eyebrow("02", "Safety checks per method")
    rows = []
    for name in BRANCH_ORDER:
        b = br.get(name)
        if not b:
            continue
        if not b["available"]:
            rows.append({"method": name, "result": "unavailable", "why": b["unavailable_reason"]})
            continue
        m = b["metrics"]
        rows.append({"method": name, "result": "SELECTED" if name == sel["selected_branch"] else
                     ("pass" if b["passed"] else "FAIL"), "structure": m["structure"], "edge recall": m["edge_recall"],
                     "new clipping": m["new_clipping"], "extra flicker L": m["extra_flicker_l"],
                     "extra flicker ab": m["extra_flicker_ab"], "UCIQE": m["uciqe"], "UIQM": m["uiqm"],
                     "why": "; ".join(b["failures"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={"structure": st.column_config.ProgressColumn("structure", min_value=0, max_value=1,
                                                                             format="%.3f")})

    S.eyebrow("03", "See the difference")
    tabs = st.tabs(["Side-by-side video", "All methods on keyframes", "Compare one keyframe", "Step by step",
                    "Colour gains"])
    with tabs[0]:
        prev = root / "clips" / cid / "preview.mp4"
        if prev.is_file():
            st.video(str(prev))
        else:
            st.info("No preview video for this clip.")
    with tabs[1]:
        comp = root / "clips" / cid / "comparison.jpg"
        if comp.is_file():
            st.image(str(comp), use_container_width=True)
            S.figcap("02", "every method, same keyframes")
        else:
            st.info("No comparison sheet.")
    with tabs[2]:
        frames = [Path(p).stem for p in br["original"].get("keyframes", [])]
        if frames:
            f = st.select_slider("Keyframe", frames)
            avail = [n for n in BRANCH_ORDER if n in br and br[n].get("available")]
            cols = st.columns(3)
            for k, name in enumerate(avail):
                p = root / "clips" / cid / name / "keyframes" / f"{f}.png"
                if p.is_file():
                    cols[k % 3].image(str(p), caption=name, use_container_width=True)
    with tabs[3]:
        steps = sorted((root / "clips" / cid).glob("steps_*.jpg"))
        if steps:
            st.image(str(steps[0]), use_container_width=True)
        else:
            st.info("No step image.")
    with tabs[4]:
        g = root / "clips" / cid / "gains.png"
        if g.is_file():
            st.image(str(g))
        else:
            st.info("No gains chart.")


# =====================================================================================
def page_stage_e_images():
    S.hero("Stage E · images", "Proven on", "real underwater pairs.",
           "Each method is scored against human-preferred reference images that none of the models was trained "
           "on, with confidence intervals and paired statistical tests.")
    runs = [r for r in D.stage_e_runs() if not r.name.startswith("temporal")]
    if not runs:
        st.info("No Stage E benchmark yet.")
        return
    names = [p.name for p in runs]
    r = runs[names.index(st.selectbox("Benchmark", names, index=names.index("lsui_test400")
                                      if "lsui_test400" in names else 0))]
    s = D.read_csv(r / "summary.csv")
    if s is not None:
        piv = s.pivot(index="branch", columns="metric", values="mean")
        o = piv.loc["original"]
        best = piv.drop("original")["psnr"].idxmax()
        S.kpis([("Best method (PSNR)", best, f"{piv.loc[best, 'psnr']:.2f} dB"),
                ("Gain vs original", f"+{piv.loc[best, 'psnr'] - o['psnr']:.2f} dB", "higher = closer to reference"),
                ("Colour error", f"{piv.loc[best, 'ciede2000']:.1f}", f"original {o['ciede2000']:.1f} (CIEDE2000)"),
                ("Fastest good method", "uvenet_s", f"{piv.loc['uvenet_s', 'ms']:.0f} ms / image")
                if "uvenet_s" in piv.index else ("", "", "")], highlight=0)
        S.eyebrow("01", "Mean score with 95 % confidence interval")
        metric = st.radio("Metric", ["psnr", "ssim", "lpips", "ciede2000", "uciqe", "uiqm", "structure_vs_input", "ms"],
                          horizontal=True, label_visibility="collapsed")
        d = s[s.metric == metric].copy()
        base = alt.Chart(d).encode(y=alt.Y("branch", sort=BRANCH_ORDER, title=None))
        bars = base.mark_bar(height=18).encode(x=alt.X("mean", title=metric),
                                               color=alt.Color("branch", scale=S.scale_for(S.BRANCH), legend=None))
        err = base.mark_rule(color="white", opacity=0.8).encode(x="ci95_low", x2="ci95_high")
        S.chart(bars + err, 280)
        S.figcap("01", "higher is better for PSNR, SSIM, structure · lower for LPIPS, CIEDE2000, ms")
    with st.expander("Full statistics: Wilcoxon tests, per-image wins, oracle, correlations"):
        md_file(r / "summary.md")
    dec = D.read_csv(r / "selective_decisions.csv")
    if dec is not None:
        S.eyebrow("02", "What the selective rule chose")
        c = st.columns(2)
        with c[0]:
            S.chart(alt.Chart(dec).mark_bar().encode(x="count()", y=alt.Y("selected", sort="-x", title=None),
                                                     color=alt.Color("selected", legend=None)), 200)
        with c[1]:
            S.chart(alt.Chart(dec).mark_bar().encode(x="count()", y=alt.Y("condition", sort="-x", title=None),
                                                     color=alt.value(S.CYAN)), 200)
    S.eyebrow("03", "Examples: input · reference · every method")
    ex = sorted((r / "examples").glob("*.jpg"))
    if ex:
        pick = st.selectbox("Example image", [e.name for e in ex])
        st.image(str(r / "examples" / pick), use_container_width=True)
        S.figcap("02", f"LSUI test image {pick}")
        pi = D.read_csv(r / "per_image.csv")
        if pi is not None:
            st.dataframe(pi[pi.image == pick][["branch", "psnr", "ssim", "lpips", "ciede2000", "uciqe", "uiqm",
                                                "structure_vs_input", "new_clipping", "ms"]],
                         hide_index=True, use_container_width=True)


def page_stage_e_temporal():
    S.hero("Stage E · video", "Stable over time,", "not just frame by frame.",
           "Motion is estimated with RAFT on the original frames; each method's output is aligned with that "
           "motion so any extra flicker is caused by the method itself.")
    out = WORKSPACE / "stage_e" / "temporal_uve38k"
    vids = sorted(p for p in WORKSPACE.glob("uve38k_*") if (p / "clips").is_dir()) if WORKSPACE.is_dir() else []
    if not (out / "summary.md").is_file():
        st.info("The temporal study runs after the detector training (it needs the GPU). This page fills in "
                "automatically when its results exist.")
    else:
        rows = D.read_csv(out / "all_rows.csv")
        if rows is not None:
            m = st.radio("Metric", ["warp_error", "tlpips", "sift_inliers", "ref_psnr", "ref_ssim"], horizontal=True)
            S.chart(alt.Chart(rows).mark_bar().encode(
                x=alt.X("branch", sort=BRANCH_ORDER, title=None), y=alt.Y(f"mean({m})", title=m),
                color=alt.Color("branch", scale=S.scale_for(S.BRANCH), legend=None),
                column=alt.Column("video", title=None)).properties(width=130, height=220))
        with st.expander("Summary table"):
            md_file(out / "summary.md")
    S.eyebrow("01", "Real input videos (UVE-38K Part I)")
    base = DATA / "uve38k_part1"
    v = st.selectbox("Video", ["coral", "cuttlefish", "dive", "marine_ranching_4", "shark"])
    raw = sorted((base / f"raw_{v}").rglob("*.jpg"))
    ref = sorted((base / f"ref_{v}").rglob("*.jpg"))
    if raw:
        k = st.slider("Frame", 0, min(len(raw), len(ref) or len(raw)) - 1, 0)
        c = st.columns(2)
        c[0].image(str(raw[k]), use_container_width=True)
        with c[0]:
            S.figcap("01", f"raw · {raw[k].name}")
        if ref:
            c[1].image(str(ref[k]), use_container_width=True)
            with c[1]:
                S.figcap("02", "reference")
    for p in vids:
        prev = sorted((p / "clips").glob("*/preview.mp4"))
        if prev:
            st.caption(f"{p.name}: Stage C side by side")
            st.video(str(prev[0]))


# =====================================================================================
def page_findings():
    S.hero("Findings", "What needs action,", "ranked.",
           "Every defect the model segments on a real underwater inspection image is located, measured, graded "
           "and ranked, and the rust grade is checked against the experts' own outlines.")
    sets = D.findings_sets()
    if not sets:
        st.info("No findings yet. Run `uwinspect detector findings --run <run> --variant original` (CPU).")
        return
    labels = [f"{r}  ·  {v} images" for r, v in sets]
    default = sets.index(best_findings())
    run, variant = sets[labels.index(st.selectbox("Model and image version", labels, index=default))]
    inst, imgs, summ = D.findings(run, variant)
    if inst is None or imgs is None:
        st.warning("Findings files incomplete.")
        return
    rusted = imgs[imgs.ri_expert != "Ri0"]
    exact_rusted = float((rusted.ri_expert == rusted.ri_model).mean()) if len(rusted) else float("nan")
    S.kpis([("Images inspected", f"{len(imgs)}", "LIACi official test set"),
            ("Findings", f"{len(inst):,}", f"{inst['class'].nunique()} inspection classes"),
            ("P1 · act first", f"{(inst.priority == 'P1').sum()}", "consequence × severity ≥ 6"),
            ("Images with rust", f"{(imgs.ri_model != 'Ri0').sum()}", f"experts: {(imgs.ri_expert != 'Ri0').sum()}"),
            ("Rust grade = expert", f"{exact_rusted:.0%}", f"on {len(rusted)} rusted images · all: {summ['ri_exact']:.0%}")],
           highlight=2)

    S.eyebrow("01", "Risk register")
    c = st.columns([1, 1, 1, 2])
    pr = c[0].multiselect("Priority", ["P1", "P2", "P3"], default=["P1", "P2"])
    cls = c[1].multiselect("Class", CRITERIA, default=CRITERIA)
    sev = c[2].multiselect("Severity", ["Heavy", "Moderate", "Light"], default=["Heavy", "Moderate", "Light"])
    q = inst[inst.priority.isin(pr) & inst["class"].isin(cls) & inst.severity.isin(sev)].copy()
    q["rank"] = q.priority.map({"P1": 1, "P2": 2, "P3": 3})
    q = q.sort_values(["rank", "area_pct"], ascending=[True, False])
    c[3].markdown(f'<div class="lede" style="margin-top:1.9rem">{len(q)} findings shown, ranked by priority, '
                  f'then size.</div>', unsafe_allow_html=True)
    st.dataframe(q[["finding", "image", "class", "severity", "priority", "area_pct", "confidence"]],
                 hide_index=True, use_container_width=True, height=330,
                 column_config={
                     "area_pct": st.column_config.ProgressColumn("area % of inspected surface", min_value=0,
                                                                 max_value=float(max(inst.area_pct.max(), 1)),
                                                                 format="%.2f"),
                     "confidence": st.column_config.NumberColumn("confidence", format="%.2f")})
    st.download_button("Export worklist (CSV)", q.drop(columns="rank").to_csv(index=False).encode(),
                       file_name=f"worklist_{run}_{variant}.csv", type="primary")

    S.eyebrow("02", "Condition overview")
    c = st.columns(2)
    with c[0]:
        st.markdown("##### Findings by class and severity")
        S.chart(alt.Chart(inst).mark_bar().encode(
            x=alt.X("count()", title="findings"), y=alt.Y("class", sort="-x", title=None),
            color=alt.Color("severity", scale=S.scale_for(S.SEVERITY), sort=["Heavy", "Moderate", "Light"]),
            order=alt.Order("severity")), 230)
    with c[1]:
        st.markdown("##### Rust grade per image (ISO 4628-3 bands)")
        S.scale_bar(S.RI)
        long = pd.concat([imgs.assign(source="model", ri=imgs.ri_model), imgs.assign(source="expert", ri=imgs.ri_expert)])
        long = long[long.ri != "Ri0"]
        S.chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("ri", sort=list(S.RI), title=None), y=alt.Y("count()", title="images"),
            color=alt.Color("ri", scale=S.scale_for(S.RI), legend=None), xOffset="source",
            opacity=alt.Opacity("source", scale=alt.Scale(domain=["expert", "model"], range=[0.45, 1.0]), legend=None)), 190)
        st.caption("Bright = model, faded = experts. Images with no rust (Ri0) are left out.")

    S.eyebrow("03", "Is the rust grade right?")
    ct = pd.crosstab(imgs.ri_expert, imgs.ri_model).reindex(index=list(S.RI), columns=list(S.RI), fill_value=0)
    long = ct.reset_index().melt("ri_expert", var_name="ri_model", value_name="images")
    heat = alt.Chart(long).mark_rect().encode(
        x=alt.X("ri_model:N", sort=list(S.RI), title="model grade"),
        y=alt.Y("ri_expert:N", sort=list(S.RI), title="expert grade"),
        color=alt.Color("images:Q", scale=alt.Scale(range=[S.PANEL_HI, S.CYAN]), legend=None))
    txt = alt.Chart(long).mark_text(color="white", fontSize=12).encode(
        x=alt.X("ri_model:N", sort=list(S.RI)), y=alt.Y("ri_expert:N", sort=list(S.RI)),
        text=alt.condition(alt.datum.images > 0, "images:Q", alt.value("")))
    c = st.columns([1, 1])
    with c[0]:
        S.chart(heat + txt, 300)
    c[1].markdown(f"""<div class="card"><div class="n">HONEST READING</div>
<h4>{summ['ri_exact']:.0%} exact overall, {exact_rusted:.0%} on rusted images</h4>
<p>Most test images have no rust, and “no rust” is easy to get right, so the overall number flatters the model.
On the {len(rusted)} images where experts marked rust, the grade is exactly right {exact_rusted:.0%} of the time.
Grades are measured on image pixels relative to the inspected surface (hull plus the findings on it), not on calibrated surface area, so this is an
approximation of ISO 4628-3, not a certified assessment. The severity and priority rule is this project's own
illustrative rule.</p></div>""", unsafe_allow_html=True)


# =====================================================================================
@st.fragment(run_every="30s")
def training_panel():
    study = st.session_state.get("train_study", "Leakage-safe studies (G-series, external data)")
    leak_safe = study.startswith("Leakage")
    runs = D.study_runs() if leak_safe else D.detector_runs()
    st.caption(f"Live · refreshes every 30 s · {time.strftime('%H:%M:%S')}")
    if not leak_safe:
        st.warning("Official LIACi split: these validation scores are potentially optimistic (neighbouring video "
                   "frames in train and validation).", icon="⚠️")
    if not runs:
        st.info("No training run yet.")
        return
    prog = []
    for r in runs:
        df = D.run_results(r)
        args = D.run_args(r)
        total = int(args.get("epochs", 40))
        done = 0 if df is None else int(df["epoch"].max())
        finished = (r / "eval.json").is_file() or (r / "done.json").is_file()
        state = "finished" if finished else ("training" if df is not None else "starting")
        mcol = next((c for c in ("metrics/mAP50-95(M)", "metrics/mAP50-95(B)", "metrics/accuracy_top1")
                     if df is not None and c in df.columns), None)
        best = None if mcol is None else df[mcol].max()
        prog.append({"model": D.run_label(r) if not leak_safe else str(r.relative_to(RUNS)), "state": state, "epoch": f"{done}/{total}",
                     "progress": done / total, "best val mask mAP50-95": best,
                     "minutes": None if df is None else round(df["time"].max() / 60)})
    running = [p for p in prog if p["state"] != "finished"]
    S.kpis([("Models finished", f"{sum(p['state'] == 'finished' for p in prog)} / "
                                f"{len(prog) if leak_safe else len(D.EXPECTED_RUNS)}", ""),
            ("Training now", running[0]["model"] if running else "—", running[0]["epoch"] if running else "all done"),
            ("Best validation mAP50-95", f"{max(p['best val mask mAP50-95'] or 0 for p in prog):.3f}", "any model")],
           highlight=1)
    st.dataframe(pd.DataFrame(prog), hide_index=True, use_container_width=True,
                 column_config={"progress": st.column_config.ProgressColumn("progress", min_value=0, max_value=1)})
    frames = []
    for r in runs:
        df = D.run_results(r)
        if df is not None and "metrics/mAP50-95(M)" in df.columns:
            frames.append(df.assign(run=D.run_label(r) if not leak_safe else str(r.relative_to(RUNS))))
    if not frames:
        return
    all_df = pd.concat(frames)
    groups = {
        "Mask mAP50-95 (validation)": ["metrics/mAP50-95(M)"],
        "Mask mAP50 (validation)": ["metrics/mAP50(M)"],
        "Precision (mask)": ["metrics/precision(M)"],
        "Recall (mask)": ["metrics/recall(M)"],
        "Segmentation loss (train)": ["train/seg_loss"],
        "Classification loss (train)": ["train/cls_loss"],
    }
    cols = st.columns(2)
    for k, (title, keys) in enumerate(groups.items()):
        long = all_df[["epoch", "run", *keys]].melt(["epoch", "run"], var_name="series", value_name="value")
        ch = alt.Chart(long).mark_line(strokeWidth=1.6).encode(
            x="epoch", y=alt.Y("value", title=None), color=alt.Color("run", title=None),
            tooltip=["run", "epoch", alt.Tooltip("value", format=".3f")]).properties(title=title)
        with cols[k % 2]:
            S.chart(ch, 230)


def page_training():
    S.hero("Detector training", "Learning to see", "defects.",
           "YOLO11s segmentation trained on 1,233 real underwater ship-inspection images. Detection has no single "
           "'accuracy'; the standard measures are precision, recall and mask mAP.")
    st.dataframe(pd.DataFrame(D.EXPECTED_RUNS, columns=["model", "trained on", "question"]), hide_index=True,
                 use_container_width=True)
    st.radio("Study", ["Leakage-safe studies (G-series, external data)",
                      "Earlier study (official LIACi split, potentially optimistic)"], key="train_study",
             horizontal=True)
    training_panel()
    runs = D.detector_runs()
    if runs:
        S.eyebrow("01", "Plots saved by the trainer")
        r = runs[[p.name for p in runs].index(st.selectbox("Run", [p.name for p in runs], key="plots"))]
        imgs = [p for p in ("results.png", "MaskPR_curve.png", "MaskF1_curve.png", "confusion_matrix_normalized.png",
                            "labels.jpg", "train_batch0.jpg", "val_batch0_pred.jpg") if (r / p).is_file()]
        if imgs:
            for k, tab in enumerate(st.tabs(imgs)):
                with tab:
                    st.image(str(r / imgs[k]), use_container_width=True)
        else:
            st.info("Plots appear when the run finishes.")


# =====================================================================================
def page_models():
    S.hero("Model comparison", "Does enhancement help", "detection?",
           "Each model is tested on the 191 original test images and on the enhanced versions. The question for "
           "the thesis: does the selective rule beat no enhancement, and always-enhance?")
    evals = []
    for r in D.detector_runs():
        e = D.read_json(r / "eval.json")
        if e:
            evals.append(e)
    if not evals:
        st.info("No finished model yet.")
        return
    st.warning("These scores use the LIACi authors' official split, in which 97 % of test frames have a "
               "training frame within ±2 frames of the same video. They are kept for the record but are "
               "potentially optimistic. Leakage-safe results (scene-grouped split) are listed on the "
               "Training page as G1, G2 runs.", icon="⚠️")
    base = next((e for e in evals if e["regime"] == "R1_original"), None)
    b = base["test"]["original"]["mask_map50_95"] if base else None

    S.eyebrow("01", "Same preparation for training and testing")
    st.markdown('<div class="lede">The fair question for a deployed system: if every frame is prepared the same way '
                'for training and for use, which preparation works best?</div>', unsafe_allow_html=True)
    cards = []
    for e in evals:
        if e["regime"] == "R1_original":
            cards.append(("original", e["test"]["original"]))
        elif e["regime"] == "R2_enhanced":
            cards.append((e["enhancement"], e["test"][e["enhancement"]]))
    cards.sort(key=lambda x: -x[1]["mask_map50_95"])
    cols = st.columns(len(cards))
    for col, (name, t) in zip(cols, cards):
        d = t["mask_map50_95"] - b if b is not None else 0
        colr = S.BRANCH.get(name, S.CYAN)
        col.markdown(f"""<div class="card" style="border-top:3px solid {colr}">
<div class="n">{'BASELINE' if name == 'original' else 'ENHANCED'}</div><h4>{name}</h4>
<div class="stat"><span class="num" style="font-size:2.1rem">{t['mask_map50_95']:.3f}</span></div>
<p>mask mAP50-95<br>{('baseline' if name == 'original' else f'{d:+.3f} vs original')}</p>
<p style="margin-top:0.4rem">inspection classes {t['mask_map50_95_criteria']:.3f}</p></div>""", unsafe_allow_html=True)

    S.eyebrow("02", "Every model on every test version")
    ce = D.cross_eval()
    if ce:
        rows = [{"model": m, "test images": v, "mask mAP50-95": r["mask_map50_95"],
                 "inspection classes": r["mask_map50_95_criteria"]} for m, d in ce.items() for v, r in d.items()]
    else:
        rows = [{"model": f"{e['regime']} ({e['enhancement']})", "test images": v,
                 "mask mAP50-95": t["mask_map50_95"], "inspection classes": t["mask_map50_95_criteria"]}
                for e in evals for v, t in e["test"].items()]
        st.caption("Full cross-evaluation (every model on every version) appears when all training has finished; "
                   "until then each model is shown on its own two test versions.")
    df = pd.DataFrame(rows)
    metric = st.radio("Score", ["mask mAP50-95", "inspection classes"], horizontal=True, label_visibility="collapsed")
    S.chart(alt.Chart(df).mark_bar().encode(
        x=alt.X("model", title=None, axis=alt.Axis(labelAngle=-20)), y=alt.Y(metric, title=metric),
        color=alt.Color("test images", scale=S.scale_for(S.BRANCH)), xOffset="test images",
        tooltip=list(df.columns)), 320)
    S.figcap("03", "inspection classes = mean over corrosion, defect, paint peel, marine growth")

    S.eyebrow("03", "Per class, original test images")
    pc = [{"model": f"{e['regime']} ({e['enhancement']})", "class": c, "AP50-95": v}
          for e in evals for c, v in e["test"]["original"]["mask_map50_95_per_class"].items()]
    pcd = pd.DataFrame(pc)
    S.chart(alt.Chart(pcd).mark_rect().encode(
        x=alt.X("class", title=None), y=alt.Y("model", title=None),
        color=alt.Color("AP50-95", scale=alt.Scale(range=[S.PANEL_HI, S.CYAN]))) +
        alt.Chart(pcd).mark_text(color="white", fontSize=11).encode(
            x="class", y="model", text=alt.Text("AP50-95", format=".2f")), 260)
    st.caption("One training run (seed) per model: differences around 0.01 may be noise.")


# =====================================================================================
def draw_polys(rgb: np.ndarray, polys, show_hull: bool, colour_by: str = "class") -> np.ndarray:
    out = rgb.copy()
    over = rgb.copy()
    for item in polys:
        name, pts = item[0], item[1]
        key = item[2] if colour_by != "class" and len(item) > 2 else name
        hexc = (S.SEVERITY.get(key) or S.CLASS.get(name, "#FFFFFF")).lstrip("#")
        col = tuple(int(hexc[i:i + 2], 16) for i in (0, 2, 4))
        if name == "ship_hull":
            if show_hull:
                cv2.polylines(out, [pts], True, col, 2)
            continue
        cv2.fillPoly(over, [pts], col)
        cv2.polylines(out, [pts], True, col, 3)
        x, y = pts[:, 0].min(), max(pts[:, 1].min() - 8, 22)
        cv2.putText(out, name if colour_by == "class" else f"{name} · {key}", (int(x), int(y)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, col, 2, cv2.LINE_AA)
    return cv2.addWeighted(over, 0.38, out, 0.62, 0)


def gt_polys(split: str, name: str, w: int, h: int):
    from uwinspect.detection.liaci import CLASSES
    lab = D.YOLO_DS / "liaci_original" / "labels" / split / (Path(name).stem + ".txt")
    out = []
    for line in lab.read_text().splitlines() if lab.is_file() else []:
        p = line.split()
        out.append((CLASSES[int(p[0])], (np.array(p[1:], float).reshape(-1, 2) * [w, h]).astype(np.int32)))
    return out


@st.cache_resource(show_spinner=False)
def cpu_model(path: str, mtime: float):
    from ultralytics import YOLO
    tmp = CACHE / "dashboard" / f"{Path(path).parent.parent.name}_{int(mtime)}.pt"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    if not tmp.exists():
        shutil.copy2(path, tmp)  # copy first: the trainer may be rewriting best.pt
    return YOLO(str(tmp))


def page_detection():
    S.hero("Image view", "Expert outlines vs", "model outlines.",
           "Run any trained model on a real LIACi test image on the CPU. Masks can be coloured by class or by the "
           "severity rule used in the risk register.")
    runs = [r for r in D.detector_runs() if (r / "weights" / "best.pt").is_file()]
    if not runs:
        st.warning("No checkpoint saved yet.")
        return
    c = st.columns(4)
    names = [r.name for r in runs]
    run = runs[names.index(c[0].selectbox("Model", names))]
    variants = [p.name.removeprefix("liaci_") for p in sorted(D.YOLO_DS.glob("liaci_*")) if (p / "images" / "test").is_dir()]
    variant = c[1].selectbox("Test-image version", variants)
    from uwinspect.detection.report import showcase_images
    name = c[2].selectbox("Image (most defect types first)", showcase_images(30))
    conf = c[3].slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
    c2 = st.columns([1, 1, 2])
    colour_by = c2[0].radio("Colour masks by", ["class", "severity"], horizontal=True)
    show_hull = c2[1].checkbox("Show ship hull", value=False)
    img_path = D.YOLO_DS / f"liaci_{variant}" / "images" / "test" / name
    rgb = bgr(img_path)
    if rgb is None:
        st.error(f"missing {img_path}")
        return
    h, w = rgb.shape[:2]
    best = run / "weights" / "best.pt"
    with st.spinner("Running the model on the CPU…"):
        model = cpu_model(str(best), best.stat().st_mtime)
        t0 = time.time()
        res = model.predict(rgb[..., ::-1].copy(), conf=conf, device="cpu", imgsz=640, verbose=False)[0]
        dt = time.time() - t0
    from uwinspect.detection.findings import severity as sev_of
    from uwinspect.detection.liaci import CLASSES
    pred = []
    if res.masks is not None:
        # same reference as the risk register: hull UNION all findings, or the whole image if no hull
        hull = np.zeros((h, w), np.uint8)
        surface = np.zeros((h, w), np.uint8)
        polys = [(CLASSES[c], xy.astype(np.int32), float(s)) for c, xy, s in
                 zip(res.boxes.cls.numpy().astype(int), res.masks.xy, res.boxes.conf.numpy()) if len(xy) >= 3]
        for name_, pts, _ in polys:
            cv2.fillPoly(surface, [pts], 1)
            if name_ == "ship_hull":
                cv2.fillPoly(hull, [pts], 1)
        ref = float(surface.sum()) if hull.sum() >= 0.05 * w * h else float(w * h)
        for name_, pts, sc in polys:
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [pts], 1)
            pct = 100.0 * float(m.sum()) / ref
            pred.append((name_, pts, sev_of(pct), sc, pct))
    cc = st.columns(2)
    gt = gt_polys("test", name, w, h)
    cc[0].image(draw_polys(rgb, gt, show_hull, "class"), use_container_width=True)
    with cc[0]:
        S.figcap("01", "expert labels (LIACi)")
    cc[1].image(draw_polys(rgb, [(n, p, s) for n, p, s, _, _ in pred], show_hull, colour_by), use_container_width=True)
    with cc[1]:
        S.figcap("02", f"{D.run_label(run)} · {len(pred)} found · {dt:.1f} s")
    if colour_by == "severity":
        S.scale_bar(S.SEVERITY)
    if pred:
        st.dataframe(pd.DataFrame([{"class": n, "severity": s, "area % of surface": round(a, 2), "confidence": round(sc, 3)}
                                   for n, _, s, sc, a in pred if n != "ship_hull"]).sort_values("area % of surface",
                                                                                                 ascending=False),
                     hide_index=True, use_container_width=True)


# =====================================================================================
def page_datasets():
    S.hero("Datasets", "Real data,", "with licences respected.",
           "Every image used is real underwater footage or a published benchmark. Counts below are measured "
           "from the files on disk.")
    st.dataframe(pd.DataFrame(D.downloaded_datasets()), hide_index=True, use_container_width=True)
    rd = D.repo_datasets()
    if rd is not None:
        with st.expander("Datasets versioned in the repository"):
            st.dataframe(rd, hide_index=True, use_container_width=True)
    S.eyebrow("01", "LIACi: classes and official split")
    cc = D.liaci_class_counts()
    sp = D.liaci_split_counts()
    c = st.columns([2, 1])
    if cc is not None:
        with c[0]:
            S.chart(alt.Chart(cc).mark_bar().encode(
                x="instances", y=alt.Y("class", sort="-x", title=None),
                color=alt.Color("class", scale=S.scale_for(S.CLASS), legend=None),
                tooltip=["class", "instances", "images"]), 290)
    if sp:
        S_ = c[1]
        S_.markdown(f'<div class="card"><div class="n">AUTHORS\' SPLIT</div><h4>{sp.get("train", 0)} train · '
                    f'{sp.get("test", 0)} test</h4><p>{sp.get("not_used", 0)} near-duplicates excluded by the authors. '
                    f'Our validation set is a seeded 10 % of train.</p></div>', unsafe_allow_html=True)
    dec = D.selective_decisions_liaci()
    if dec is not None:
        S.eyebrow("02", "Selective rule on LIACi")
        c = st.columns(2)
        with c[0]:
            S.chart(alt.Chart(dec).mark_bar().encode(x="count()", y=alt.Y("selected", sort="-x", title=None),
                                                     color=alt.Color("selected", scale=S.scale_for(S.BRANCH),
                                                                     legend=None)), 170)
        with c[1]:
            S.chart(alt.Chart(dec).mark_bar().encode(x="count()", y=alt.Y("condition", sort="-x", title=None),
                                                     color=alt.value(S.CYAN)), 170)
        st.caption("Most LIACi frames come from commercial ROV cameras with automatic colour handling, so the "
                   "rule classifies them 'clear' and keeps the original.")
    S.eyebrow("03", "Annotated samples")
    from uwinspect.detection.report import showcase_images
    split = st.radio("Split", ["test", "train"], horizontal=True)
    lab_dir = D.YOLO_DS / "liaci_original" / "labels" / split
    names = showcase_images(30) if split == "test" else sorted(p.stem + ".jpg" for p in lab_dir.glob("*.txt"))[:300]
    name = st.selectbox("Image", names, key="ds_img")
    versions = [v for v in ("original", "conservative", "selective", "uvenet")
                if name and (D.YOLO_DS / f"liaci_{v}" / "images" / split / name).is_file()]
    if not versions:
        st.info("LIACi images are not on this computer (prepared datasets are kept outside git).")
    cols = st.columns(len(versions) or 1)
    for col, v in zip(cols, versions):
        rgb = bgr(D.YOLO_DS / f"liaci_{v}" / "images" / split / name)
        col.image(draw_polys(rgb, gt_polys(split, name, rgb.shape[1], rgb.shape[0]), False), use_container_width=True)
        with col:
            S.figcap("", v)
    S.eyebrow("04", "Paired image benchmark (LSUI)")
    lsui = D.REPO_DATASETS / "underwater_enhancement" / "lsui_dataset" / "LSUI"
    ex = sorted((lsui / "input").glob("*.jpg"))[:200]
    if ex:
        k = st.slider("LSUI pair", 0, len(ex) - 1, 0)
        c = st.columns(2)
        c[0].image(str(ex[k]), use_container_width=True)
        g = lsui / "GT" / ex[k].name
        if g.is_file():
            c[1].image(str(g), use_container_width=True)
        with c[0]:
            S.figcap("01", f"input {ex[k].name}")
        with c[1]:
            S.figcap("02", "reference")


# =====================================================================================
def page_results():
    S.hero("Results", "The evidence,", "in one place.",
           "Headline numbers from every experiment, followed by the full generated report.")
    s = D.read_csv(WORKSPACE / "stage_e" / "lsui_test400" / "summary.csv")
    if s is not None:
        S.eyebrow("01", "Enhancement quality on real underwater images (LSUI)")
        piv = s.pivot(index="branch", columns="metric", values="mean").reset_index()
        cols = st.columns(4)
        for k, m in enumerate(["psnr", "ssim", "lpips", "ciede2000"]):
            with cols[k]:
                S.chart(alt.Chart(piv).mark_bar().encode(
                    x=alt.X("branch", sort=BRANCH_ORDER, title=None, axis=alt.Axis(labelAngle=-45)), y=alt.Y(m, title=None),
                    color=alt.Color("branch", scale=S.scale_for(S.BRANCH), legend=None)
                ).properties(title=m.upper() + (" ↑" if m in ("psnr", "ssim") else " ↓")), 230)
        S.eyebrow("02", "Do no-reference scores agree with the reference?")
        pi = D.read_csv(WORKSPACE / "stage_e" / "lsui_test400" / "per_image.csv")
        if pi is not None:
            S.chart(alt.Chart(pi.sample(min(len(pi), 2400), random_state=0)).mark_circle(size=14, opacity=0.45).encode(
                x="uciqe", y="ssim", color=alt.Color("branch", scale=S.scale_for(S.BRANCH))), 290)
            S.figcap("04", "Spearman ρ(UCIQE, SSIM) = −0.44: higher UCIQE goes with worse structure")
    demo = WORKSPACE / "insp_demo"
    if (demo / "selected" / "selection.json").is_file():
        S.eyebrow("03", "Safety checks on the demo video")
        rows = []
        for c in D.clips(demo)["clips"]:
            for name, b in D.clip_branches(demo, c["clip_id"]).items():
                if b.get("available"):
                    rows.append({"clip": c["clip_id"], "branch": name, **{k: b["metrics"][k] for k in
                                 ("new_clipping", "extra_flicker_ab", "structure", "uciqe")}})
        df = pd.DataFrame(rows)
        m = st.radio("Metric", ["new_clipping", "extra_flicker_ab", "structure", "uciqe"], horizontal=True)
        S.chart(alt.Chart(df).mark_bar().encode(x=alt.X("branch", sort=BRANCH_ORDER, title=None), y=m,
                                                color="clip", xOffset="clip"), 260)
        S.figcap("05", "limits: new clipping ≤ 0.01, extra flicker ≤ 0.5")
    S.eyebrow("04", "Full report")
    md_file(PROJECT_ROOT / "docs" / "EXPERIMENTAL_REPORT.md")


def page_inspections():
    S.hero("Inspection records", "Every inspection,", "on record.",
           "Inspections stored in the inspection database: findings on each component, condition state, "
           "risk priority, the recommended action and its basis, and the PDF report.")
    import sqlite3
    from uwinspect.platform import db as DB
    if not DB.DEFAULT_DB.is_file():
        st.info("No inspection database yet. Run `uwinspect inspect --liaci val --asset ... --date ... --model ... --report`.")
        return
    con = sqlite3.connect(f"file:{DB.DEFAULT_DB.as_posix()}?mode=ro", uri=True)   # read only
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT i.id, a.name AS asset, i.date, i.model_run, i.split_scheme, i.potentially_optimistic, i.source, "
        "(SELECT COUNT(*) FROM media m WHERE m.inspection_id=i.id) AS images, "
        "(SELECT COUNT(*) FROM finding f WHERE f.inspection_id=i.id) AS findings "
        "FROM inspection i JOIN asset a ON a.id=i.asset_id ORDER BY i.id DESC")]
    if not rows:
        st.info("The database has no inspections yet.")
        return
    labels = [f"#{r['id']} · {r['asset']} · {r['date']} · {Path(r['model_run']).parent.parent.name or r['model_run']}"
              for r in rows]
    r = rows[labels.index(st.selectbox("Inspection", labels))]
    s = DB.summary(con, r["id"])
    if r["model_run"] == "expert":
        st.info("Reference inspection: findings come from the expert annotations, not from a model.")
    if r["potentially_optimistic"]:
        st.warning("The detector of this inspection was evaluated on the official LIACi split: its scores are "
                   "potentially optimistic.")
    bp = s["by_priority"]
    S.kpis([("Images", f"{r['images']}", "analysed"), ("P1 urgent", f"{bp.get('P1', 0)}", "act before next voyage"),
            ("P2 plan", f"{bp.get('P2', 0)}", "next maintenance window"), ("P3 monitor", f"{bp.get('P3', 0)}", "record")])
    S.eyebrow("01", "Condition by component")
    st.dataframe(pd.DataFrame(s["by_component"]), hide_index=True, use_container_width=True)
    S.eyebrow("02", "Prioritised worklist")
    wl = pd.DataFrame(DB.worklist(con, r["id"]))
    if len(wl):
        wl["image"] = wl.media_path.map(lambda x: Path(x).name)
        pick = st.multiselect("Priority", ["P1", "P2", "P3"], default=["P1", "P2"])
        show = wl[wl.priority.isin(pick)][["id", "priority", "risk_score", "defect", "component", "severity",
                                          "confidence", "verify", "image", "action", "timeframe", "basis"]]
        st.dataframe(show, hide_index=True, use_container_width=True)
        st.download_button("Worklist (CSV)", show.to_csv(index=False).encode(), f"worklist_{r['id']}.csv")
    rep = con.execute("SELECT path, created, seconds FROM report WHERE inspection_id=? ORDER BY id DESC LIMIT 1",
                      (r["id"],)).fetchone()
    S.eyebrow("03", "Report")
    if rep and Path(rep["path"]).is_file():
        st.caption(f"Generated {rep['created']} in {rep['seconds']:.1f} s")
        st.download_button("Download PDF report", Path(rep["path"]).read_bytes(), Path(rep["path"]).name,
                           mime="application/pdf")
    else:
        st.caption(f"No report yet: `uwinspect report --inspection {r['id']}`")
    ev = DB.DEFAULT_DB.parent / "inspections" / str(r["id"]) / "evidence"
    if ev.is_dir() and len(wl):
        S.eyebrow("04", "Evidence")
        top = [n for n in dict.fromkeys(wl.sort_values(["priority", "risk_score"], ascending=[True, False]).image)
               if (ev / n).is_file()][:6]
        cols = st.columns(3)
        for i, n in enumerate(top):
            cols[i % 3].image(str(ev / n), caption=n, use_container_width=True)


def page_live():
    S.hero("Live view · virtual ROV", "The surface station,", "before the ROV is built.",
           "Real underwater footage is replayed as if it came live from the ROV camera. Telemetry here is "
           "SIMULATED (a test signal for the interface); with the real ROV the same page reads the camera stream "
           "and MAVLink telemetry. Snapshots are kept as evidence and can be analysed on the CPU.")
    from uwinspect.acquisition.sources import FileSource, open_source
    from uwinspect.acquisition.telemetry import SimulatedTelemetry
    vids = sorted((DATA / "external" / "biofouling_mannix" / "raw").glob("vessel*/*.mkv")) + \
        sorted((WORKSPACE / "acquired").rglob("*.mp4"))
    c = st.columns([3, 1, 1, 1])
    choice = c[0].selectbox("Camera", ["virtual: " + str(v.relative_to(DATA)) if str(v).startswith(str(DATA))
                                       else "virtual: " + v.name for v in vids] + ["network stream / webcam"])
    if choice == "network stream / webcam":
        url = st.text_input("Stream URL or webcam index", "rtsp://192.168.2.2:8554/cam")
        src_factory = lambda: open_source(url, max_width=960)  # noqa: E731
        virtual = False
    else:
        path = vids[[("virtual: " + str(v.relative_to(DATA)) if str(v).startswith(str(DATA)) else "virtual: " + v.name)
                     for v in vids].index(choice)]
        start = c[1].number_input("Start (s)", 0, 3600, 60, 10)
        src_factory = lambda: FileSource(path, realtime=True, start_s=start, stride=3, max_width=960)  # noqa: E731
        virtual = True
    secs = c[2].number_input("Play (s)", 5, 600, 30, 5)
    go = c[3].button("▶ Play", type="primary", use_container_width=True)
    view, hud = st.columns([3, 1])
    frame_box, hud_box = view.empty(), hud.empty()
    tel = SimulatedTelemetry(0)
    if go:
        last = None
        try:
            for f in src_factory().frames():
                if f.t > secs:
                    break
                last = f
                frame_box.image(cv2.cvtColor(f.image, cv2.COLOR_BGR2RGB), use_container_width=True,
                                caption=f"t = {f.t:6.1f} s · frame {f.index}")
                smp = tel.at(f.t + (start if virtual else 0))
                hud_box.markdown(
                    f"**Telemetry** ({'SIMULATED' if virtual else 'stream'})  \n"
                    f"Depth **{smp.depth_m:.1f} m**  \nHeading **{smp.heading_deg:.0f}°**  \n"
                    f"Pitch {smp.pitch_deg:+.1f}° · Roll {smp.roll_deg:+.1f}°  \nBattery {smp.battery_pct:.0f} %  \n"
                    f"Water {smp.water_temp_c:.1f} °C")
        except RuntimeError as exc:
            st.error(str(exc))
        if last is not None:
            st.session_state["live_last"] = (last.image, last.t, choice, smp.row())
    snap = st.session_state.get("live_last")
    if snap is None:
        st.caption("Press Play; the last frame shown can then be saved and analysed.")
        return
    img, t, srcname, tel_row = snap
    S.eyebrow("01", "Last frame")
    a, b = st.columns(2)
    if a.button("📸 Save snapshot as evidence"):
        out = WORKSPACE / "acquired" / "snapshots"
        out.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(str(out / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / f"{stem}.json").write_text(json.dumps({"source": srcname, "t": t, "telemetry": tel_row}, indent=2))
        st.success(f"saved {out / (stem + '.jpg')}")
    models = sorted(RUNS.glob("phase0/G*/weights/best.pt"))
    if not models:
        b.caption("No leakage-safe model yet (G1 is training).")
        return
    mp = b.selectbox("Model", [str(m.relative_to(RUNS)) for m in models])
    if b.button("🔎 Analyse this frame (CPU)"):
        from uwinspect.platform.assessment import assess_image
        from uwinspect.platform.recommendations import recommend
        from uwinspect.platform.run import ModelMasks, draw
        with st.spinner("running the detector on the CPU…"):
            masks = ModelMasks(RUNS / mp, threads=2)(img)
            res = assess_image("live", masks)
        st.image(cv2.cvtColor(draw(img, masks, res, list(range(1, len(res["findings"]) + 1))), cv2.COLOR_BGR2RGB),
                 use_container_width=True)
        if res["findings"]:
            st.dataframe(pd.DataFrame([{**f.row(), "action": recommend(f)["action"]} for f in res["findings"]])
                         [["defect", "component", "severity", "priority", "confidence", "verify", "action"]],
                         hide_index=True, use_container_width=True)
        else:
            st.info("No inspection findings on this frame.")
        st.caption("Footage outside the training data (different camera, vessel, water): treat detections as "
                   "unvalidated.")


def page_recon():
    S.hero("3D reconstruction", "From inspection video", "to a 3D model.",
           "Keyframes from real ROV footage are reconstructed with COLMAP structure-from-motion (CPU). Geometry is "
           "relative (no metric scale without a reference object) and refraction at the camera port is not "
           "modelled.")
    root = WORKSPACE / "recon"
    runs = sorted(d for d in root.glob("*") if (d / "recon.json").is_file()) if root.is_dir() else []
    if not runs:
        st.info("No reconstruction yet: `uwinspect reconstruct --video <file> --start 60 --seconds 30 --out <folder>`")
        return
    study = root / "recon_study.json"
    if study.is_file():
        S.eyebrow("01", "Does enhancement help reconstruction?")
        df = pd.DataFrame(json.loads(study.read_text()))
        st.dataframe(df, hide_index=True, use_container_width=True)
        if len(df):
            agg = df.groupby("version")[["registered_largest", "points", "reproj_px", "models"]].mean().round(3)
            st.caption("Mean over segments (same keyframe times for every version):")
            st.dataframe(agg, use_container_width=True)
    S.eyebrow("02", "Model viewer")
    d = runs[[r.name for r in runs].index(st.selectbox("Reconstruction", [r.name for r in runs]))]
    r = json.loads((d / "recon.json").read_text())
    m = r["models"][0] if r["models"] else None
    if not m:
        st.warning("No model could be reconstructed from these keyframes.")
        return
    S.kpis([("Keyframes registered", f"{m['registered']}/{r['keyframes']}", f"{len(r['models'])} model(s)"),
            ("3D points", f"{m['points']:,}", "sparse"), ("Reprojection error", f"{m['mean_reprojection_error_px']:.2f} px", "mean"),
            ("Track length", f"{m['mean_track_length']:.1f}", "images per point")])
    import plotly.graph_objects as go
    import pycolmap
    rec = pycolmap.Reconstruction(str(d / "sparse" / str(m["id"])))
    pts = list(rec.points3D.values())
    rng = np.random.default_rng(0)
    pick = rng.choice(len(pts), min(len(pts), 20000), replace=False)
    xyz = np.array([pts[i].xyz for i in pick])
    rgb = np.array([pts[i].color for i in pick])
    lo, hi = np.percentile(xyz, 1, 0), np.percentile(xyz, 99, 0)      # drop far outliers for the view
    keep = np.all((xyz >= lo) & (xyz <= hi), 1)
    xyz, rgb = xyz[keep], rgb[keep]
    cams = sorted((im.name, im.projection_center()) for im in rec.images.values() if im.has_pose)
    cc = np.array([c for _, c in cams])
    fig = go.Figure([
        go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name="points",
                     marker=dict(size=1.6, color=[f"rgb({a},{b},{c})" for a, b, c in rgb])),
        go.Scatter3d(x=cc[:, 0], y=cc[:, 1], z=cc[:, 2], mode="lines+markers", name="ROV camera path",
                     line=dict(color="#00B4D8", width=4), marker=dict(size=2, color="#00B4D8"))])
    fig.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False),
                      legend=dict(font=dict(color="#E8EEF6")))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{len(xyz):,} of {len(pts):,} points shown · enhancement: {r['enhancement']} · "
               f"source {Path(r['video']).parent.name}/{Path(r['video']).name} from {r['start_s']} s")


def page_twin():
    S.hero("Digital twin", "Every defect,", "on the structure.",
           "Integrated video inspections (`uwinspect inspect-video`) keep their 3D reconstruction and the defects "
           "located on it. Each pin is one physical defect, merged across all keyframes that saw it; select a pin to "
           "see the evidence frames and the recommended action. Relative geometry: no metric scale.")
    import sqlite3
    from uwinspect.platform import db as DB
    if not DB.DEFAULT_DB.is_file():
        st.info("No inspections yet.")
        return
    con = sqlite3.connect(f"file:{DB.DEFAULT_DB.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        "SELECT i.id, a.name AS asset, i.date FROM inspection i JOIN asset a ON a.id=i.asset_id ORDER BY i.id DESC")]
    rows = [r for r in rows if (DB.DEFAULT_DB.parent / "inspections" / str(r["id"]) / "recon" / "defects3d.json").is_file()]
    if not rows:
        st.info("No inspection with a 3D model yet. Run `uwinspect inspect-video --video ... --asset ... --date ...`.")
        return
    labels = [f"#{r['id']} · {r['asset']} · {r['date']}" for r in rows]
    r = rows[labels.index(st.selectbox("Inspection", labels))]
    base = DB.DEFAULT_DB.parent / "inspections" / str(r["id"])
    rj = json.loads((base / "recon" / "recon.json").read_text())
    loc = json.loads((base / "recon" / "defects3d.json").read_text())
    m = rj["models"][0]
    S.kpis([("Keyframes in 3D", f"{m['registered']}/{rj['keyframes']}", f"from {rj.get('enhancement', 'original')} frames"),
            ("3D points", f"{m['points']:,}", f"reprojection {m['mean_reprojection_error_px']:.2f} px"),
            ("2D findings", f"{loc['findings_2d']}", "on keyframes"),
            ("Physical defects", f"{loc['physical_defects']}", f"{loc['seen_in_several_views']} seen in several views")])
    import plotly.graph_objects as go
    import pycolmap
    rec = pycolmap.Reconstruction(str(base / "recon" / "sparse" / str(m["id"])))
    ids = list(rec.points3D)
    P = np.array([rec.points3D[i].xyz for i in ids])
    C = np.array([rec.points3D[i].color for i in ids])
    lo, hi = np.percentile(P, 1, 0), np.percentile(P, 99, 0)
    keep = np.all((P >= lo) & (P <= hi), 1)
    rng = np.random.default_rng(0)
    pick = np.flatnonzero(keep)
    pick = rng.choice(pick, min(len(pick), 15000), replace=False)
    cams = np.array([im.projection_center() for im in sorted(rec.images.values(), key=lambda x: x.name) if im.has_pose])
    colours = {"corrosion": "#E66E28", "paint_peel": "#F0C83C", "marine_growth": "#50C850", "defect": "#EB3C3C",
               "crack": "#C83CE6"}
    pins = []
    for k, d in enumerate(loc["defects"]):
        c = np.array(d["centroid"])
        if np.all((c >= lo) & (c <= hi)):
            pins.append((k, d))
    fig = go.Figure([
        go.Scatter3d(x=P[pick, 0], y=P[pick, 1], z=P[pick, 2], mode="markers", name="structure", hoverinfo="skip",
                     marker=dict(size=1.5, color=[f"rgb({a},{b},{c})" for a, b, c in C[pick]])),
        go.Scatter3d(x=cams[:, 0], y=cams[:, 1], z=cams[:, 2], mode="lines", name="ROV path", hoverinfo="skip",
                     line=dict(color="#00B4D8", width=4))])
    for cls in colours:
        sel = [(k, d) for k, d in pins if d["class"] == cls]
        if sel:
            xyz = np.array([d["centroid"] for _, d in sel])
            fig.add_trace(go.Scatter3d(
                x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name=cls, customdata=[k for k, _ in sel],
                text=[f"{cls}: {d['views']} view(s), {d['points']} points" for _, d in sel], hoverinfo="text",
                marker=dict(size=[6 + 2 * min(d["views"], 8) for _, d in sel], color=colours[cls], symbol="diamond",
                            line=dict(color="white", width=1))))
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False),
                      legend=dict(font=dict(color="#E8EEF6")))
    ev = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points", key=f"twin{r['id']}")
    chosen = None
    try:
        pts = ev.selection.points if ev and ev.selection else []
        cd = [p.get("customdata") for p in pts if p.get("customdata") is not None]
        if cd:
            chosen = int(cd[0] if not isinstance(cd[0], list) else cd[0][0])
    except Exception:
        chosen = None
    names = [f"#{k} {d['class']} · {d['views']} view(s) · {d['points']} pts" for k, d in pins]
    if pins:
        default = [k for k, _ in pins].index(chosen) if chosen in [k for k, _ in pins] else 0
        k = pins[names.index(st.selectbox("Defect", names, index=default))][0]
        d = loc["defects"][k]
        S.eyebrow("01", f"Defect #{k}: {d['class']}")
        st.caption(f"Seen in {d['views']} keyframe(s); view consistency "
                   f"{'–' if d['view_consistency'] is None else round(d['view_consistency'], 2)} of the scene size; "
                   f"max confidence {d['max_confidence']:.2f}.")
        imgs = sorted({mname for mname, _ in d["members"]})
        cols = st.columns(3)
        for i, n in enumerate(imgs[:6]):
            pth = base / "evidence" / n
            if pth.is_file():
                cols[i % 3].image(str(pth), caption=n, use_container_width=True)
        member = {mname for mname, _ in d["members"]}
        rows_ = [dict(x) for x in con.execute(
            "SELECT m.path, f.component, f.priority, r.action, r.timeframe, r.basis FROM finding f JOIN media m "
            "ON m.id=f.media_id JOIN recommendation r ON r.finding_id=f.id WHERE f.inspection_id=? AND f.defect=?",
            (r["id"], d["class"]))]
        rows_ = [x for x in rows_ if Path(x["path"]).name in member]
        if rows_:
            agg = (pd.DataFrame(rows_).groupby(["action", "timeframe", "basis"])
                   .agg(frames=("path", "nunique"), components=("component", lambda c: ", ".join(sorted(set(c)))),
                        top_priority=("priority", "min")).reset_index().sort_values(["top_priority", "frames"],
                                                                                    ascending=[True, False]))
            st.markdown("**Recommended actions across the frames of this defect** (component assignment can differ "
                        "between frames; most frames first):")
            st.dataframe(agg[["top_priority", "action", "timeframe", "basis", "components", "frames"]],
                         hide_index=True, use_container_width=True)


def page_simulator():
    S.hero("Virtual ROV simulator", "Pilot the ROV,", "inside the digital twin.",
           "A simple vehicle model (surge, sway, heave, yaw with drag) flies through a reconstructed inspection scene. "
           "The camera view is rendered from the 3D model with an illustrative underwater light model; next to it is "
           "the real keyframe recorded closest to the vehicle. Telemetry comes from the simulator state. This tests "
           "the surface-station controls; it is not a hydrodynamic model of the physical ROV.")
    from uwinspect.acquisition.simulator import VirtualROV
    from uwinspect.platform import db as DB
    scenes = sorted(d for d in (WORKSPACE / "recon").glob("*") if (d / "recon.json").is_file()) + \
        sorted(d for d in (DB.DEFAULT_DB.parent / "inspections").glob("*/recon") if (d / "recon.json").is_file())
    scenes = [d for d in scenes if json.loads((d / "recon.json").read_text()).get("models")]
    if not scenes:
        st.info("No reconstructed scene yet (`uwinspect reconstruct` or `uwinspect inspect-video`).")
        return
    labels = [str(d.relative_to(WORKSPACE)) for d in scenes]
    scene = scenes[labels.index(st.selectbox("Scene (3D model)", labels))]
    key = f"rov::{scene}"
    if key not in st.session_state:
        with st.spinner("loading the 3D scene…"):
            st.session_state[key] = VirtualROV(scene)
            st.session_state[key + "::log"] = []
    rov = st.session_state[key]
    log = st.session_state[key + "::log"]
    c = st.columns([1, 1, 1, 1, 1, 1, 1, 1, 1.2])
    moves = [("⬆ fwd", {"surge": 1}), ("⬇ back", {"surge": -1}), ("⬅ left", {"sway": -1}), ("➡ right", {"sway": 1}),
             ("⤒ up", {"heave": -1}), ("⤓ down", {"heave": 1}), ("↺ yaw", {"yaw": -1}), ("↻ yaw", {"yaw": 1})]
    for i, (lab, cmd) in enumerate(moves):
        if c[i].button(lab, use_container_width=True):
            for _ in range(10):                      # 1 s of the command at 10 Hz
                rov.step(cmd, 0.1)
                log.append(rov.telemetry())
    if c[8].button("⏹ stop / reset", use_container_width=True):
        st.session_state.pop(key)
        st.rerun()
    for _ in range(5):                               # let the vehicle coast to rest between commands
        rov.step({}, 0.1)
    a, b = st.columns(2)
    a.image(cv2.cvtColor(rov.render(), cv2.COLOR_BGR2RGB), caption="Simulated camera (rendered from the 3D model)",
            use_container_width=True)
    name, dist = rov.nearest_keyframe()
    real = rov.dir / "images" / name
    if real.is_file():
        b.image(str(real), caption=f"Closest recorded keyframe {name} ({dist:.2f} scene units away)", use_container_width=True)
    m, t = st.columns([1, 2])
    m.image(cv2.cvtColor(rov.minimap(), cv2.COLOR_BGR2RGB), caption="Top view: structure, recorded path, ROV",
            use_container_width=True)
    tel = rov.telemetry()
    t.markdown(f"**Telemetry (simulator)**  \nTime **{tel['t']:.1f} s** · Depth **{tel['depth_scene_units']:+.2f}** scene units  \n"
               f"Heading **{tel['heading_deg']:.0f}°** · Speed {tel['speed']:.2f} units/s  \nBattery {tel['battery_pct']:.1f} %")
    if log:
        t.download_button("Download the pass log (CSV)", pd.DataFrame(log).to_csv(index=False).encode(),
                          "virtual_rov_pass.csv")
    seg = None
    try:
        from uwinspect.platform.models import select
        seg = select("liaci_seg")
    except Exception:
        pass
    if seg and real.is_file() and t.button("🔎 Analyse the closest keyframe (CPU)"):
        from uwinspect.platform.assessment import assess_image
        from uwinspect.platform.recommendations import recommend
        from uwinspect.platform.run import ModelMasks, draw
        img = cv2.imread(str(real))
        with st.spinner(f"running {seg.name} on the CPU…"):
            masks = ModelMasks(seg.weights, threads=2)(img)
            res = assess_image(name, masks)
        st.image(cv2.cvtColor(draw(img, masks, res, list(range(1, len(res["findings"]) + 1))), cv2.COLOR_BGR2RGB),
                 use_container_width=True)
        if res["findings"]:
            st.dataframe(pd.DataFrame([{**f.row(), "action": recommend(f)["action"]} for f in res["findings"]])
                         [["defect", "component", "severity", "priority", "confidence", "action"]], hide_index=True)
        else:
            st.info("No inspection findings on this keyframe.")


def page_corrosion_models():
    S.hero("Corrosion models", "Published models,", "independently checked.",
           "Existing trained corrosion models from research repositories: their published results reproduced with the "
           "authors' own code and data, then every model evaluated on the same leakage-checked underwater LIACi images "
           "as our own detector. In-air and underwater models are kept apart; contaminated scores are flagged.")
    bench = WORKSPACE / "benchmarks" / "corrosion"
    rep = Path(r"D:\FYP\external_models\_repro")
    S.eyebrow("01", "Reproduction of published results")
    rows = []
    for f, label in (("vt_deeplab_reproduction.json", "Bianchi & Hebdon DeepLabV3+ (VT, in-air)"),
                     ("ostrava_reproduction.json", "Fric UNet++ (Ostrava, in-air)"),
                     ("vt_yolo_reproduction.json", "TheShreyanshiDwivedi YOLO26m-seg (VT, in-air)"),
                     ("uwnriqa_reproduction.json", "uw_nriqa YOLOv8n-seg (LIACi official split)")):
        if (rep / f).is_file():
            for k, v in json.loads((rep / f).read_text()).items():
                rows.append({"source": label, "checkpoint": k, **{kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                                                  for kk, vv in v.items() if not isinstance(vv, (dict, list))}})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("YOLO26 LIACi (Bulnes Jimenez et al.): their evaluator on their released predictions gives out-of-fold "
               "mAP50 0.1665 (published 0.167); their checkpoints reproduce 22/22 released confident detections under "
               "Ultralytics 8.4.5.")
    for split, title in (("val", "02 · Underwater benchmark: grouped validation (model selection)"),):
        md = bench / f"results_{split}.md"
        if md.is_file():
            S.eyebrow("02", "Underwater benchmark, grouped validation (239 images)")
            st.markdown(md.read_text(encoding="utf-8").split("\n", 2)[2])
    tj = bench / "results_test.json"
    if tj.is_file():
        S.eyebrow("03", "Grouped test split, evaluated once")
        t = json.loads(tj.read_text())
        st.dataframe(pd.DataFrame([{"model": m, "box AP50": (v.get("box") or {}).get("ap50"),
                                    "instance AP50": (v.get("instance") or {}).get("ap50"), "pixel IoU": v["pixel"]["iou"],
                                    "region recall": v["region"]["recall"], "FP regions / image": v["region"]["fp_regions_per_image"],
                                    "box F1 @ val threshold": (v.get("box_at_val_threshold") or {}).get("f1")}
                                   for m, v in t.items()]).round(3), hide_index=True, use_container_width=True)
        st.warning("uw_nriqa models were trained on the official LIACi split (232 of these 251 test images); YOLO26 fold "
                   "models were trained on frames of 248 / 251 of these images' scene groups. Their scores here are NOT "
                   "leak-free. Only G1 and the in-air models are evaluated on unseen scenes.", icon="⚠️")
    for f, cap in (("comparison_val.jpg", "Expert corrosion (green) vs each model (red), images picked from expert labels only"),
                   ("failures_val.jpg", "Failure cases: each model's image with the most missed expert instances")):
        if (bench / "visuals" / f).is_file():
            st.image(str(bench / "visuals" / f), caption=cap, use_container_width=True)


# =====================================================================================
pages = st.navigation({
    "Overview": [st.Page(page_overview, title="Overview", icon="🏠", default=True)],
    "Pipeline": [
        st.Page(page_stage_ab, title="A–B  Evidence & quality", icon="🔎", url_path="stages-ab"),
        st.Page(page_stage_c, title="C  Enhancement", icon="🎨", url_path="stage-c"),
        st.Page(page_stage_e_images, title="E  Validation · images", icon="🖼️", url_path="stage-e-images"),
        st.Page(page_stage_e_temporal, title="E  Validation · video", icon="🎞️", url_path="stage-e-video"),
    ],
    "Inspection": [
        st.Page(page_findings, title="Findings & risk register", icon="🛑", url_path="findings"),
        st.Page(page_detection, title="Image view", icon="🎯", url_path="detection"),
        st.Page(page_live, title="Live view (virtual ROV)", icon="📡", url_path="live"),
        st.Page(page_simulator, title="Virtual ROV simulator", icon="🕹️", url_path="simulator"),
        st.Page(page_inspections, title="Inspection records & reports", icon="🗃️", url_path="inspections"),
        st.Page(page_recon, title="3D reconstruction", icon="🧊", url_path="recon"),
        st.Page(page_twin, title="Digital twin", icon="🛰️", url_path="twin"),
    ],
    "Models": [
        st.Page(page_models, title="Model comparison", icon="⚖️", url_path="models"),
        st.Page(page_corrosion_models, title="Corrosion models (external)", icon="🧪", url_path="corrosion-models"),
        st.Page(page_training, title="Training (live)", icon="📈", url_path="training"),
    ],
    "Data & results": [
        st.Page(page_datasets, title="Datasets", icon="🗂️", url_path="datasets"),
        st.Page(page_results, title="Results & report", icon="📊", url_path="results"),
    ],
})
pages.run()
