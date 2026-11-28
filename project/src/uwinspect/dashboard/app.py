"""SUBSEA SOLUTION FYP dashboard (Streamlit). Run with:  uwinspect dashboard
Everything shown is read from the pipeline's saved outputs; nothing is simulated."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # never touch the GPU (training may be running)

import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import altair as alt  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from uwinspect.dashboard import data as D  # noqa: E402
from uwinspect.paths import CACHE, DATA, PROJECT_ROOT, RUNS, WORKSPACE  # noqa: E402

st.set_page_config(page_title="SUBSEA SOLUTION · FYP dashboard", page_icon="🌊", layout="wide")

BRANCH_ORDER = ["original", "conservative", "conservative_fusion", "uvenet", "uvenet_s", "undive", "selective"]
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


# =====================================================================================
def page_overview():
    st.title("🌊 SUBSEA SOLUTION: selective underwater enhancement for ROV inspection")
    st.caption("All numbers on every page are read from the pipeline's result files on "
               f"`{WORKSPACE.parent}`. Nothing is simulated.")
    lsui = D.read_csv(WORKSPACE / "stage_e" / "lsui_test400" / "summary.csv")
    c = st.columns(4)
    insp = D.inspections()
    c[0].metric("Inspections processed (Stages A–C)", len(insp))
    runs = D.detector_runs()
    c[1].metric("Detector runs started", f"{len(runs)} / {len(D.EXPECTED_RUNS)}")
    if lsui is not None:
        m = lsui[lsui.metric == "psnr"].set_index("branch")["mean"]
        best = m.drop("original").idxmax()
        c[2].metric("LSUI best branch (PSNR)", best, f"{m[best] - m['original']:+.2f} dB vs original")
    liaci = D.liaci_split_counts()
    if liaci:
        c[3].metric("LIACi images (train / test)", f"{liaci.get('train', 0)} / {liaci.get('test', 0)}")

    st.subheader("Pipeline")
    st.markdown("""
| Stage | What it does | Output |
|---|---|---|
| **A** Evidence | read-only copy, SHA-256, every frame timestamped, manifest | `original/`, `metadata/`, `manifests/` |
| **B** Quality | focus, exposure, colour cast, haze, noise, motion → clips, condition, keyframes | `metrics/frame_quality.csv`, `clips/` |
| **C** Enhancement | original, conservative, Ancuti fusion, UVE-Net, UVE-Net-s, UnDIVE → safety checks → **selective choice** | `clips/*/<branch>/`, `selection.json` |
| **E** Validation | paired reference metrics (LSUI), RAFT temporal test (real video), detector study (LIACi) | `stage_e/`, `runs/detector/` |
""")
    st.subheader("Tasks: completed and pending (status read from the files that exist)")
    t = pd.DataFrame(D.tasks())
    t.insert(0, "", t["status"].map(status_icon))
    st.dataframe(t, hide_index=True, use_container_width=True)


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
    st.title("Stages A–B: evidence and quality analysis")
    root = pick_inspection("ab")
    if root is None:
        return
    src, man, tim = D.source(root), D.manifest(root), D.timing(root)
    v = src["video"]
    c = st.columns(5)
    c[0].metric("Resolution", f"{v['width']}×{v['height']}")
    c[1].metric("Frames", tim.get("frame_count"))
    c[2].metric("FPS", f"{tim.get('estimated_fps', 0):.2f}")
    c[3].metric("Codec", v["codec"])
    c[4].metric("SHA-256", src["hash"][:12] + "…")

    st.subheader("Processing steps and acceptance checks (manifest)")
    for step in man["steps"]:
        ok = step["all_checks_passed"]
        with st.expander(f"{'✅' if ok else '❌'} {step['step']}  ·  {step['finished_utc']}"):
            st.dataframe(pd.DataFrame([{k: c_.get(k) for k in ("name", "passed", "detail")} for c_ in step["checks"]]),
                         hide_index=True, use_container_width=True)
    fq = D.frame_quality(root)
    cl = D.clips(root)
    if fq is None or cl is None:
        st.info("Stage B not run for this inspection.")
        return
    st.subheader("Per-frame quality indicators")
    options = ["focus_tenengrad", "mean_l", "rms_contrast", "cast_strength", "udcp_mean", "noise_sigma",
               "uciqe", "motion_global", "hist_dist", "struct_prev"]
    chosen = st.multiselect("Indicators", [o for o in options if o in fq.columns],
                            default=["cast_strength", "rms_contrast", "udcp_mean"])
    if chosen:
        long = fq[["frame_idx", *chosen]].melt("frame_idx", var_name="indicator", value_name="value")
        cuts = pd.DataFrame({"frame_idx": [c_["start_frame"] for c_ in cl["clips"][1:]]})
        chart = alt.Chart(long).mark_line().encode(x="frame_idx", y="value", color="indicator").properties(height=260)
        rules = alt.Chart(cuts).mark_rule(color="red", strokeDash=[4, 3]).encode(x="frame_idx")
        st.altair_chart(chart + rules, use_container_width=True)
        st.caption("Red dashed lines = clip boundaries found by Stage B.")
    flags = [f for f in ("blurred", "underexposed", "overexposed", "clipped", "cast_moderate", "cast_strong",
                         "low_contrast", "noisy", "hazy", "duplicate", "high_motion") if f in fq.columns]
    st.subheader("Clips, conditions and branch hints")
    rows = []
    for c_ in cl["clips"]:
        rows.append({"clip": c_["clip_id"], "frames": f"{c_['start_frame']}–{c_['end_frame'] - 1}",
                     "start reason": c_["start_reason"], "condition": c_["condition"], "cast": c_["dominant_cast"],
                     "reasons": "; ".join(c_["condition_reasons"]), "hint": c_["initial_branch_hint"],
                     **{f: f"{c_['flag_fraction'][f]*100:.0f}%" for f in flags}})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.subheader("Keyframes (sharpest usable frame per third of each clip)")
    for c_ in cl["clips"]:
        files = c_.get("keyframe_files", [])
        if files:
            st.caption(c_["clip_id"])
            cols = st.columns(len(files))
            for col, f in zip(cols, files):
                col.image(str(root / f), caption=Path(f).name, use_container_width=True)


# =====================================================================================
def page_stage_c():
    st.title("Stage C: enhancement, safety checks and selective choice")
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

    st.subheader("Automatic selection and its reasons")
    c = st.columns([1, 2])
    c[0].metric("Selected branch", sel["selected_branch"])
    c[0].write(f"**Stage B condition:** `{clip['condition']}` ({'; '.join(clip['condition_reasons'])})")
    c[0].write(f"**Hint (approach table):** `{sel['hint']}`")
    c[0].write("**Needs human review:** " + ("yes" if sel["needs_human_review"] else "no"))
    c[1].write("**Decision trace** (candidates tried in order):")
    for t in sel["trace"]:
        c[1].write(("✅ " if "accepted" in t else "❌ " if "rejected" in t else "⏭️ ") + t)

    st.subheader("Safety checks and scores per branch")
    rows = []
    for name in BRANCH_ORDER:
        b = br.get(name)
        if not b:
            continue
        if not b["available"]:
            rows.append({"branch": name, "result": "unavailable", "why": b["unavailable_reason"]})
            continue
        m = b["metrics"]
        rows.append({"branch": name, "result": "SELECTED" if name == sel["selected_branch"] else
                     ("pass" if b["passed"] else "FAIL"), "structure": m["structure"], "edge recall": m["edge_recall"],
                     "new clipping": m["new_clipping"], "extra flicker L": m["extra_flicker_l"],
                     "extra flicker ab": m["extra_flicker_ab"], "UCIQE": m["uciqe"], "UIQM": m["uiqm"],
                     "why": "; ".join(b["failures"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    tabs = st.tabs(["Side-by-side video", "All branches on keyframes", "Pick a keyframe", "What each step does",
                    "Colour gains over time"])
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
    st.title("Stage E: real underwater images (paired benchmark)")
    runs = D.stage_e_runs()
    runs = [r for r in runs if not r.name.startswith("temporal")]
    if not runs:
        st.info("No Stage E benchmark yet.")
        return
    r = runs[[p.name for p in runs].index(st.selectbox("Benchmark", [p.name for p in runs],
                                                       index=[p.name for p in runs].index("lsui_test400")
                                                       if "lsui_test400" in [p.name for p in runs] else 0))]
    s = D.read_csv(r / "summary.csv")
    if s is not None:
        st.subheader("Mean with 95 % bootstrap confidence interval")
        metric = st.radio("Metric", ["psnr", "ssim", "lpips", "ciede2000", "uciqe", "uiqm", "structure_vs_input", "ms"],
                          horizontal=True)
        d = s[s.metric == metric].copy()
        d["order"] = d.branch.map(lambda b: BRANCH_ORDER.index(b) if b in BRANCH_ORDER else 99)
        base = alt.Chart(d).encode(y=alt.Y("branch", sort=alt.SortField("order")))
        bars = base.mark_bar().encode(x=alt.X("mean", title=metric),
                                      color=alt.condition(alt.datum.branch == "original", alt.value("#888"),
                                                          alt.value("#1f77b4")))
        err = base.mark_rule(color="black").encode(x="ci95_low", x2="ci95_high")
        st.altair_chart((bars + err).properties(height=260), use_container_width=True)
        st.caption("Higher is better for PSNR, SSIM, structure; lower is better for LPIPS, CIEDE2000, ms. "
                   "UCIQE/UIQM are supporting only.")
    with st.expander("Full summary (tables, Wilcoxon tests, wins, oracle, correlations)", expanded=False):
        md_file(r / "summary.md")
    dec = D.read_csv(r / "selective_decisions.csv")
    if dec is not None:
        st.subheader("What the selective rule chose on these images")
        c = st.columns(2)
        c[0].bar_chart(dec["selected"].value_counts())
        c[1].bar_chart(dec["condition"].value_counts())
        st.dataframe(dec, hide_index=True, use_container_width=True, height=250)
    st.subheader("Examples: input | reference | every branch")
    ex = sorted((r / "examples").glob("*.jpg"))
    if ex:
        pick = st.selectbox("Example image", [e.name for e in ex])
        st.image(str(r / "examples" / pick), use_container_width=True)
        pi = D.read_csv(r / "per_image.csv")
        if pi is not None:
            st.dataframe(pi[pi.image == pick][["branch", "psnr", "ssim", "lpips", "ciede2000", "uciqe", "uiqm",
                                                "structure_vs_input", "new_clipping", "ms"]],
                         hide_index=True, use_container_width=True)


def page_stage_e_temporal():
    st.title("Stage E: temporal consistency on real underwater video")
    out = WORKSPACE / "stage_e" / "temporal_uve38k"
    vids = sorted(p for p in WORKSPACE.glob("uve38k_*") if (p / "clips").is_dir()) if WORKSPACE.is_dir() else []
    if not (out / "summary.md").is_file():
        st.info("The temporal study is queued after the detector training (it needs the GPU). "
                "This page fills in automatically when results exist.")
    else:
        md_file(out / "summary.md")
        rows = D.read_csv(out / "all_rows.csv")
        if rows is not None:
            m = st.radio("Metric", ["warp_error", "tlpips", "sift_inliers", "ref_psnr", "ref_ssim"], horizontal=True)
            st.altair_chart(alt.Chart(rows).mark_bar().encode(x="branch", y=f"mean({m})", color="branch",
                                                                column="video").properties(width=120, height=220))
    st.subheader("Real input videos (UVE-38K Part I): raw vs reference frames")
    base = DATA / "uve38k_part1"
    names = ["coral", "cuttlefish", "dive", "marine_ranching_4", "shark"]
    v = st.selectbox("Video", names)
    raw = sorted((base / f"raw_{v}").rglob("*.jpg"))
    ref = sorted((base / f"ref_{v}").rglob("*.jpg"))
    if raw:
        k = st.slider("Frame", 0, min(len(raw), len(ref)) - 1, 0)
        c = st.columns(2)
        c[0].image(str(raw[k]), caption=f"raw {raw[k].name}", use_container_width=True)
        if ref:
            c[1].image(str(ref[k]), caption=f"reference {ref[k].name}", use_container_width=True)
    for p in vids:
        prev = sorted((p / "clips").glob("*/preview.mp4"))
        if prev:
            st.caption(f"{p.name}: Stage C side-by-side")
            st.video(str(prev[0]))


# =====================================================================================
@st.fragment(run_every="30s")
def training_panel():
    runs = D.detector_runs()
    st.caption(f"Auto-refresh every 30 s · last update {time.strftime('%H:%M:%S')}")
    if not runs:
        st.info("No training run yet.")
        return
    prog = []
    for r in runs:
        df = D.run_results(r)
        args = D.run_args(r)
        total = int(args.get("epochs", 40))
        done = 0 if df is None else int(df["epoch"].max())
        state = "finished" if (r / "eval.json").is_file() else ("training" if df is not None else "starting")
        best = None if df is None else df["metrics/mAP50-95(M)"].max()
        prog.append({"run": D.run_label(r), "folder": r.name, "state": state, "epoch": f"{done}/{total}",
                     "progress": done / total, "best val mask mAP50-95": best,
                     "minutes": None if df is None else round(df["time"].max() / 60)})
    st.dataframe(pd.DataFrame(prog), hide_index=True, use_container_width=True,
                 column_config={"progress": st.column_config.ProgressColumn("progress", min_value=0, max_value=1)})
    queued = [lab for lab, _, _ in D.EXPECTED_RUNS if lab not in {p["run"] for p in prog}]
    if queued:
        st.write("⏳ Queued: " + ", ".join(queued))

    frames = []
    for r in runs:
        df = D.run_results(r)
        if df is not None:
            df = df.copy()
            df["run"] = D.run_label(r)
            frames.append(df)
    if not frames:
        return
    all_df = pd.concat(frames)
    groups = {
        "Mask mAP (validation)": ["metrics/mAP50(M)", "metrics/mAP50-95(M)"],
        "Box mAP (validation)": ["metrics/mAP50(B)", "metrics/mAP50-95(B)"],
        "Precision / recall (mask)": ["metrics/precision(M)", "metrics/recall(M)"],
        "Precision / recall (box)": ["metrics/precision(B)", "metrics/recall(B)"],
        "Training losses": ["train/box_loss", "train/seg_loss", "train/cls_loss", "train/dfl_loss"],
        "Validation losses": ["val/box_loss", "val/seg_loss", "val/cls_loss", "val/dfl_loss"],
    }
    cols = st.columns(2)
    for k, (title, keys) in enumerate(groups.items()):
        keys = [x for x in keys if x in all_df.columns]
        long = all_df[["epoch", "run", *keys]].melt(["epoch", "run"], var_name="series", value_name="value")
        ch = alt.Chart(long).mark_line(point=False).encode(
            x="epoch", y="value", color="run", strokeDash="series", tooltip=["run", "series", "epoch", "value"]
        ).properties(title=title, height=240)
        cols[k % 2].altair_chart(ch, use_container_width=True)


def page_training():
    st.title("Detector training (live): YOLO11s-seg on LIACi")
    st.markdown("Four core regimes from the approach / papers [9][10], plus three that test the **selective** rule and UVE-Net. "
                "**Note on 'accuracy':** detection and segmentation have no single accuracy number. The standard measures are "
                "precision, recall and mAP (mask mAP50-95 = overlap of the predicted outline with the expert outline, "
                "averaged over strict and loose thresholds).")
    st.dataframe(pd.DataFrame(D.EXPECTED_RUNS, columns=["regime", "trained on", "question"]), hide_index=True,
                 use_container_width=True)
    training_panel()
    runs = D.detector_runs()
    if runs:
        st.subheader("Ultralytics plots of a run")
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
COLOURS = {"sea_chest_grating": (255, 255, 0), "paint_peel": (255, 165, 0), "over_board_valve": (255, 0, 255),
           "defect": (255, 0, 0), "corrosion": (160, 0, 0), "propeller": (200, 200, 200), "anode": (0, 255, 0),
           "bilge_keel": (128, 0, 128), "marine_growth": (255, 255, 0), "ship_hull": (120, 120, 255)}


def draw_polys(rgb: np.ndarray, polys: list[tuple[str, np.ndarray]], show_hull: bool) -> np.ndarray:
    out = rgb.copy()
    over = rgb.copy()
    for name, pts in polys:
        col = COLOURS.get(name, (255, 255, 255))
        if name == "ship_hull":
            if show_hull:
                cv2.polylines(out, [pts], True, col, 2)
            continue
        cv2.fillPoly(over, [pts], col)
        cv2.polylines(out, [pts], True, col, 3)
        x, y = pts[:, 0].min(), max(pts[:, 1].min() - 6, 20)
        cv2.putText(out, name, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    return cv2.addWeighted(over, 0.35, out, 0.65, 0)


def gt_polys(variant: str, split: str, name: str, w: int, h: int):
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
    st.title("Defect detection results (segmentation masks + labels)")
    ce = D.cross_eval()
    if ce:
        st.subheader("Every model × every test-image version (mask mAP50-95)")
        rows = [{"model": m, "test images": v, "mask mAP50-95": r["mask_map50_95"],
                 "criteria mAP50-95": r["mask_map50_95_criteria"]} for m, d in ce.items() for v, r in d.items()]
        df = pd.DataFrame(rows)
        st.altair_chart(alt.Chart(df).mark_rect().encode(x="test images", y="model", color="mask mAP50-95",
                                                         tooltip=list(df.columns)).properties(height=300),
                        use_container_width=True)
        st.dataframe(df, hide_index=True, use_container_width=True)
        md_file(RUNS / "detector" / "cross_eval.md")
    else:
        st.info("The full cross-evaluation runs after all training finishes. Below you can already run any "
                "trained checkpoint on real test images (CPU).")

    runs = [r for r in D.detector_runs() if (r / "weights" / "best.pt").is_file()]
    if not runs:
        st.warning("No checkpoint saved yet.")
        return
    st.subheader("Run a trained model on a LIACi test image (CPU, does not disturb training)")
    c = st.columns(4)
    run = runs[[r.name for r in runs].index(c[0].selectbox("Model", [r.name for r in runs]))]
    variants = [p.name.removeprefix("liaci_") for p in sorted(D.YOLO_DS.glob("liaci_*")) if (p / "images" / "test").is_dir()]
    variant = c[1].selectbox("Test-image version", variants)
    from uwinspect.detection.report import showcase_images
    names = showcase_images(30)
    name = c[2].selectbox("Image (most defect types first)", names)
    conf = c[3].slider("Confidence threshold", 0.05, 0.9, 0.25, 0.05)
    show_hull = st.checkbox("Draw ship-hull outline", value=False)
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
    from uwinspect.detection.liaci import CLASSES
    pred = []
    if res.masks is not None:
        for cls_, xy, sc in zip(res.boxes.cls.numpy().astype(int), res.masks.xy, res.boxes.conf.numpy()):
            if len(xy) >= 3:
                pred.append((CLASSES[cls_], xy.astype(np.int32), float(sc)))
    cc = st.columns(2)
    cc[0].image(draw_polys(rgb, gt_polys(variant, "test", name, w, h), show_hull), caption="Expert labels (LIACi)",
                use_container_width=True)
    cc[1].image(draw_polys(rgb, [(n, p) for n, p, _ in pred], show_hull),
                caption=f"{run.name} · {len(pred)} detections · {dt:.1f} s on CPU", use_container_width=True)
    if pred:
        st.dataframe(pd.DataFrame([{"class": n, "confidence": round(s, 3), "area px": int(cv2.contourArea(p))}
                                   for n, p, s in pred]).sort_values("confidence", ascending=False),
                     hide_index=True, use_container_width=True)
    saved = sorted((run / "predictions").rglob("*.jpg"))
    if saved:
        st.subheader("Saved prediction images (from `uwinspect detector report`)")
        st.image([str(p) for p in saved[:6]], use_container_width=True)


# =====================================================================================
def page_datasets():
    st.title("Datasets")
    st.subheader("Downloaded / used by the pipeline (counts measured now)")
    st.dataframe(pd.DataFrame(D.downloaded_datasets()), hide_index=True, use_container_width=True)
    rd = D.repo_datasets()
    if rd is not None:
        with st.expander("Datasets versioned in the repository (`datasets/metadata/datasets.csv`)"):
            st.dataframe(rd, hide_index=True, use_container_width=True)
    st.subheader("LIACi: classes and split")
    cc = D.liaci_class_counts()
    sp = D.liaci_split_counts()
    c = st.columns([2, 1])
    if cc is not None:
        c[0].altair_chart(alt.Chart(cc).mark_bar().encode(x="instances", y=alt.Y("class", sort="-x"),
                                                          tooltip=["class", "instances", "images"]).properties(height=280),
                          use_container_width=True)
    if sp:
        c[1].write("Official split (authors):")
        c[1].dataframe(pd.DataFrame([sp]).T.rename(columns={0: "images"}), use_container_width=True)
        c[1].caption("'not_used' = near-duplicates removed by the authors. Our validation set = seeded 10 % of train.")
    dec = D.selective_decisions_liaci()
    if dec is not None:
        st.subheader("Selective rule on LIACi: what it chose per image")
        c = st.columns(2)
        c[0].bar_chart(dec["selected"].value_counts())
        c[1].bar_chart(dec["condition"].value_counts())
        st.caption("Most LIACi frames come from commercial ROV cameras with automatic colour handling, so they are "
                   "classified 'clear' and the selective rule keeps the original.")
    st.subheader("Sample annotated LIACi images")
    from uwinspect.detection.report import showcase_images
    split = st.radio("Split", ["test", "train"], horizontal=True)
    lab_dir = D.YOLO_DS / "liaci_original" / "labels" / split
    names = showcase_images(30) if split == "test" else sorted(p.stem + ".jpg" for p in lab_dir.glob("*.txt"))[:300]
    name = st.selectbox("Image", names, key="ds_img")
    versions = [v for v in ("original", "conservative", "selective", "uvenet")
                if (D.YOLO_DS / f"liaci_{v}" / "images" / split / name).is_file()]
    cols = st.columns(len(versions) or 1)
    for col, v in zip(cols, versions):
        rgb = bgr(D.YOLO_DS / f"liaci_{v}" / "images" / split / name)
        col.image(draw_polys(rgb, gt_polys(v, split, name, rgb.shape[1], rgb.shape[0]), False),
                  caption=v, use_container_width=True)
    st.subheader("Paired image datasets")
    lsui = D.REPO_DATASETS / "underwater_enhancement" / "lsui_dataset" / "LSUI"
    ex = sorted((lsui / "input").glob("*.jpg"))[:200]
    if ex:
        k = st.slider("LSUI pair", 0, len(ex) - 1, 0)
        c = st.columns(2)
        c[0].image(str(ex[k]), caption=f"input {ex[k].name}", use_container_width=True)
        g = lsui / "GT" / ex[k].name
        if g.is_file():
            c[1].image(str(g), caption="reference", use_container_width=True)


# =====================================================================================
def page_results():
    st.title("Final experimental results and comparison graphs")
    rep = PROJECT_ROOT / "docs" / "EXPERIMENTAL_REPORT.md"
    s = D.read_csv(WORKSPACE / "stage_e" / "lsui_test400" / "summary.csv")
    if s is not None:
        st.subheader("Stage E (LSUI, 400 real pairs): reference metrics per branch")
        piv = s.pivot(index="branch", columns="metric", values="mean").reset_index()
        cols = st.columns(4)
        for k, m in enumerate(["psnr", "ssim", "lpips", "ciede2000"]):
            cols[k].altair_chart(alt.Chart(piv).mark_bar().encode(
                x=alt.X("branch", sort=BRANCH_ORDER), y=m,
                color=alt.condition(alt.datum.branch == "original", alt.value("#888"), alt.value("#1f77b4"))
            ).properties(title=m + (" ↑" if m in ("psnr", "ssim") else " ↓"), height=220), use_container_width=True)
        st.subheader("Do UCIQE/UIQM agree with the reference? (each point = one output image)")
        pi = D.read_csv(WORKSPACE / "stage_e" / "lsui_test400" / "per_image.csv")
        if pi is not None:
            st.altair_chart(alt.Chart(pi.sample(min(len(pi), 2400), random_state=0)).mark_circle(size=12, opacity=0.4)
                            .encode(x="uciqe", y="ssim", color="branch").properties(height=280), use_container_width=True)
            st.caption("Spearman ρ(UCIQE, SSIM) = −0.44 on this benchmark: a higher UCIQE goes with WORSE structure.")
    demo = WORKSPACE / "insp_demo"
    if (demo / "selected" / "selection.json").is_file():
        st.subheader("Stage C (demo video): safety checks per branch, all clips")
        rows = []
        for c in D.clips(demo)["clips"]:
            for name, b in D.clip_branches(demo, c["clip_id"]).items():
                if b.get("available"):
                    rows.append({"clip": c["clip_id"], "branch": name, **{k: b["metrics"][k] for k in
                                 ("new_clipping", "extra_flicker_ab", "structure", "uciqe")}})
        df = pd.DataFrame(rows)
        m = st.radio("Metric", ["new_clipping", "extra_flicker_ab", "structure", "uciqe"], horizontal=True)
        st.altair_chart(alt.Chart(df).mark_bar().encode(x=alt.X("branch", sort=BRANCH_ORDER), y=m, color="clip",
                                                        xOffset="clip").properties(height=260), use_container_width=True)
        st.caption("Safety limits: new clipping ≤ 0.01, extra flicker ≤ 0.5. UnDIVE fails both.")
    st.subheader("Detector study")
    ce = D.cross_eval()
    if ce:
        df = pd.DataFrame([{"model": mm, "test": v, "mask mAP50-95": r["mask_map50_95"]} for mm, d in ce.items()
                           for v, r in d.items()])
        st.altair_chart(alt.Chart(df).mark_bar().encode(x="model", y="mask mAP50-95", color="test", xOffset="test")
                        .properties(height=300), use_container_width=True)
    else:
        st.info("Filled in automatically when all detector runs and the cross-evaluation have finished.")
    st.subheader("Full report")
    md_file(rep)


# =====================================================================================
pages = st.navigation([
    st.Page(page_overview, title="Overview & tasks", icon="🏠", default=True),
    st.Page(page_stage_ab, title="Stages A–B: evidence & quality", icon="🔎", url_path="stages-ab"),
    st.Page(page_stage_c, title="Stage C: enhancement & selection", icon="🎨", url_path="stage-c"),
    st.Page(page_stage_e_images, title="Stage E: real images", icon="🖼️", url_path="stage-e-images"),
    st.Page(page_stage_e_temporal, title="Stage E: real video", icon="🎞️", url_path="stage-e-video"),
    st.Page(page_training, title="Detector training (live)", icon="📈", url_path="training"),
    st.Page(page_detection, title="Detection results", icon="🎯", url_path="detection"),
    st.Page(page_datasets, title="Datasets", icon="🗂️", url_path="datasets"),
    st.Page(page_results, title="Results & graphs", icon="📊", url_path="results"),
])
pages.run()
